"""Supervised toolhead-only visits to the saved water and weighing stations."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from threading import Event, Lock, Thread
from typing import Literal

from src.automation import LiveXYZMotion, canonical_position, preview
from src.automation_storage import StationVersion, _station_version
from src.hardware_access import HardwareLease
from src.machine_control import _calibration_block
from src.moonraker import (
    MachineStatus,
    Moonraker,
    MoonrakerError,
    verify_xyz_configuration,
)
from src.safety import Move, plan_station, retract, same_position, validate_move
from src.stations import XYZ, XYZRoute
from src.storage import _database, _unresolved_homing, _unresolved_xyz_route
from src.ui_format import format_xyz

logger = logging.getLogger(__name__)

ENTRY_PHASE = "Travel from post-homing position"
Destination = Literal["source", "balance"]


def home_entry_plan(route: XYZRoute, home: XYZ) -> tuple[XYZRoute, tuple[Move, ...]]:
    if route.upward_z_sign * (home[2] - route.travel_z) < 0:
        raise ValueError(
            "The post-homing position must be at safe travel Z or farther away from the containers."
        )
    above_water = (route.source.x, route.source.y, home[2])
    entrance = (*above_water[:2], route.travel_z)
    # This geometry is used only for the two explicit entry segments.
    entry = replace(
        route,
        minimum=tuple(
            min(low, value) for low, value in zip(route.minimum, home, strict=True)
        ),
        maximum=tuple(
            max(high, value) for high, value in zip(route.maximum, home, strict=True)
        ),
        travel_z=home[2],
        source=replace(route.source, approach_z=route.travel_z),
    )
    moves = tuple(
        Move(start, end, speed)
        for start, end, speed in (
            (home, above_water, route.xy_speed),
            (above_water, entrance, route.z_speed),
        )
        if start != end
    )
    for move in moves:
        validate_move(entry, move)
    return entry, moves


def _route_plan(
    version: StationVersion, start: XYZ, destination: Destination | None = None
) -> tuple[XYZRoute | None, dict[str, tuple[Move, ...]]]:
    route, _ = version.validated_xyz()
    home = version.draft.post_homing_xyz if version.xyz_firmware_key else None
    entry = None
    paths = {}
    if home is not None and same_position(start, home):
        entry, moves = home_entry_plan(route, home)
        paths[ENTRY_PHASE] = moves
        start = (route.source.x, route.source.y, route.travel_z)
    position = canonical_position(route, start)
    try:
        route.check_xyz(position)
    except ValueError as error:
        raise ValueError(
            f"P1 is at XYZ {format_xyz(start)} mm, outside the validated station route. "
            "Use Set home start to save its post-homing position, or start inside the validated station route."
        ) from error
    if destination is None:
        return entry, {**paths, **preview(route, position)}
    station, phase = {
        "source": (route.source, "Moving to collection point"),
        "balance": (route.balance, "Moving to weighing point"),
    }[destination]
    paths[phase] = (
        () if position == station.work else plan_station(route, position, station)
    )
    return entry, paths


def preview_xyz_route(
    version: StationVersion, status: MachineStatus, destination: Destination | None = None
) -> dict[str, tuple[Move, ...]]:
    route, firmware = version.validated_xyz()
    verify_xyz_configuration(route, status, require_position_in_envelope=False)
    if status.firmware_key != firmware:
        raise MoonrakerError("Klipper configuration changed. Revalidate the XYZ route.")
    entry, paths = _route_plan(version, status.xyz, destination)
    if entry is not None:
        verify_xyz_configuration(entry, status, require_position_in_envelope=False)
    return paths


class RouteMotion(LiveXYZMotion):
    def _verify_configuration(self, status: MachineStatus) -> None:
        verify_xyz_configuration(
            self.config, status, require_position_in_envelope=False
        )
        position = self.position
        if position is None or not same_position(position, status.xyz):
            position = status.xyz
        self.config.check_xyz(position)

    def _verified_status(self) -> MachineStatus:
        expected = self.position
        status = super()._verified_status()
        if expected is not None:
            self.position = expected
        return status


def outstanding_xyz_route() -> dict | None:
    with _database() as db:
        row = _unresolved_xyz_route(db)
        return dict(row) if row else None


@dataclass(frozen=True)
class RouteProgress:
    state: str
    error: str | None = None


def _begin(version: StationVersion) -> int:
    with _database(write=True) as db:
        if _unresolved_xyz_route(db) or _unresolved_homing(db):
            raise ValueError(
                "Recover the outstanding motion operation before starting the XYZ route."
            )
        if error := _calibration_block(db):
            raise ValueError(error)
        saved = db.execute(
            "SELECT * FROM station_versions ORDER BY version DESC LIMIT 1"
        ).fetchone()
        if _station_version(saved) != version:
            raise ValueError("The station revision changed. Review the current route.")
        return db.execute(
            "INSERT INTO xyz_route_attempts (station_version, status, started_at) VALUES (?, 'running', ?)",
            (version.version, datetime.now(UTC).isoformat()),
        ).lastrowid


def _finish(attempt_id: int, state: str, error: str | None = None) -> None:
    with _database(write=True) as db:
        db.execute(
            "UPDATE xyz_route_attempts SET status = ?, error = ? WHERE attempt_id = ?",
            (state, error, attempt_id),
        )


class RouteWorker:
    def __init__(self) -> None:
        self.lock = Lock()
        self.thread: Thread | None = None
        self.stop = Event()
        self.progress = RouteProgress("Idle")

    @property
    def active(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(
        self,
        version: StationVersion,
        expected_start: XYZ,
        api_key: str,
        *,
        authorized: bool,
        destination: Destination | None = None,
    ) -> None:
        if not authorized:
            raise ValueError(
                "Confirm clearance and authorization for the supervised XYZ route."
            )
        _route_plan(version, expected_start, destination)
        with self.lock:
            if self.active:
                raise ValueError("An XYZ route test is already running.")
            lease = HardwareLease(automation=True)
            self.stop.clear()
            self.progress = RouteProgress("Checking P1")
            self.thread = Thread(
                target=self._execute,
                args=(version, expected_start, api_key, lease, destination),
                daemon=True,
                name="xyz-route-worker",
            )
            try:
                self.thread.start()
            except Exception:
                lease.close()
                raise

    def _execute(
        self,
        version: StationVersion,
        expected_start: XYZ,
        api_key: str,
        lease: HardwareLease,
        destination: Destination | None,
    ) -> None:
        attempt_id = None
        with lease:
            try:
                route, firmware = version.validated_xyz()
                with Moonraker(version.connection, api_key) as client:
                    entry, paths = _route_plan(version, expected_start, destination)
                    motion = RouteMotion(client, entry or route, firmware)
                    home = version.draft.post_homing_xyz if entry is not None else None
                    motion.position = (
                        home
                        if home is not None
                        else canonical_position(route, expected_start)
                    )
                    start = motion.verify()
                    if not same_position(start, expected_start):
                        raise ValueError(
                            "P1 moved since the route was planned. Check its position and try again."
                        )
                    attempt_id = _begin(version)
                    for phase, moves in paths.items():
                        self.progress = RouteProgress(phase)
                        if phase != ENTRY_PHASE:
                            motion.config = route
                        for move in moves:
                            if self.stop.is_set():
                                if phase == ENTRY_PHASE:
                                    motion.verify()
                                else:
                                    position = motion.verify()
                                    for lift in retract(
                                        route, motion.position or position
                                    ):
                                        motion.move(lift)
                                _finish(attempt_id, "cancelled")
                                self.progress = RouteProgress(
                                    "Stopped at a verified clearance height"
                                )
                                return
                            motion.move(move)
                _finish(attempt_id, "completed")
                self.progress = RouteProgress(
                    {
                        None: "XYZ route complete",
                        "source": "At the collection point",
                        "balance": "At the weighing point",
                    }[destination]
                )
            except Exception as error:
                message = str(error)
                if attempt_id is not None:
                    try:
                        _finish(attempt_id, "fault", message)
                    except Exception:
                        logger.exception(
                            "Could not finalize XYZ route attempt %s", attempt_id
                        )
                logger.exception("XYZ route stopped")
                self.progress = RouteProgress("XYZ route stopped", message)

    def clear_fault(self, attempt_id: int) -> None:
        with self.lock, HardwareLease(automation=True):
            with _database(write=True) as db:
                attempt = _unresolved_xyz_route(db)
                if (
                    self.active
                    or attempt is None
                    or attempt["attempt_id"] != attempt_id
                ):
                    raise ValueError(
                        "The interrupted XYZ test is no longer available to clear."
                    )
                db.execute(
                    """UPDATE xyz_route_attempts SET status = 'fault', error = coalesce(error, 'Worker interrupted'),
                    recovered_at = ? WHERE attempt_id = ?""",
                    (datetime.now(UTC).isoformat(), attempt_id),
                )
                db.execute(
                    """INSERT INTO station_versions (configuration, moonraker_url, timeout_s)
                    SELECT configuration, moonraker_url, timeout_s FROM station_versions
                    WHERE version = (SELECT max(version) FROM station_versions)
                    AND (firmware_key IS NOT NULL OR xyz_firmware_key IS NOT NULL)"""
                )
            self.progress = RouteProgress(
                "Test fault cleared. Revalidate the XYZ route."
            )


route_worker = RouteWorker()
