"""Supervised XYZ homing using the app's shared motion leases."""

from __future__ import annotations

import logging
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock, Thread

from src.hardware_access import HardwareLease
from src.moonraker import (
    HOMING_COMMANDS,
    Connection,
    MachineStatus,
    Moonraker,
    MoonrakerError,
    verify_homing_start,
)
from src.safety import same_position
from src.storage import _database, _unresolved_homing, _unresolved_xyz_route

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _calibration_block(db) -> str | None:
    if _unresolved_xyz_route(db):
        return "Finish or recover the XYZ route test before homing."
    if db.execute("SELECT 1 FROM automation_runs WHERE status = 'running'").fetchone():
        return "Finish or recover the calibration run before homing."
    if db.execute(
        """SELECT 1 FROM automation_runs WHERE kind <> 'simulation'
        AND status = 'fault' AND recovered_at IS NULL"""
    ).fetchone():
        return "Inspect and recover the outstanding calibration fault before homing."
    return None


def homing_interlock() -> tuple[str | None, dict | None]:
    with _database() as db:
        attempt = _unresolved_homing(db)
        return _calibration_block(db), dict(attempt) if attempt else None


@dataclass(frozen=True)
class HomingApproval:
    connection: Connection
    station_version: int | None
    firmware_key: str
    process_id: int
    operator: str
    modes: tuple[str, ...]
    partial_clearance_z: float | None = None

    @classmethod
    def validate_route(
        cls,
        connection: Connection,
        station_version: int | None,
        status: MachineStatus,
        operator: str,
        modes: tuple[str, ...],
        partial_clearance_z: float | None,
        *,
        inspected: bool,
    ) -> HomingApproval:
        if not inspected or not modes:
            raise ValueError(
                "Confirm the physical inspection for the requested homing route."
            )
        if any(axes not in HOMING_COMMANDS for axes in modes):
            raise ValueError("Validate only the reviewed P1 homing commands.")
        if any(axes != "XYZ" for axes in modes) and (
            partial_clearance_z is None
            or not status.min_xyz[2] <= partial_clearance_z <= status.max_xyz[2]
        ):
            raise ValueError(
                "Review and record the saved safe travel Z before validating an individual route."
            )
        # Full homing verifies the common frame, readiness and firmware profile
        # without requiring XYZ to have been homed already.
        verify_homing_start(status, "XYZ")
        return cls(
            connection,
            station_version,
            status.firmware_key,
            status.process_id,
            operator.strip(),
            modes,
            partial_clearance_z,
        )

    def verify(self, axes: str, status: MachineStatus) -> None:
        if (
            status.firmware_key != self.firmware_key
            or status.process_id != self.process_id
        ):
            raise ValueError(
                "Klipper restarted or its configuration changed. Review the homing route again."
            )
        if axes not in self.modes:
            raise ValueError("Validate this homing route before requesting movement.")
        verify_homing_start(status, axes, self.partial_clearance_z)


@dataclass(frozen=True)
class HomingProgress:
    connection: Connection
    axes: str
    phase: str
    status: MachineStatus | None = None
    error: str | None = None


def _begin(approval: HomingApproval, axes: str) -> int:
    with _database(write=True) as db:
        if error := _calibration_block(db):
            raise ValueError(error)
        if _unresolved_homing(db):
            raise ValueError(
                "Inspect and recover the outstanding homing attempt first."
            )
        current_revision = db.execute(
            "SELECT max(version) FROM station_versions"
        ).fetchone()[0]
        if current_revision != approval.station_version:
            raise ValueError(
                "The station revision changed. Review the homing route again."
            )
        return db.execute(
            """INSERT INTO homing_attempts
            (moonraker_url, station_version, firmware_key, operator, axes, started_at, status)
            VALUES (?, ?, ?, ?, ?, ?, 'running')""",
            (
                approval.connection.url,
                approval.station_version,
                approval.firmware_key,
                approval.operator,
                axes,
                _now(),
            ),
        ).lastrowid


def _finish(attempt_id: int, error: str | None = None) -> None:
    with _database(write=True) as db:
        db.execute(
            "UPDATE homing_attempts SET status = ?, error = ? WHERE attempt_id = ?",
            ("fault" if error else "completed", error, attempt_id),
        )


class HomingWorker:
    def __init__(self) -> None:
        self._lock = Lock()
        self.thread: Thread | None = None
        self.progress: HomingProgress | None = None

    @property
    def active(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def start(
        self,
        axes: str,
        approval: HomingApproval,
        expected: MachineStatus,
        api_key: str,
        *,
        path_clear: bool,
    ) -> None:
        if not path_clear:
            raise ValueError(
                "Confirm that the complete homing path is clear for this request."
            )
        if axes not in approval.modes or axes not in HOMING_COMMANDS:
            raise ValueError("Validate the requested homing route first.")
        approval.verify(axes, expected)
        with self._lock, ExitStack() as stack:
            if self.active:
                raise ValueError("A homing request is already in progress.")
            stack.enter_context(HardwareLease(automation=True))
            calibration_block, attempt = homing_interlock()
            if calibration_block:
                raise ValueError(calibration_block)
            if attempt:
                raise ValueError(
                    "Inspect and recover the outstanding homing attempt first."
                )
            self.progress = HomingProgress(
                approval.connection, axes, "Checking Klipper readiness"
            )
            owned_leases = stack.pop_all()
            self.thread = Thread(
                target=self._execute,
                args=(axes, approval, expected, api_key, owned_leases),
                name="p1-homing-worker",
                daemon=True,
            )
            try:
                self.thread.start()
            except Exception:
                owned_leases.close()
                raise

    def _execute(
        self,
        axes: str,
        approval: HomingApproval,
        expected: MachineStatus,
        api_key: str,
        leases: ExitStack,
    ) -> None:
        attempt_id = None
        connection = approval.connection
        with leases:
            try:
                with Moonraker(connection, api_key) as client:
                    before = client.machine_status()
                    approval.verify(axes, before)
                    if (
                        set(before.homed_axes) != set(expected.homed_axes)
                        or not same_position(before.xyz, expected.xyz)
                        or before.eventtime < expected.eventtime
                    ):
                        raise ValueError(
                            "P1 position or homing state changed. Refresh and check the path again."
                        )
                    attempt_id = _begin(approval, axes)
                    self.progress = HomingProgress(
                        connection, axes, "Waiting for Klipper to finish homing"
                    )

                    def verifying() -> None:
                        self.progress = HomingProgress(
                            connection, axes, "Verifying homed axes"
                        )

                    after = client.home_axes(
                        axes,
                        before,
                        partial_clearance_z=approval.partial_clearance_z,
                        on_verify=verifying,
                    )
                _finish(attempt_id)
                self.progress = HomingProgress(
                    connection, axes, "Homing complete", status=after
                )
            except Exception as error:
                message = str(error)
                if attempt_id is not None:
                    try:
                        _finish(attempt_id, message)
                    except Exception:
                        logger.exception(
                            "Could not finalize homing attempt %s", attempt_id
                        )
                logger.exception("P1 homing failed")
                self.progress = HomingProgress(
                    connection, axes, "Homing stopped", error=message
                )

    def recover(
        self, connection: Connection, api_key: str, operator: str, *, inspected: bool
    ) -> None:
        if not inspected or not operator.strip():
            raise ValueError(
                "Record who inspected the machine and confirm the inspection."
            )
        with self._lock, HardwareLease(automation=True):
            _, attempt = homing_interlock()
            if self.active or attempt is None:
                raise ValueError(
                    "There is no interrupted homing attempt ready for recovery."
                )
            if attempt["moonraker_url"] != connection.url:
                raise ValueError(
                    "Use the Moonraker URL from the interrupted homing attempt."
                )
            with Moonraker(connection, api_key) as client:
                status = client.machine_status()
            if status.state != "ready" or not status.idle:
                raise MoonrakerError(
                    "Klipper must be ready and idle before recording recovery."
                )
            with _database(write=True) as db:
                db.execute(
                    """UPDATE homing_attempts SET status = 'fault', error = coalesce(error, 'Worker interrupted'),
                    recovered_by = ?, recovered_at = ? WHERE attempt_id = ?""",
                    (operator.strip(), _now(), attempt["attempt_id"]),
                )
            self.progress = None


homing_worker = HomingWorker()
