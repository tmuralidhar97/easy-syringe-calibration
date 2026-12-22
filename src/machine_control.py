"""Supervised XYZ homing using the app's shared motion leases."""

from __future__ import annotations

import logging
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock, Thread

from src.automation_storage import StationVersion, current_stations
from src.hardware_access import HardwareLease
from src.moonraker import (
    HOMING_COMMANDS,
    SYRINGE_HOMING_MODE,
    SYRINGE_PREPARATION_MODE,
    Connection,
    MachineStatus,
    Moonraker,
    MoonrakerError,
    invalidate_syringe_position,
    known_syringe_position,
    verify_homing_start,
    verify_syringe_homing_setup,
    verify_syringe_preparation,
)
from src.safety import same_position
from src.stations import SyringePreparation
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
    def validate_unloaded_syringe(
        cls,
        connection: Connection,
        station_version: int | None,
        status: MachineStatus,
        *,
        inspected: bool,
    ) -> HomingApproval:
        if not inspected:
            raise ValueError(
                "Confirm the syringe plunger is disconnected and the full homing path is clear."
            )
        verify_syringe_homing_setup(status)
        return cls(
            connection,
            station_version,
            status.firmware_key,
            status.process_id,
            "Station setup",
            (SYRINGE_HOMING_MODE,),
        )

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
        if axes in (SYRINGE_HOMING_MODE, SYRINGE_PREPARATION_MODE):
            verify_syringe_homing_setup(status)
        else:
            verify_homing_start(status, axes, self.partial_clearance_z)


@dataclass(frozen=True)
class HomingProgress:
    connection: Connection
    axes: str
    phase: str
    status: MachineStatus | None = None
    error: str | None = None


def verify_preparation_ready(
    version: StationVersion, status: MachineStatus
) -> SyringePreparation:
    if not version.syringe_preparation_firmware_key:
        raise ValueError("Validate the loaded travel limits in Syringe preparation.")
    config = version.draft.for_syringe_preparation()
    if status.firmware_key != version.syringe_preparation_firmware_key:
        raise MoonrakerError(
            "Klipper configuration changed. Revalidate the loaded syringe."
        )
    verify_syringe_preparation(version.connection, config, status)
    return config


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
                SYRINGE_HOMING_MODE if axes == SYRINGE_PREPARATION_MODE else axes,
                _now(),
            ),
        ).lastrowid


def _finish(attempt_id: int, error: str | None = None) -> None:
    with _database(write=True) as db:
        db.execute(
            "UPDATE homing_attempts SET status = ?, error = ? WHERE attempt_id = ?",
            ("fault" if error else "completed", error, attempt_id),
        )


@contextmanager
def syringe_motion_attempt(version: StationVersion, status: MachineStatus, action: str):
    """Record a manual stroke under the existing syringe recovery interlock."""
    approval = HomingApproval(
        version.connection,
        version.version,
        status.firmware_key,
        status.process_id,
        f"Manual {action}",
        (SYRINGE_HOMING_MODE,),
    )
    attempt_id = _begin(approval, SYRINGE_HOMING_MODE)
    try:
        yield
        _finish(attempt_id)
    except Exception as error:
        invalidate_syringe_position(version.connection)
        _finish(
            attempt_id, f"Manual {action} failed. Inspect P1 before recovery. {error}"
        )
        raise


class HomingWorker:
    def __init__(self) -> None:
        self._lock = Lock()
        self.thread: Thread | None = None
        self.progress: HomingProgress | None = None

    @property
    def active(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def prepare(self, version: StationVersion, expected: MachineStatus) -> None:
        approval = HomingApproval(
            version.connection,
            version.version,
            expected.firmware_key,
            expected.process_id,
            "Station setup",
            (SYRINGE_PREPARATION_MODE,),
        )
        self.start(
            SYRINGE_PREPARATION_MODE,
            approval,
            expected,
            "",
            path_clear=True,
            preparation=version,
        )

    def start(
        self,
        axes: str,
        approval: HomingApproval,
        expected: MachineStatus,
        api_key: str,
        *,
        path_clear: bool,
        preparation: StationVersion | None = None,
    ) -> None:
        if not path_clear:
            raise ValueError(
                "Confirm that the complete homing path is clear for this request."
            )
        approval.verify(axes, expected)
        expected_syringe = None
        preparation_config = None
        if preparation is not None:
            if (
                axes != SYRINGE_PREPARATION_MODE
                or approval.station_version != preparation.version
                or approval.connection != preparation.connection
                or current_stations() != preparation
            ):
                raise ValueError(
                    "The station revision changed. Reload the preparation settings."
                )
            preparation_config = verify_preparation_ready(preparation, expected)
            expected_syringe = known_syringe_position(approval.connection, expected)
            if expected_syringe is None:
                raise MoonrakerError(
                    "Syringe position changed. Refresh status before preparation."
                )
        elif axes == SYRINGE_PREPARATION_MODE:
            raise ValueError("Validate the loaded syringe preparation settings.")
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
                args=(
                    axes,
                    approval,
                    expected,
                    api_key,
                    owned_leases,
                    preparation_config,
                    expected_syringe,
                ),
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
        preparation: SyringePreparation | None,
        expected_syringe: float | None,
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
                    if (
                        preparation is not None
                        and known_syringe_position(connection, before)
                        != expected_syringe
                    ):
                        raise MoonrakerError(
                            "Syringe position changed before preparation."
                        )
                    attempt_id = _begin(approval, axes)
                    self.progress = HomingProgress(
                        connection,
                        axes,
                        "Moving to dispensing reference"
                        if preparation is not None
                        else "Waiting for Klipper to finish homing",
                    )

                    def verifying() -> None:
                        self.progress = HomingProgress(
                            connection, axes, "Verifying homing result"
                        )

                    if preparation is not None:
                        after = client.prepare_syringe(before, preparation)
                    elif axes == SYRINGE_HOMING_MODE:
                        after = client.home_syringe(before, on_verify=verifying)
                    else:
                        after = client.home_axes(
                            axes,
                            before,
                            partial_clearance_z=approval.partial_clearance_z,
                            on_verify=verifying,
                        )
                _finish(attempt_id)
                self.progress = HomingProgress(
                    connection,
                    axes,
                    "Dispensing reference reached"
                    if preparation is not None
                    else "Homing complete",
                    status=after,
                )
            except Exception as error:
                if attempt_id is not None or axes in (
                    SYRINGE_HOMING_MODE,
                    SYRINGE_PREPARATION_MODE,
                ):
                    invalidate_syringe_position(connection)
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
                    connection,
                    axes,
                    "Preparation stopped"
                    if preparation is not None
                    else "Homing stopped",
                    error=message,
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
