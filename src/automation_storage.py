"""Durable run, commissioning and station records in the calibration database."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from uuid import uuid4

from src.calibration import CalibrationRecord, CalibrationSession
from src.moonraker import Connection, verify_preparation_limits
from src.stations import XYZ, StationDraft, Stations, XYZRoute
from src.storage import (
    _database,
    _insert,
    _insert_measurement,
    _unresolved_homing,
    _unresolved_xyz_route,
)
from src.syringe import SyringeStroke


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class StationVersion:
    version: int
    stations: Stations | StationDraft
    connection: Connection
    firmware_key: str | None
    validated_by: str | None
    operator: str = ""
    xyz_firmware_key: str | None = None
    xyz_validated_by: str | None = None
    post_homing_xyz: XYZ | None = None
    loaded_syringe_validated: bool = False
    syringe_preparation_validated: bool = False
    syringe_preparation_firmware_key: str | None = None

    @property
    def draft(self) -> StationDraft:
        return (
            self.stations
            if isinstance(self.stations, StationDraft)
            else StationDraft(
                {**asdict(self.stations), "post_homing_xyz": self.post_homing_xyz}
            )
        )

    def validated_stations(self) -> Stations:
        if not (
            self.firmware_key
            and self.validated_by
            and isinstance(self.stations, Stations)
        ):
            raise ValueError("Live motion requires a validated station revision.")
        return self.stations

    def validated_xyz(self) -> tuple[XYZRoute, str]:
        if self.xyz_firmware_key and self.xyz_validated_by:
            return self.draft.for_xyz(), self.xyz_firmware_key
        if self.firmware_key and self.validated_by:
            return self.draft.for_xyz(), self.firmware_key
        raise ValueError("Validate the XYZ route in Station setup first.")


def _station_version(row) -> StationVersion | None:
    if row is None:
        return None
    configuration = json.loads(row["configuration"])
    operator = configuration.pop("operator", row["validated_by"] or "")
    loaded_syringe_validated = (
        configuration.pop("loaded_syringe_validated", False) is True
    )
    syringe_preparation_validated = (
        configuration.pop("syringe_preparation_validated", False) is True
    )
    preparation_key = configuration.pop("syringe_preparation_firmware_key", None)
    if (
        preparation_key is None
        and syringe_preparation_validated
        and loaded_syringe_validated
    ):
        preparation_key = row["firmware_key"]
    return StationVersion(
        row["version"],
        Stations.from_dict(configuration)
        if row["firmware_key"]
        else StationDraft(configuration),
        Connection(row["moonraker_url"], row["timeout_s"]),
        row["firmware_key"],
        row["validated_by"],
        operator,
        row["xyz_firmware_key"],
        row["xyz_validated_by"],
        StationDraft(configuration).post_homing_xyz if row["firmware_key"] else None,
        loaded_syringe_validated,
        bool(preparation_key),
        preparation_key,
    )


def current_stations() -> StationVersion | None:
    with _database() as db:
        return _station_version(
            db.execute(
                "SELECT * FROM station_versions ORDER BY version DESC LIMIT 1"
            ).fetchone()
        )


def save_stations(
    config: Stations | StationDraft,
    connection: Connection,
    previous_version: int | None,
    *,
    firmware_key: str | None = None,
    validated_by: str | None = None,
    operator: str = "",
    xyz_firmware_key: str | None = None,
    xyz_validated_by: str | None = None,
    loaded_syringe_validated: bool = False,
    syringe_preparation_validated: bool = False,
    syringe_preparation_firmware_key: str | None = None,
) -> int:
    draft = config if isinstance(config, StationDraft) else StationDraft(asdict(config))
    if loaded_syringe_validated and not firmware_key:
        raise ValueError(
            "Validate the full station configuration and firmware with the loaded syringe."
        )
    if syringe_preparation_firmware_key:
        verify_preparation_limits(draft.for_syringe_preparation())
        connection.validate()
        syringe_preparation_validated = True
    elif syringe_preparation_validated and not loaded_syringe_validated:
        raise ValueError(
            "Validate the loaded syringe limits before enabling preparation."
        )
    if bool(firmware_key) != bool(validated_by and validated_by.strip()):
        raise ValueError(
            "Station validation requires a firmware snapshot and an operator."
        )
    if firmware_key:
        draft.for_motion()
        connection.validate()
    if bool(xyz_firmware_key) != bool(xyz_validated_by and xyz_validated_by.strip()):
        raise ValueError("XYZ validation requires a firmware snapshot and an operator.")
    if xyz_firmware_key:
        draft.for_xyz()
        connection.validate()
    configuration = json.dumps(
        {
            **draft.data,
            "operator": operator or validated_by or "",
            "loaded_syringe_validated": loaded_syringe_validated,
            "syringe_preparation_validated": syringe_preparation_validated,
            "syringe_preparation_firmware_key": syringe_preparation_firmware_key,
        },
        allow_nan=False,
    )
    with _database(write=True) as db:
        validation = (
            firmware_key or xyz_firmware_key or syringe_preparation_firmware_key
        )
        homing = _unresolved_homing(db)
        if homing and (homing["status"] == "running" or validation):
            raise ValueError(
                "Finish or recover homing before changing the active station revision."
            )
        attempt = _unresolved_xyz_route(db)
        if attempt and (attempt["status"] == "running" or validation):
            raise ValueError(
                "Finish or recover the XYZ route test before validating or editing stations."
            )
        if db.execute(
            "SELECT 1 FROM automation_runs WHERE kind <> 'simulation' AND status = 'running'"
        ).fetchone():
            raise ValueError(
                "Wait for the live worker before editing station configuration."
            )
        version = db.execute("SELECT max(version) FROM station_versions").fetchone()[0]
        if version != previous_version:
            raise ValueError(
                "Station configuration changed. Reload the current revision."
            )
        if (
            validation
            and db.execute(
                """SELECT 1 FROM automation_runs WHERE kind <> 'simulation'
            AND status = 'fault' AND recovered_at IS NULL"""
            ).fetchone()
        ):
            raise ValueError("Recover the machine fault before validating stations.")
        return db.execute(
            """INSERT INTO station_versions
               (configuration, moonraker_url, timeout_s, firmware_key, validated_by, validated_at,
                xyz_firmware_key, xyz_validated_by)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                configuration,
                connection.url,
                connection.timeout_s,
                firmware_key,
                validated_by if firmware_key else None,
                _now() if firmware_key else None,
                xyz_firmware_key,
                xyz_validated_by if xyz_firmware_key else None,
            ),
        ).lastrowid


def create_run(
    session: CalibrationSession,
    kind: str,
    station_version: StationVersion | None,
    settings: dict,
    max_steps: int,
) -> str:
    if kind == "simulation":
        if session.mode != "simulation" or station_version is not None:
            raise ValueError("Simulation requires a simulated session and fixture.")
    elif session.mode != "real" or session.leakage_validated is None:
        raise ValueError(
            "Live runs require real hardware and an explicit leakage status."
        )
    with _database(write=True) as db:
        if db.execute(
            "SELECT 1 FROM automation_runs WHERE status = 'running'"
        ).fetchone():
            raise ValueError(
                "An existing run is active or awaiting interrupted-run recovery."
            )
        if kind != "simulation":
            if _unresolved_xyz_route(db):
                raise ValueError(
                    "Finish or recover the XYZ route test before live calibration."
                )
            if _unresolved_homing(db):
                raise ValueError(
                    "Finish or recover the outstanding homing attempt before live calibration."
                )
            if db.execute(
                """SELECT 1 FROM automation_runs WHERE kind <> 'simulation'
                AND status = 'fault' AND recovered_at IS NULL"""
            ).fetchone():
                raise ValueError(
                    "Inspect and recover the outstanding hardware fault first."
                )
            current = db.execute(
                "SELECT * FROM station_versions ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if not (
                station_version
                and station_version.firmware_key
                and _station_version(current) == station_version
            ):
                raise ValueError(
                    "Live motion requires the current validated station revision."
                )
            if (
                kind in ("dry_syringe", "wet_trial", "repeated")
                and not station_version.loaded_syringe_validated
            ):
                raise ValueError(
                    "Validate the loaded syringe stroke and dispensing reference in Station setup."
                )
            if kind in ("wet_trial", "repeated"):
                evidence = {
                    row["kind"]: row["max_steps"]
                    for row in db.execute(
                        """SELECT kind, max(CAST(json_extract(settings, '$.max_steps') AS INTEGER)) AS max_steps
                        FROM automation_runs WHERE station_version = ? AND status = 'completed'
                        AND confirmed_by IS NOT NULL GROUP BY kind""",
                        (station_version.version,),
                    )
                }
                if (
                    not {"water_move", "balance_move"}.issubset(evidence)
                    or evidence.get("dry_syringe", 0) < max_steps
                ):
                    raise ValueError(
                        "Confirm both station moves and a dry syringe stroke at least this large."
                    )
                if kind == "repeated" and evidence.get("wet_trial", 0) < max_steps:
                    raise ValueError(
                        "Confirm a completed single wet trial at least this large first."
                    )
        run_id = uuid4().hex
        _insert(db, "calibration_sessions", asdict(session))
        _insert(
            db,
            "automation_runs",
            {
                "run_id": run_id,
                "session_id": session.session_id,
                "kind": kind,
                "station_version": station_version.version if station_version else None,
                "status": "running",
                "created_at": _now(),
                "settings": json.dumps(
                    {**settings, "max_steps": max_steps}, allow_nan=False
                ),
            },
        )
        return run_id


def begin_trial(
    run_id: str, trial: int, repetition: int, stroke: SyringeStroke
) -> None:
    with _database(write=True) as db:
        _insert(
            db,
            "automation_trials",
            {
                "run_id": run_id,
                "trial_number": trial,
                "repetition": repetition,
                "microsteps": stroke.microsteps,
                "full_steps": stroke.full_steps,
                "displacement_mm": stroke.displacement,
                "status": "running",
                "state": "PREFLIGHT",
                "started_at": _now(),
            },
        )


def update_trial(
    run_id: str,
    trial: int,
    state: str,
    *,
    initial: float | None = None,
    final: float | None = None,
    transfer: float | None = None,
    net_mass_mg: float | None = None,
    volume_ml: float | None = None,
    record: CalibrationRecord | None = None,
) -> None:
    with _database(write=True) as db:
        if record:
            _insert_measurement(db, asdict(record))
        changed = db.execute(
            """UPDATE automation_trials SET state = ?,
            initial_mass_g = coalesce(?, initial_mass_g), final_mass_g = coalesce(?, final_mass_g),
            net_mass_mg = coalesce(?, net_mass_mg), volume_ml = coalesce(?, volume_ml),
            transfer_s = coalesce(?, transfer_s), measurement_id = coalesce(?, measurement_id),
            status = coalesce(?, status), ended_at = coalesce(?, ended_at)
            WHERE run_id = ? AND trial_number = ? AND status = 'running'""",
            (
                state,
                initial,
                final,
                net_mass_mg,
                volume_ml,
                transfer,
                record.measurement_id if record else None,
                "completed" if record else None,
                _now() if record else None,
                run_id,
                trial,
            ),
        )
        if changed.rowcount != 1:
            raise RuntimeError("The active trial record is unavailable.")


def finish_run(run_id: str, status: str, error: str | None = None) -> None:
    with _database(write=True) as db:
        now = _now()
        if status != "completed":
            db.execute(
                """UPDATE automation_trials SET status = ?, ended_at = ?, error = ?, exclusion_reason = ?
                WHERE run_id = ? AND status = 'running'""",
                (status, now, error, error or status, run_id),
            )
        db.execute(
            """UPDATE calibration_sessions SET status = 'completed', completed_at = ?
            WHERE session_id = (SELECT session_id FROM automation_runs WHERE run_id = ? AND status = 'running')""",
            (now, run_id),
        )
        db.execute(
            "UPDATE automation_runs SET status = ?, ended_at = ?, error = ? WHERE run_id = ? AND status = 'running'",
            (status, now, error, run_id),
        )


def runs() -> list[dict]:
    with _database() as db:
        return [
            dict(row)
            for row in db.execute(
                """SELECT r.*, s.operator, s.leakage_validated, s.water_temperature_c
            FROM automation_runs r JOIN calibration_sessions s
            USING (session_id) ORDER BY r.created_at DESC"""
            )
        ]


def trials(run_id: str) -> list[dict]:
    with _database() as db:
        return [
            dict(row)
            for row in db.execute(
                """SELECT t.*, r.session_id, r.station_version, s.mode, s.leakage_validated,
            s.water_temperature_c,
            json_extract(r.settings, '$.stations.aspiration_speed') AS aspiration_speed_mm_s,
            json_extract(r.settings, '$.stations.dispensing_speed') AS dispensing_speed_mm_s,
            json_extract(r.settings, '$.stations.aspiration_settle') AS aspiration_settling_s,
            json_extract(r.settings, '$.stations.dispensing_settle') AS dispensing_settling_s
            FROM automation_trials t JOIN automation_runs r USING (run_id)
            JOIN calibration_sessions s USING (session_id)
            WHERE t.run_id = ? ORDER BY t.trial_number""",
                (run_id,),
            )
        ]


def mark_station_reached(run_id: str) -> None:
    with _database(write=True) as db:
        db.execute(
            """UPDATE automation_runs SET settings = json_set(settings, '$.reached_work', 1)
            WHERE run_id = ? AND status = 'running'""",
            (run_id,),
        )


def confirm_commissioning(run_id: str, operator: str) -> None:
    if not operator.strip():
        raise ValueError("Enter the supervising operator.")
    with _database(write=True) as db:
        result = db.execute(
            """UPDATE automation_runs SET confirmed_by = ? WHERE run_id = ? AND status = 'completed'
            AND confirmed_by IS NULL AND (kind IN ('dry_syringe', 'wet_trial')
                OR json_extract(settings, '$.reached_work') = 1)
            AND station_version = (SELECT max(version) FROM station_versions)""",
            (operator.strip(), run_id),
        )
        if result.rowcount != 1:
            raise ValueError(
                "This record is no longer eligible for commissioning confirmation."
            )


def recover_run(run_id: str, operator: str) -> None:
    """Call only while holding the exclusive machine lease and with no local worker."""
    if not operator.strip():
        raise ValueError("Enter the operator who inspected the machine.")
    with _database(write=True) as db:
        run = db.execute(
            "SELECT * FROM automation_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if (
            run is None
            or run["status"] not in ("running", "fault")
            or run["recovered_at"]
        ):
            raise ValueError("There is no outstanding interruption for this run.")
        now = _now()
        db.execute(
            """UPDATE automation_trials SET status = 'interrupted', ended_at = ?,
            error = 'Worker interrupted', exclusion_reason = 'Worker interrupted'
            WHERE run_id = ? AND status = 'running'""",
            (now, run_id),
        )
        db.execute(
            """UPDATE automation_runs SET status = 'fault', ended_at = coalesce(ended_at, ?),
            error = coalesce(error, 'Worker interrupted'), recovered_by = ?, recovered_at = ?
            WHERE run_id = ?""",
            (now, operator.strip(), now, run_id),
        )
        db.execute(
            """UPDATE calibration_sessions SET status = 'completed', completed_at = ?
            WHERE session_id = ? AND status = 'open'""",
            (now, run["session_id"]),
        )
        if run["kind"] != "simulation":
            db.execute(
                """INSERT INTO station_versions (configuration, moonraker_url, timeout_s)
                SELECT configuration, moonraker_url, timeout_s FROM station_versions ORDER BY version DESC LIMIT 1"""
            )
