from __future__ import annotations

import csv
import json
import re
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, fields
from math import isfinite
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.calibration import CalibrationRecord, CalibrationSession
from src.config import CALIBRATION

DATA_DIRECTORY = CALIBRATION.data_directory
SCHEMA_VERSION = 5
_RECORD_COLUMNS = tuple(field.name for field in fields(CalibrationRecord))
_BOOLEAN_COLUMNS = ("stable", "simulated", "included")
_WINDOW_COLUMNS = ("initial_stable_readings_g", "final_stable_readings_g")
_TEXT_COLUMNS = {
    "session_id",
    "measurement_id",
    "timestamp",
    "initial_timestamp",
    "final_timestamp",
    "calibration_point",
    "movement_unit",
    "exclusion_reason",
    "notes",
}
_INTEGER_COLUMNS = (
    "repetition",
    "motor_full_steps_per_rotation",
    "motor_microsteps_per_full_step",
)
_MODEL_COLUMNS = (
    "slope",
    "intercept",
    "equation",
    "r_squared",
    "rmse",
    "valid_measurements",
    "excluded_measurements",
    "minimum_microsteps",
    "maximum_microsteps",
    "minimum_volume_ml",
    "maximum_volume_ml",
    "calibration_temperature_c",
    "x_unit",
    "y_unit",
    "simulated",
)
_NOW = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
_SCHEMA = (
    """
    CREATE TABLE calibration_sessions (
        session_id TEXT PRIMARY KEY NOT NULL,
        name TEXT NOT NULL CHECK (length(trim(name)) > 0),
        syringe_id TEXT NOT NULL CHECK (length(trim(syringe_id)) > 0),
        operator TEXT NOT NULL,
        notes TEXT NOT NULL,
        mode TEXT NOT NULL CHECK (mode IN ('real', 'simulation')),
        balance_profile TEXT NOT NULL,
        created_at TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('open', 'completed', 'archived')),
        completed_at TEXT,
        archived_at TEXT,
        water_temperature_c REAL NOT NULL CHECK (water_temperature_c BETWEEN 0 AND 40),
        repetitions_per_point INTEGER NOT NULL CHECK (repetitions_per_point > 0),
        required_stable_readings INTEGER NOT NULL CHECK (required_stable_readings >= 2),
        stability_tolerance_mg REAL NOT NULL CHECK (stability_tolerance_mg > 0),
        measurement_timeout_s REAL NOT NULL CHECK (measurement_timeout_s > 0),
        full_steps_per_rotation INTEGER NOT NULL CHECK (full_steps_per_rotation > 0),
        microsteps INTEGER NOT NULL CHECK (microsteps > 0),
        rotation_distance_mm REAL NOT NULL CHECK (rotation_distance_mm > 0),
        CHECK ((status = 'archived') = (archived_at IS NOT NULL)),
        CHECK (status <> 'completed' OR completed_at IS NOT NULL),
        CHECK (status <> 'open' OR completed_at IS NULL)
    )
    """,
    """
    CREATE TABLE measurements (
        measurement_id TEXT PRIMARY KEY NOT NULL,
        session_id TEXT NOT NULL REFERENCES calibration_sessions(session_id),
        timestamp TEXT NOT NULL,
        initial_timestamp TEXT NOT NULL,
        final_timestamp TEXT NOT NULL,
        calibration_point TEXT NOT NULL,
        repetition INTEGER NOT NULL CHECK (repetition > 0),
        commanded_movement REAL NOT NULL CHECK (commanded_movement > 0),
        movement_unit TEXT NOT NULL CHECK (movement_unit IN
            ('mm', 'motor revolutions', 'full steps', 'microsteps')),
        commanded_full_steps REAL NOT NULL CHECK (commanded_full_steps > 0),
        commanded_microsteps REAL NOT NULL CHECK (commanded_microsteps > 0),
        nominal_motor_revolutions REAL NOT NULL CHECK (nominal_motor_revolutions > 0),
        nominal_linear_displacement_mm REAL NOT NULL CHECK (nominal_linear_displacement_mm > 0),
        motor_full_steps_per_rotation INTEGER NOT NULL CHECK (motor_full_steps_per_rotation > 0),
        motor_microsteps_per_full_step INTEGER NOT NULL CHECK (motor_microsteps_per_full_step > 0),
        motor_rotation_distance_mm REAL NOT NULL CHECK (motor_rotation_distance_mm > 0),
        initial_mass_g REAL NOT NULL,
        final_mass_g REAL NOT NULL CHECK (final_mass_g > initial_mass_g),
        net_water_mass_mg REAL NOT NULL CHECK (net_water_mass_mg > 0),
        water_temperature_c REAL NOT NULL CHECK (water_temperature_c BETWEEN 0 AND 40),
        water_density_g_ml REAL NOT NULL CHECK (water_density_g_ml > 0),
        calculated_volume_ml REAL NOT NULL CHECK (calculated_volume_ml > 0),
        calculated_volume_ul REAL NOT NULL CHECK (calculated_volume_ul > 0),
        stable INTEGER NOT NULL CHECK (stable = 1),
        simulated INTEGER NOT NULL CHECK (simulated IN (0, 1)),
        included INTEGER NOT NULL CHECK (included IN (0, 1)),
        exclusion_reason TEXT NOT NULL,
        notes TEXT NOT NULL,
        initial_stable_readings_g TEXT NOT NULL,
        final_stable_readings_g TEXT NOT NULL,
        CHECK (included = (length(trim(exclusion_reason)) = 0)),
        UNIQUE (session_id, commanded_microsteps, repetition),
        UNIQUE (session_id, initial_timestamp, final_timestamp),
        UNIQUE (session_id, measurement_id)
    )
    """,
    """
    CREATE TABLE calibration_models (
        model_id TEXT PRIMARY KEY NOT NULL,
        session_id TEXT NOT NULL REFERENCES calibration_sessions(session_id),
        created_at TEXT NOT NULL,
        slope REAL NOT NULL,
        intercept REAL NOT NULL,
        equation TEXT NOT NULL,
        r_squared REAL CHECK (r_squared BETWEEN 0 AND 1),
        rmse REAL NOT NULL CHECK (rmse >= 0),
        valid_measurements INTEGER NOT NULL CHECK (valid_measurements >= 2),
        excluded_measurements INTEGER NOT NULL CHECK (excluded_measurements >= 0),
        minimum_microsteps REAL NOT NULL CHECK (minimum_microsteps > 0),
        maximum_microsteps REAL NOT NULL CHECK (maximum_microsteps > minimum_microsteps),
        minimum_volume_ml REAL NOT NULL CHECK (minimum_volume_ml > 0),
        maximum_volume_ml REAL NOT NULL CHECK (maximum_volume_ml >= minimum_volume_ml),
        calibration_temperature_c REAL NOT NULL CHECK (calibration_temperature_c BETWEEN 0 AND 40),
        hardware_json TEXT NOT NULL CHECK (json_valid(hardware_json)),
        x_unit TEXT NOT NULL,
        y_unit TEXT NOT NULL,
        simulated INTEGER NOT NULL CHECK (simulated IN (0, 1)),
        validation_status TEXT NOT NULL DEFAULT 'pending'
            CHECK (validation_status IN ('pending', 'validated', 'legacy', 'simulation')),
        validated_at TEXT,
        validated_by TEXT,
        approval_status TEXT NOT NULL DEFAULT 'unapproved'
            CHECK (approval_status IN ('unapproved', 'approved', 'superseded')),
        approved_at TEXT,
        approved_by TEXT,
        CHECK (r_squared IS NOT NULL OR validation_status = 'legacy'),
        CHECK (approval_status = 'unapproved' OR validation_status = 'validated'),
        CHECK (simulated = 0 OR validation_status IN ('simulation', 'legacy')),
        CHECK ((validation_status = 'validated') =
            (validated_at IS NOT NULL AND validated_by IS NOT NULL)),
        CHECK ((approval_status IN ('approved', 'superseded')) =
            (approved_at IS NOT NULL AND approved_by IS NOT NULL)),
        UNIQUE (session_id, model_id)
    )
    """,
    """
    CREATE TABLE calibration_model_measurements (
        session_id TEXT NOT NULL,
        model_id TEXT NOT NULL,
        measurement_id TEXT NOT NULL,
        PRIMARY KEY (model_id, measurement_id),
        FOREIGN KEY (session_id, model_id) REFERENCES calibration_models(session_id, model_id),
        FOREIGN KEY (session_id, measurement_id) REFERENCES measurements(session_id, measurement_id)
    )
    """,
    """
    CREATE UNIQUE INDEX one_approved_calibration ON calibration_models (approval_status)
    WHERE approval_status = 'approved'
    """,
)

_AUTOMATION_SCHEMA = (
    """ALTER TABLE calibration_sessions ADD COLUMN leakage_validated INTEGER
        CHECK (leakage_validated IN (0, 1))""",
    """CREATE TABLE station_versions (
        version INTEGER PRIMARY KEY,
        configuration TEXT NOT NULL CHECK (json_valid(configuration)),
        moonraker_url TEXT NOT NULL,
        timeout_s REAL NOT NULL,
        firmware_key TEXT,
        validated_by TEXT,
        validated_at TEXT
    )""",
    """CREATE TABLE automation_runs (
        run_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL UNIQUE REFERENCES calibration_sessions(session_id),
        station_version INTEGER REFERENCES station_versions(version),
        kind TEXT NOT NULL CHECK (kind IN ('simulation', 'water_move', 'balance_move',
            'dry_syringe', 'wet_trial', 'repeated')),
        settings TEXT NOT NULL CHECK (json_valid(settings)),
        status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'cancelled', 'fault')),
        created_at TEXT NOT NULL,
        ended_at TEXT,
        error TEXT,
        confirmed_by TEXT,
        recovered_by TEXT,
        recovered_at TEXT
    )""",
    """CREATE UNIQUE INDEX one_active_automation_run ON automation_runs(status)
        WHERE status = 'running'""",
    """CREATE TABLE automation_trials (
        run_id TEXT NOT NULL REFERENCES automation_runs(run_id),
        trial_number INTEGER NOT NULL,
        repetition INTEGER NOT NULL,
        microsteps INTEGER NOT NULL,
        full_steps REAL NOT NULL,
        displacement_mm REAL NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'fault', 'cancelled', 'interrupted')),
        state TEXT NOT NULL,
        initial_mass_g REAL,
        final_mass_g REAL,
        net_mass_mg REAL,
        volume_ml REAL,
        transfer_s REAL,
        measurement_id TEXT REFERENCES measurements(measurement_id),
        error TEXT,
        exclusion_reason TEXT,
        started_at TEXT NOT NULL,
        ended_at TEXT,
        PRIMARY KEY (run_id, trial_number)
    )""",
)

_HOMING_SCHEMA = """
    CREATE TABLE homing_attempts (
        attempt_id INTEGER PRIMARY KEY,
        moonraker_url TEXT NOT NULL,
        station_version INTEGER REFERENCES station_versions(version),
        firmware_key TEXT NOT NULL,
        operator TEXT NOT NULL,
        axes TEXT NOT NULL CHECK (axes IN ('XYZ', 'X', 'Y', 'syringe')),
        started_at TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'fault')),
        error TEXT,
        recovered_by TEXT,
        recovered_at TEXT
    )
"""


def _unresolved_homing(connection: sqlite3.Connection) -> sqlite3.Row | None:
    return connection.execute(
        """SELECT * FROM homing_attempts WHERE status IN ('running', 'fault')
        AND recovered_at IS NULL ORDER BY attempt_id DESC LIMIT 1"""
    ).fetchone()


_XYZ_ROUTE_SCHEMA = (
    "ALTER TABLE station_versions ADD COLUMN xyz_firmware_key TEXT",
    "ALTER TABLE station_versions ADD COLUMN xyz_validated_by TEXT",
    """
    CREATE TABLE xyz_route_attempts (
        attempt_id INTEGER PRIMARY KEY,
        station_version INTEGER NOT NULL REFERENCES station_versions(version),
        status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'cancelled', 'fault')),
        started_at TEXT NOT NULL,
        error TEXT,
        recovered_by TEXT,
        recovered_at TEXT
    )
    """,
)


def _unresolved_xyz_route(connection: sqlite3.Connection) -> sqlite3.Row | None:
    return connection.execute(
        """SELECT a.*, s.moonraker_url, s.timeout_s FROM xyz_route_attempts a
        JOIN station_versions s ON a.station_version = s.version
        WHERE a.status IN ('running', 'fault') AND a.recovered_at IS NULL
        ORDER BY a.attempt_id DESC LIMIT 1"""
    ).fetchone()


def _insert(connection: sqlite3.Connection, table: str, values: dict[str, Any]) -> None:
    # Table and column names come from internal schemas. Bind all record values.
    columns = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    connection.execute(
        f"INSERT INTO {table} ({columns}) VALUES ({placeholders})",
        tuple(values.values()),
    )


def _insert_measurement(connection: sqlite3.Connection, values: dict[str, Any]) -> None:
    values = dict(values)
    for column in _WINDOW_COLUMNS:
        values[column] = json.dumps(values[column], allow_nan=False)
    _insert(connection, "measurements", values)


def _insert_model(
    connection: sqlite3.Connection,
    fit: dict[str, Any],
    status: str,
) -> str:
    model_id = uuid4().hex
    _insert(
        connection,
        "calibration_models",
        {
            "model_id": model_id,
            "session_id": fit["session_id"],
            "created_at": fit["fit_timestamp"],
            "hardware_json": json.dumps(fit["hardware_configuration"], allow_nan=False),
            "validation_status": status,
            **{column: fit[column] for column in _MODEL_COLUMNS},
        },
    )
    return model_id


def _read_legacy_data(connection: sqlite3.Connection, directory: Path) -> None:
    """Import the previous file format once, before committing schema version 1."""
    for metadata_path in sorted(directory.glob("*/session.json")):
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            not re.fullmatch(r"[0-9a-f]{32}", data["session_id"])
            or data["session_id"] != metadata_path.parent.name
        ):
            raise ValueError(f"Invalid legacy session identifier in {metadata_path}.")
        data.update(syringe_id="Unrecorded", balance_profile="legacy_unverified")
        session = CalibrationSession(**data)
        values = asdict(session)
        values.pop("leakage_validated")
        _insert(connection, "calibration_sessions", values)
        csv_path = metadata_path.with_name("measurements.csv")
        if csv_path.is_file():
            with csv_path.open(encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    values = {}
                    for column in _RECORD_COLUMNS:
                        if column in _WINDOW_COLUMNS:
                            values[column] = ()
                        elif column in _TEXT_COLUMNS:
                            values[column] = row[column]
                        elif column in _BOOLEAN_COLUMNS:
                            values[column] = {"true": True, "false": False}[
                                row[column].lower()
                            ]
                        elif column in _INTEGER_COLUMNS:
                            values[column] = int(row[column])
                        else:
                            values[column] = float(row[column])
                    if values["session_id"] != session.session_id or values[
                        "simulated"
                    ] != (session.mode == "simulation"):
                        raise ValueError(
                            f"Measurement source does not match {metadata_path}."
                        )
                    _insert_measurement(connection, values)
        model_path = metadata_path.with_name("calibration_model.json")
        if model_path.is_file():
            fit = json.loads(model_path.read_text(encoding="utf-8"))
            if fit["session_id"] != session.session_id:
                raise ValueError(f"Invalid legacy model session in {model_path}.")
            fit["equation"] = (
                f"volume_mL = {fit['slope']!r} * nominal_microsteps {fit['intercept']:+}"
            )
            _insert_model(connection, fit, "legacy")


def _initialize(connection: sqlite3.Connection, directory: Path) -> None:
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        return
    connection.execute("BEGIN IMMEDIATE")
    with connection:
        # Another process may have initialized the database while we waited.
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            try:
                for statement in _SCHEMA:
                    connection.execute(statement)
                _read_legacy_data(connection, directory)
            except (KeyError, TypeError, ValueError, sqlite3.IntegrityError) as error:
                raise ValueError(
                    f"Could not initialize calibration storage: {error}"
                ) from error
            version = 1
        if version == 1:
            for statement in _AUTOMATION_SCHEMA:
                connection.execute(statement)
            version = 2
        if version == 2:
            connection.execute(_HOMING_SCHEMA)
            version = 3
        if version == 3:
            for statement in _XYZ_ROUTE_SCHEMA:
                connection.execute(statement)
            version = 4
        if version == 4:
            connection.execute(
                "ALTER TABLE homing_attempts RENAME TO previous_homing_attempts"
            )
            connection.execute(_HOMING_SCHEMA)
            connection.execute(
                "INSERT INTO homing_attempts SELECT * FROM previous_homing_attempts"
            )
            connection.execute("DROP TABLE previous_homing_attempts")
            connection.execute("PRAGMA user_version = 5")
        elif version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported calibration database schema version {version}."
            )


@contextmanager
def _database(*, write: bool = False) -> Iterator[sqlite3.Connection]:
    directory = Path(DATA_DIRECTORY)
    directory.mkdir(parents=True, exist_ok=True)
    with closing(
        sqlite3.connect(directory / "calibration.db", timeout=10)
    ) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        _initialize(connection, directory)
        with connection:
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield connection


def create_session(session: CalibrationSession) -> None:
    with _database(write=True) as connection:
        _insert(connection, "calibration_sessions", asdict(session))


def _session_from_row(row: sqlite3.Row) -> CalibrationSession:
    values = dict(row)
    if values["leakage_validated"] is not None:
        values["leakage_validated"] = bool(values["leakage_validated"])
    return CalibrationSession(**values)


def list_sessions() -> list[CalibrationSession]:
    with _database() as connection:
        rows = connection.execute(
            "SELECT * FROM calibration_sessions ORDER BY created_at DESC, session_id"
        )
        return [_session_from_row(row) for row in rows]


def _load_session(
    connection: sqlite3.Connection, session_id: str
) -> CalibrationSession:
    row = connection.execute(
        "SELECT * FROM calibration_sessions WHERE session_id = ?", (session_id,)
    ).fetchone()
    if row is None:
        raise ValueError("Calibration session was not found.")
    return _session_from_row(row)


def load_session(session_id: str) -> CalibrationSession:
    with _database() as connection:
        return _load_session(connection, session_id)


def set_session_status(session_id: str, status: str) -> None:
    if status not in ("completed", "archived"):
        raise ValueError("Select completed or archived.")
    with _database(write=True) as connection:
        if connection.execute(
            "SELECT 1 FROM automation_runs WHERE session_id = ? AND status = 'running'",
            (session_id,),
        ).fetchone():
            raise ValueError("An active automation run controls this session.")
        session = _load_session(connection, session_id)
        if session.status == status:
            return
        if session.status == "archived" or (
            status == "completed" and session.status != "open"
        ):
            raise ValueError("This session can no longer make that status change.")
        if status == "completed":
            connection.execute(
                f"UPDATE calibration_sessions SET status = ?, completed_at = {_NOW} "
                "WHERE session_id = ?",
                (status, session_id),
            )
        else:
            connection.execute(
                f"UPDATE calibration_sessions SET status = ?, archived_at = {_NOW} "
                "WHERE session_id = ?",
                (status, session_id),
            )


def _require_open_session(
    connection: sqlite3.Connection, session_id: str
) -> CalibrationSession:
    session = _load_session(connection, session_id)
    if session.status != "open":
        raise ValueError("Measurements can only be changed in an open session.")
    return session


def _load_records(
    connection: sqlite3.Connection, session_id: str
) -> list[dict[str, Any]]:
    rows = connection.execute(
        "SELECT * FROM measurements WHERE session_id = ? ORDER BY timestamp, rowid",
        (session_id,),
    )
    records = []
    for row in rows:
        record = dict(row)
        for column in _BOOLEAN_COLUMNS:
            record[column] = bool(record[column])
        for column in _WINDOW_COLUMNS:
            record[column] = json.loads(record[column])
        record["measurement_status"] = "accepted" if record["included"] else "excluded"
        records.append(record)
    return records


def load_records(session_id: str) -> list[dict[str, Any]]:
    with _database() as connection:
        return _load_records(connection, session_id)


def append_record(session_id: str, record: CalibrationRecord) -> list[dict[str, Any]]:
    if record.session_id != session_id:
        raise ValueError("A record belongs to a different calibration session.")
    with _database(write=True) as connection:
        if connection.execute(
            "SELECT 1 FROM automation_runs WHERE session_id = ?", (session_id,)
        ).fetchone():
            raise ValueError("Manual measurements cannot be added to an automated run.")
        session = _require_open_session(connection, session_id)
        if record.simulated != (session.mode == "simulation"):
            raise ValueError(
                "Measurement source does not match the session balance mode."
            )
        if (
            record.water_temperature_c != session.water_temperature_c
            or record.motor_full_steps_per_rotation != session.full_steps_per_rotation
            or record.motor_microsteps_per_full_step != session.microsteps
            or record.motor_rotation_distance_mm != session.rotation_distance_mm
        ):
            raise ValueError(
                "Measurement settings do not match the calibration session."
            )
        if record.repetition > session.repetitions_per_point:
            raise ValueError(
                "Repetition is outside the configured range for this session."
            )
        values = asdict(record)
        # Equivalent commands in different units can differ by floating-point noise.
        # Use the first stored point's value for all its repetitions.
        same_point = connection.execute(
            """SELECT commanded_microsteps FROM measurements
            WHERE session_id = ? AND commanded_microsteps BETWEEN ? AND ?
            ORDER BY rowid LIMIT 1""",
            (
                session_id,
                record.commanded_microsteps - 1e-9,
                record.commanded_microsteps + 1e-9,
            ),
        ).fetchone()
        if same_point is not None:
            values["commanded_microsteps"] = same_point["commanded_microsteps"]
        try:
            _insert_measurement(connection, values)
        except sqlite3.IntegrityError as error:
            if error.sqlite_errorname in (
                "SQLITE_CONSTRAINT_PRIMARYKEY",
                "SQLITE_CONSTRAINT_UNIQUE",
            ):
                raise ValueError(
                    "This measurement or calibration point and repetition is already recorded."
                ) from error
            raise
        return _load_records(connection, session_id)


def set_record_inclusion(
    session_id: str,
    measurement_id: str,
    *,
    included: bool,
    reason: str = "",
) -> list[dict[str, Any]]:
    if not included and not reason.strip():
        raise ValueError("Provide a reason before excluding a measurement.")
    with _database(write=True) as connection:
        _require_open_session(connection, session_id)
        if connection.execute(
            "SELECT 1 FROM automation_runs WHERE session_id = ? AND status = 'running'",
            (session_id,),
        ).fetchone():
            raise ValueError("An active automation run controls this session.")
        updated = connection.execute(
            """UPDATE measurements SET included = ?, exclusion_reason = ?
            WHERE session_id = ? AND measurement_id = ?""",
            (included, "" if included else reason.strip(), session_id, measurement_id),
        )
        if updated.rowcount != 1:
            raise ValueError("Measurement was not found in this session.")
        return _load_records(connection, session_id)


def hardware_configuration(session: CalibrationSession) -> dict[str, Any]:
    balance = {
        "kern_adb_200_4_com6": "KERN ADB 200-4 / DIGITUS RS232 null modem / USB-RS232 / COM6 / 9600 baud",
        "simulation": "Simulated balance",
        "legacy_unverified": "Unrecorded legacy setup",
    }
    return {
        "syringe_id": session.syringe_id,
        "motor": "P1",
        "controller": "Klipper (manual)",
        "balance": balance.get(session.balance_profile, session.balance_profile),
        "full_steps_per_rotation": session.full_steps_per_rotation,
        "microsteps_per_full_step": session.microsteps,
        "rotation_distance_mm": session.rotation_distance_mm,
    }


def automation_context(session_id: str) -> dict[str, Any] | None:
    with _database() as connection:
        row = connection.execute(
            "SELECT kind, station_version, settings FROM automation_runs WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "kind": row["kind"],
            "station_version": row["station_version"],
            "stations": json.loads(row["settings"])["stations"],
        }


def save_model(session_id: str, source_ids: list[str] | None = None) -> str:
    """With no explicit sources, save at most one fit for the current measurements."""
    from src.analysis import fit_volume_model, model_to_dict

    with _database(write=True) as connection:
        session = _load_session(connection, session_id)
        if session.status == "archived":
            raise ValueError("Archived sessions are read-only.")
        records = _load_records(connection, session_id)
        included_ids = {row["measurement_id"] for row in records if row["included"]}
        if source_ids is None:
            for row in connection.execute(
                "SELECT * FROM calibration_models WHERE session_id = ? ORDER BY rowid DESC",
                (session_id,),
            ):
                if (
                    set(_model_dict(connection, row)["source_measurement_ids"])
                    == included_ids
                ):
                    return row["model_id"]
            source_ids = sorted(included_ids)
        elif len(source_ids) != len(included_ids) or set(source_ids) != included_ids:
            raise ValueError(
                "The included measurements changed. Refresh the fit before saving."
            )
        model = fit_volume_model(records)
        fit = model_to_dict(model)
        fit["hardware_configuration"] = hardware_configuration(session)
        run = connection.execute(
            "SELECT run_id, station_version, kind FROM automation_runs WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if run:
            fit["hardware_configuration"].update(
                dict(run), controller="Klipper (automated)"
            )
        if session.leakage_validated is not None:
            fit["hardware_configuration"]["leakage_validated"] = bool(
                session.leakage_validated
            )
        model_id = _insert_model(
            connection, fit, "simulation" if model.simulated else "pending"
        )
        connection.executemany(
            """INSERT INTO calibration_model_measurements
            (session_id, model_id, measurement_id) VALUES (?, ?, ?)""",
            ((session_id, model_id, measurement_id) for measurement_id in source_ids),
        )
        return model_id


def _model_dict(connection: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    model = dict(row)
    hardware = json.loads(model.pop("hardware_json"))
    accuracy_validation = hardware.pop("accuracy_validation", None)
    source_rows = connection.execute(
        """SELECT measurement_id FROM calibration_model_measurements
        WHERE model_id = ? ORDER BY measurement_id""",
        (model["model_id"],),
    )
    return {
        **model,
        "hardware_configuration": hardware,
        "accuracy_validation": accuracy_validation,
        "fit_timestamp": model["created_at"],
        "simulated": bool(model["simulated"]),
        "provisional": model["approval_status"] != "approved",
        "source_measurement_ids": [source["measurement_id"] for source in source_rows],
    }


def list_models(session_id: str) -> list[dict[str, Any]]:
    with _database() as connection:
        rows = connection.execute(
            """SELECT * FROM calibration_models WHERE session_id = ?
            ORDER BY created_at DESC, rowid DESC""",
            (session_id,),
        )
        return [_model_dict(connection, row) for row in rows]


def approved_model() -> dict[str, Any] | None:
    with _database() as connection:
        row = connection.execute(
            """SELECT m.* FROM calibration_models m JOIN calibration_sessions s USING (session_id)
            WHERE m.approval_status = 'approved' AND s.leakage_validated IS NOT 0"""
        ).fetchone()
        return _model_dict(connection, row) if row is not None else None


def review_model(
    model_id: str,
    reviewer: str,
    *,
    approve: bool = False,
    validation_session_id: str | None = None,
    tolerance_ml: float | None = None,
) -> None:
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("Enter the reviewer name.")
    with _database(write=True) as connection:
        row = connection.execute(
            "SELECT * FROM calibration_models WHERE model_id = ?", (model_id,)
        ).fetchone()
        if row is None:
            raise ValueError("Calibration model was not found.")
        model = _model_dict(connection, row)
        session = _load_session(connection, row["session_id"])
        if session.leakage_validated is False:
            raise ValueError(
                "Syringe leakage was unresolved for this session. Its models remain experimental."
            )
        run = connection.execute(
            "SELECT status FROM automation_runs WHERE session_id = ?",
            (session.session_id,),
        ).fetchone()
        if run and run["status"] != "completed":
            raise ValueError("Model review requires a completed automation run.")
        if (
            session.status != "completed"
            or session.mode != "real"
            or session.balance_profile == "legacy_unverified"
            or model["validation_status"] not in ("pending", "validated")
        ):
            raise ValueError(
                "Review requires a completed experimental session with verified hardware."
            )
        source_records = [
            record
            for record in _load_records(connection, session.session_id)
            if record["included"]
        ]
        current_ids = {record["measurement_id"] for record in source_records}
        if not current_ids or current_ids != set(model["source_measurement_ids"]):
            raise ValueError(
                "The source measurements differ from the completed session. Save a new fit."
            )
        if approve:
            if model["validation_status"] != "validated":
                raise ValueError("Validate this model before approving it.")
            if model["approval_status"] == "approved":
                return
            if not model["accuracy_validation"]:
                raise ValueError(
                    "Validate this model against independent measurements before approving it."
                )
            if model["approval_status"] == "superseded":
                raise ValueError(
                    "Save and validate a new version to replace the approved model."
                )
            connection.execute(
                """UPDATE calibration_models SET approval_status = 'superseded'
                WHERE approval_status = 'approved'"""
            )
            connection.execute(
                f"""UPDATE calibration_models SET approval_status = 'approved',
                approved_at = {_NOW}, approved_by = ? WHERE model_id = ?""",
                (reviewer, model_id),
            )
        elif not model["accuracy_validation"]:
            if not validation_session_id or validation_session_id == session.session_id:
                raise ValueError("Select an independent accuracy-test session.")
            if tolerance_ml is None or not isfinite(tolerance_ml) or tolerance_ml <= 0:
                raise ValueError("Enter a positive acceptance tolerance in mL.")
            independent = _load_session(connection, validation_session_id)
            independent_run = connection.execute(
                "SELECT status FROM automation_runs WHERE session_id = ?",
                (validation_session_id,),
            ).fetchone()
            if (
                independent.mode != "real"
                or independent.status != "completed"
                or independent.leakage_validated is False
                or independent.balance_profile != session.balance_profile
                or hardware_configuration(independent)
                != hardware_configuration(session)
                or (independent_run and independent_run["status"] != "completed")
            ):
                raise ValueError(
                    "Use a separate completed real session with matching verified hardware."
                )
            validation_records = [
                record
                for record in _load_records(connection, validation_session_id)
                if record["included"]
            ]
            source_captures = {
                (record["initial_timestamp"], record["final_timestamp"])
                for record in source_records
            }
            if any(
                (record["initial_timestamp"], record["final_timestamp"])
                in source_captures
                for record in validation_records
            ):
                raise ValueError("Accuracy testing must use new balance measurements.")
            movements = {
                record["commanded_microsteps"] for record in validation_records
            }
            if len(movements) < 2 or not all(
                model["minimum_microsteps"] <= movement <= model["maximum_microsteps"]
                for movement in movements
            ):
                raise ValueError(
                    "Use at least two independent displacement settings within the fitted range."
                )
            errors = [
                abs(
                    model["slope"] * record["commanded_microsteps"]
                    + model["intercept"]
                    - record["calculated_volume_ml"]
                )
                for record in validation_records
            ]
            if not all(isfinite(error) for error in errors):
                raise ValueError("Independent measurements must give finite errors.")
            max_error = max(errors)
            if max_error > tolerance_ml:
                raise ValueError(
                    f"Maximum independent error {max_error:.6g} mL exceeds tolerance {tolerance_ml:.6g} mL."
                )
            hardware = {
                **model["hardware_configuration"],
                "accuracy_validation": {
                    "session_id": validation_session_id,
                    "measurement_ids": [
                        record["measurement_id"] for record in validation_records
                    ],
                    "tolerance_ml": tolerance_ml,
                    "max_error_ml": max_error,
                    "mean_absolute_error_ml": sum(errors) / len(errors),
                },
            }
            connection.execute(
                f"""UPDATE calibration_models SET validation_status = 'validated',
                validated_at = {_NOW}, validated_by = ?, hardware_json = ? WHERE model_id = ?""",
                (reviewer, json.dumps(hardware, allow_nan=False), model_id),
            )


def backup_database() -> bytes:
    """Return a consistent standalone SQLite snapshot via the online backup API."""
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary) / "calibration.db"
        # Start no read transaction on the source connection during the backup.
        with _database() as source:
            source.commit()
            with closing(sqlite3.connect(destination)) as target:
                source.backup(target)
        return destination.read_bytes()
