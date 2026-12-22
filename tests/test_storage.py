import csv
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta

import pytest

from src import storage
from src.balance import MassMeasurement
from src.calibration import create_measurement_record, create_session


def test_v1_database_migrates_without_changing_legacy_session(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    session = create_session(name="Existing SQLite session")
    values = asdict(session)
    del values["leakage_validated"]
    with closing(sqlite3.connect(tmp_path / "calibration.db")) as db, db:
        for statement in storage._SCHEMA:
            db.execute(statement)
        storage._insert(db, "calibration_sessions", values)
        db.execute("PRAGMA user_version = 1")
    assert storage.load_session(session.session_id) == session
    with closing(sqlite3.connect(tmp_path / "calibration.db")) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == storage.SCHEMA_VERSION
        assert db.execute("SELECT COUNT(*) FROM automation_trials").fetchone()[0] == 0


def test_session_and_measurements_round_trip_sqlite(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    session = create_session(name="storage test")
    storage.create_session(session)
    record = create_measurement_record(
        session,
        movement=1.0,
        movement_unit="mm",
        repetition=1,
        initial=MassMeasurement(20.0, datetime.now(UTC), True, False),
        final=MassMeasurement(20.1, datetime.now(UTC), True, False),
    )

    saved_records = storage.append_record(session.session_id, record)

    assert storage.load_session(session.session_id) == session
    loaded_records = storage.load_records(session.session_id)
    assert len(saved_records) == len(loaded_records) == 1
    assert loaded_records[0]["measurement_id"] == record.measurement_id
    assert loaded_records[0]["included"] is True
    assert loaded_records[0]["net_water_mass_mg"] == record.net_water_mass_mg
    assert (tmp_path / "calibration.db").is_file()
    assert not list(tmp_path.rglob("*.csv"))


def test_v4_homing_migration_preserves_outstanding_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    with closing(sqlite3.connect(tmp_path / "calibration.db")) as db, db:
        for statement in (
            *storage._SCHEMA,
            *storage._AUTOMATION_SCHEMA,
            storage._HOMING_SCHEMA.replace(", 'syringe'", ""),
            *storage._XYZ_ROUTE_SCHEMA,
        ):
            db.execute(statement)
        db.execute(
            """INSERT INTO homing_attempts
            (attempt_id, moonraker_url, firmware_key, operator, axes, started_at, status, error)
            VALUES (5, 'http://mock-p1:7125', 'fixture', 'Operator', 'X', '2026-12-01',
                    'fault', 'Interrupted XYZ move')"""
        )
        db.execute("PRAGMA user_version = 4")
    with storage._database(write=True) as db:
        attempt = storage._unresolved_homing(db)
        assert (attempt["attempt_id"], attempt["axes"], attempt["error"]) == (
            5,
            "X",
            "Interrupted XYZ move",
        )
        db.execute("UPDATE homing_attempts SET axes = 'syringe' WHERE attempt_id = 5")


def test_exclusion_requires_reason_and_keeps_measurement(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    session = create_session(name="exclusion test")
    storage.create_session(session)
    record = create_measurement_record(
        session,
        movement=1.0,
        movement_unit="mm",
        repetition=1,
        initial=MassMeasurement(20.0, datetime.now(UTC), True, False),
        final=MassMeasurement(20.1, datetime.now(UTC), True, False),
    )
    storage.append_record(session.session_id, record)

    try:
        storage.set_record_inclusion(
            session.session_id,
            record.measurement_id,
            included=False,
        )
    except ValueError as error:
        assert "reason" in str(error)
    else:
        raise AssertionError("Excluding a measurement without a reason must fail.")

    updated = storage.set_record_inclusion(
        session.session_id,
        record.measurement_id,
        included=False,
        reason="Splash during dispense",
    )

    assert len(updated) == 1
    assert updated[0]["included"] is False
    assert updated[0]["exclusion_reason"] == "Splash during dispense"
    assert (
        storage.load_records(session.session_id)[0]["measurement_status"] == "excluded"
    )


def _record(session, movement=100, *, repetition=1, offset=0, mass_delta=0.0):
    timestamp = datetime(2026, 12, 1, tzinfo=UTC) + timedelta(seconds=offset)
    simulated = session.mode == "simulation"
    final_mass = 20 + movement * 0.0005 + mass_delta
    return create_measurement_record(
        session,
        movement=movement,
        movement_unit="microsteps",
        repetition=repetition,
        initial=MassMeasurement(20, timestamp, True, simulated, (20, 20)),
        final=MassMeasurement(
            final_mass,
            timestamp + timedelta(seconds=1),
            True,
            simulated,
            (final_mass, final_mass),
        ),
    )


def test_schema_is_idempotent_and_enforces_foreign_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    assert storage.list_sessions() == storage.list_sessions() == []
    with storage._database(write=True) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == storage.SCHEMA_VERSION
        assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            storage._insert_measurement(
                db, asdict(_record(create_session(name="Missing")))
            )
        db.execute("PRAGMA user_version = 999")
    with pytest.raises(ValueError, match="Unsupported calibration database schema"):
        storage.list_sessions()


def test_duplicate_prevention_including_concurrent_writers(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    session = create_session(name="Duplicate check")
    storage.create_session(session)
    first = _record(session)
    second = _record(session, movement=100 + 1e-10, offset=5)

    def attempt(record):
        try:
            storage.append_record(session.session_id, record)
        except ValueError as error:
            assert "already recorded" in str(error)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, (first, second))) == [False, True]
    saved = storage.load_records(session.session_id)
    assert len(saved) == 1
    assert saved[0]["initial_stable_readings_g"] == [20, 20]
    winning = first if saved[0]["measurement_id"] == first.measurement_id else second
    with pytest.raises(ValueError, match="already recorded"):
        storage.append_record(session.session_id, replace(winning, repetition=2))
    replicate = _record(session, movement=100 + 2e-10, repetition=2, offset=10)
    saved = storage.append_record(session.session_id, replicate)
    assert saved[0]["commanded_microsteps"] == saved[1]["commanded_microsteps"]


def test_session_history_and_simulation_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    real = create_session(name="Experimental", syringe_id="P1-22", operator="Operator")
    sim = create_session(name="Simulation", mode="simulation")
    storage.create_session(real)
    storage.create_session(sim)
    with pytest.raises(ValueError, match="balance mode"):
        storage.append_record(
            real.session_id, replace(_record(sim), session_id=real.session_id)
        )
    storage.append_record(sim.session_id, _record(sim))
    storage.append_record(real.session_id, _record(real))
    storage.set_session_status(real.session_id, "completed")
    with pytest.raises(ValueError, match="open session"):
        storage.append_record(real.session_id, _record(real, 200, offset=2))
    storage.set_session_status(real.session_id, "archived")
    historical = storage.load_session(real.session_id)
    assert historical.status == "archived"
    assert historical.completed_at and historical.archived_at
    assert historical.syringe_id == "P1-22"
    assert historical.operator == "Operator"
    assert {item.session_id for item in storage.list_sessions()} == {
        real.session_id,
        sim.session_id,
    }
    assert not storage.load_records(real.session_id)[0]["simulated"]
    assert storage.load_records(sim.session_id)[0]["simulated"]


def test_model_versions_review_and_backup(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    session = create_session(name="Model versions")
    storage.create_session(session)
    initial = _record(session)
    extra = _record(session, 200, offset=3)
    third = _record(session, 300, offset=6)
    for record in (initial, extra, third):
        storage.append_record(session.session_id, record)
    first_ids = [record.measurement_id for record in (initial, extra, third)]
    first_model = storage.save_model(session.session_id, first_ids)
    assert storage.approved_model() is None
    storage.set_record_inclusion(
        session.session_id,
        third.measurement_id,
        included=False,
        reason="Splash during dispense",
    )
    with pytest.raises(ValueError, match="included measurements changed"):
        storage.save_model(session.session_id, first_ids)
    final_ids = first_ids[:2]
    second_model = storage.save_model(session.session_id, final_ids)
    storage.set_session_status(session.session_id, "completed")
    with pytest.raises(ValueError, match="source measurements differ"):
        storage.review_model(first_model, "Reviewer")
    with pytest.raises(ValueError, match="Validate"):
        storage.review_model(second_model, "Reviewer", approve=True)
    with pytest.raises(ValueError, match="independent accuracy-test session"):
        storage.review_model(second_model, "Reviewer")
    independent = create_session(name="Independent accuracy check")
    storage.create_session(independent)
    for movement in (100, 200):
        storage.append_record(
            independent.session_id,
            _record(independent, movement, offset=movement, mass_delta=0.0005),
        )
    storage.set_session_status(independent.session_id, "completed")
    with pytest.raises(ValueError, match="exceeds tolerance"):
        storage.review_model(
            second_model,
            "Reviewer",
            validation_session_id=independent.session_id,
            tolerance_ml=0.0001,
        )
    evidence = {"validation_session_id": independent.session_id, "tolerance_ml": 0.001}
    storage.review_model(second_model, "Reviewer", **evidence)
    assert storage.approved_model() is None
    storage.review_model(second_model, "Approver", approve=True)
    assert storage.approved_model()["model_id"] == second_model
    replacement = storage.save_model(session.session_id, final_ids)
    storage.review_model(replacement, "Reviewer", **evidence)
    storage.review_model(replacement, "Approver", approve=True)
    models = {
        model["model_id"]: model for model in storage.list_models(session.session_id)
    }
    assert set(models[first_model]["source_measurement_ids"]) == set(first_ids)
    assert models[second_model]["approval_status"] == "superseded"
    assert models[second_model]["approved_by"] == "Approver"
    approved = models[replacement]
    assert approved == storage.approved_model()
    assert set(approved["source_measurement_ids"]) == set(final_ids)
    assert approved["validation_status"] == "validated"
    assert approved["accuracy_validation"]["session_id"] == independent.session_id
    assert approved["r_squared"] == pytest.approx(1.0)
    assert approved["rmse"] == pytest.approx(0.0, abs=1e-12)
    assert approved["minimum_microsteps"] == 100
    assert approved["maximum_microsteps"] == 200
    assert "volume_mL" in approved["equation"]

    backup = tmp_path / "restored.db"
    backup.write_bytes(storage.backup_database())
    with closing(sqlite3.connect(backup)) as restored:
        assert restored.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not restored.execute("PRAGMA foreign_key_check").fetchall()
        assert restored.execute("SELECT COUNT(*) FROM measurements").fetchone() == (5,)
        assert restored.execute(
            "SELECT model_id FROM calibration_models WHERE approval_status = 'approved'"
        ).fetchone() == (replacement,)


def test_simulation_model_cannot_be_approved(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    session = create_session(name="Simulation fit", mode="simulation")
    storage.create_session(session)
    records = [_record(session), _record(session, 200, offset=5)]
    for record in records:
        storage.append_record(session.session_id, record)
    model_id = storage.save_model(
        session.session_id, [record.measurement_id for record in records]
    )
    storage.set_session_status(session.session_id, "completed")
    assert (
        storage.list_models(session.session_id)[0]["validation_status"] == "simulation"
    )
    with pytest.raises(ValueError, match="experimental session"):
        storage.review_model(model_id, "Reviewer")
    assert storage.approved_model() is None


def test_legacy_csv_and_json_are_imported_once(tmp_path, monkeypatch):
    from src.analysis import fit_volume_model, model_to_dict

    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    session = create_session(name="Prior file format")
    legacy = tmp_path / session.session_id
    legacy.mkdir()
    metadata = asdict(session)
    for key in (
        "syringe_id",
        "balance_profile",
        "status",
        "completed_at",
        "archived_at",
    ):
        del metadata[key]
    (legacy / "session.json").write_text(json.dumps(metadata), encoding="utf-8")
    old_records = [asdict(_record(session)), asdict(_record(session, 200, offset=3))]
    for record in old_records:
        del record["initial_stable_readings_g"], record["final_stable_readings_g"]
    with (legacy / "measurements.csv").open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(csv_file, list(old_records[0]))
        writer.writeheader()
        writer.writerows(old_records)
    fit = model_to_dict(fit_volume_model(old_records))
    del fit["equation"]
    (legacy / "calibration_model.json").write_text(json.dumps(fit), encoding="utf-8")
    assert storage.list_sessions()[0].balance_profile == "legacy_unverified"
    assert len(storage.load_records(session.session_id)) == 2
    (legacy_model,) = storage.list_models(session.session_id)
    assert legacy_model["validation_status"] == "legacy"
    assert legacy_model["source_measurement_ids"] == []
    (legacy / "measurements.csv").write_text("", encoding="utf-8")
    assert len(storage.load_records(session.session_id)) == 2
    assert storage.list_models(session.session_id) == [legacy_model]
