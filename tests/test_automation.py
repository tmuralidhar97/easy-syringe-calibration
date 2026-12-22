from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest
from streamlit.testing.v1 import AppTest

from src import automation, storage
from src import automation_storage as repository
from src.analysis import fit_volume_model, grouped_summary
from src.automation import Request, SimulatedMotion, State, Worker, preview
from src.balance import SimulatedBalance
from src.calibration import create_session
from src.hardware_access import HardwareLease
from src.moonraker import (
    Connection,
    MachineStatus,
    UncertainMotion,
    record_syringe_position,
)
from src.safety import Move, plan_station, validate_move
from src.stations import SIMULATION_STATIONS as FIXTURE
from src.stations import StationDraft
from src.syringe import stroke_for


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)


def simulation(*, steps=(1600, 3200), repetitions=2, stations=FIXTURE, water=50):
    return Request(
        create_session(
            name="Simulation", mode="simulation", repetitions_per_point=repetitions
        ),
        "simulation",
        steps,
        water,
        simulation_fixture=stations,
    )


def test_simulated_strokes_use_the_session_motor_configuration():
    request = simulation(steps=(3200,))
    request = replace(request, session=replace(request.session, microsteps=32))
    (stroke,) = request.validate()
    assert stroke.displacement == pytest.approx(0.5)


def live(kind, revision, *, steps=(3200,), leakage=False, **settings):
    return Request(
        create_session(
            name=kind,
            operator="Operator",
            mode="real",
            repetitions_per_point=1,
            leakage_validated=leakage,
        ),
        kind,
        steps,
        50,
        version=revision,
        **{
            "authorized": True,
            "reference_verified": True,
            "fixture_verified": True,
            "expected_start": (10, 10, 40),
            **settings,
        },
    )


def fixture_revision():
    repository.save_stations(
        FIXTURE,
        Connection("http://mock-p1:7125"),
        None,
        firmware_key="config",
        validated_by="Operator",
        loaded_syringe_validated=True,
    )
    return repository.current_stations()


def join(run):
    run.thread.join(5)
    assert not run.thread.is_alive()
    return run.snapshot()


@pytest.mark.parametrize(
    "changes",
    [
        {"minimum": (10, 0, 70)},
        {"travel_z": 15},
        {"upward_z_sign": -1},
        {"syringe_minimum": 1},
        {"dispensing_speed": float("nan")},
        {"geometry_notes": " "},
    ],
)
def test_station_validation_rejects_bad_geometry_or_limits(changes):
    with pytest.raises(ValueError):
        replace(FIXTURE, **changes).validate()


def test_z_first_movements_and_unknown_column_rejection():
    plan = plan_station(FIXTURE, FIXTURE.source.work, FIXTURE.balance)
    assert [move.target for move in plan] == [
        FIXTURE.source.approach,
        (10, 10, 40),
        (50, 25, 40),
        FIXTURE.balance.approach,
        FIXTURE.balance.work,
    ]
    assert [step.speed for step in plan] == [8, 8, 30, 8, 8]
    with pytest.raises(ValueError, match="validated travel height"):
        validate_move(FIXTURE, Move(FIXTURE.source.work, (50, 25, 40), 8))
    with pytest.raises(ValueError, match="verified travel height"):
        preview(FIXTURE, (15, 15, 20))


def test_incomplete_draft_cannot_be_validated_or_open_hardware(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An incomplete draft must not open hardware.")

    monkeypatch.setattr(automation, "_hardware", forbidden)
    monkeypatch.setattr(Connection, "validate", forbidden)
    draft = StationDraft(
        {"travel_z": 335.0, "xy_speed": 10.0, "syringe_reference": None}
    )
    connection = Connection("")
    revision = repository.save_stations(draft, connection, None)
    saved = repository.current_stations()
    assert saved.draft == draft
    assert saved.firmware_key is None
    with pytest.raises(ValueError, match="Physical dispensing reference"):
        repository.save_stations(
            draft, connection, revision, firmware_key="config", validated_by="Operator"
        )
    with pytest.raises(ValueError, match="requires validated stations"):
        Worker().start(live("water_move", saved))
    assert not repository.runs()


def test_absolute_syringe_targets_respect_separate_physical_reference():
    config = replace(
        FIXTURE,
        syringe_reference=4,
        syringe_minimum=1,
        syringe_maximum=5,
        controller_reference=10.5,
    )
    stroke = stroke_for(config, 4800)
    assert (stroke.full_steps, stroke.displacement) == (300, 1.5)
    assert (stroke.aspiration_target, stroke.dispense_target) == (9.0, 10.5)
    with pytest.raises(ValueError, match="exceeds validated syringe"):
        stroke_for(config, 9601)
    with pytest.raises(ValueError, match="whole microsteps"):
        stroke_for(config, 1.5)


def test_simulated_lifecycle_and_calibration_persistence():
    request = simulation()
    run = Worker().start(request)
    snapshot = join(run)
    assert snapshot["state"] == State.COMPLETED
    assert snapshot["completed"] == snapshot["total"] == 4
    first = snapshot["log"]
    states = [
        State.MEASURE_INITIAL_MASS,
        State.MOVE_TO_SOURCE,
        State.ASPIRATE,
        State.ASPIRATION_SETTLE,
        State.RETRACT_FROM_SOURCE,
        State.MOVE_TO_BALANCE,
        State.DISPENSE,
        State.RETRACT_FROM_BALANCE,
        State.DISPENSING_SETTLE,
        State.MEASURE_FINAL_MASS,
        State.CALCULATE_RESULT,
        State.SAVE_MEASUREMENT,
        State.NEXT_REPETITION,
    ]
    assert [first.index(state) for state in states] == sorted(
        first.index(state) for state in states
    )
    (record,) = repository.runs()
    assert record["kind"] == "simulation"
    trials = repository.trials(run.run_id)
    assert [(row["microsteps"], row["repetition"]) for row in trials] == [
        (1600, 1),
        (1600, 2),
        (3200, 1),
        (3200, 2),
    ]
    assert all(row["status"] == "completed" and row["transfer_s"] > 0 for row in trials)
    assert trials[-1]["initial_mass_g"] > trials[0]["initial_mass_g"]
    rows = storage.load_records(request.session.session_id)
    assert fit_volume_model(rows).simulated
    assert list(grouped_summary(rows)["measurement_count"]) == [2, 2]
    assert storage.load_session(request.session.session_id).status == "completed"


def test_capacity_is_cumulative_and_source_is_reserved():
    config = replace(FIXTURE, max_load_g=20.40)
    with pytest.raises(ValueError, match="usable source"):
        Worker().start(simulation(water=0.1))
    run = Worker().start(simulation(steps=(3200,), repetitions=2, stations=config))
    assert join(run)["state"] == State.FAULT
    first, second = repository.trials(run.run_id)
    assert first["status"] == "completed"
    assert second["status"] == "fault"
    assert second["initial_mass_g"] > first["initial_mass_g"]
    assert second["final_mass_g"] is None
    assert "capacity" in second["error"]


def test_balance_timeout_preserves_partial_trial_and_releases_worker(monkeypatch):
    original_read = SimulatedBalance.read_stable_mass
    reads = 0

    def timeout_on_final(self, **kwargs):
        nonlocal reads
        reads += 1
        if reads == 2:
            raise TimeoutError("stable reading timed out")
        return original_read(self, **kwargs)

    monkeypatch.setattr(SimulatedBalance, "read_stable_mass", timeout_on_final)
    worker = Worker()
    request = simulation()
    run = worker.start(request)
    assert join(run)["state"] == State.FAULT
    (trial,) = repository.trials(run.run_id)
    assert trial["state"] == State.MEASURE_FINAL_MASS
    assert trial["initial_mass_g"] > 0
    assert trial["final_mass_g"] is None
    assert "timed out" in trial["exclusion_reason"]
    assert not storage.load_records(request.session.session_id)
    assert join(worker.start(simulation(repetitions=1)))["state"] == State.COMPLETED


def test_pause_waits_at_travel_height_and_stop_cancels_without_new_strokes(monkeypatch):
    motion_started, resume_motion = Event(), Event()
    observed = []
    original = SimulatedMotion.syringe

    def hold_aspiration(self, stroke, *, aspiration):
        if aspiration:
            motion_started.set()
            assert resume_motion.wait(4)
        observed.append((aspiration, self.position))
        original(self, stroke, aspiration=aspiration)

    monkeypatch.setattr(SimulatedMotion, "syringe", hold_aspiration)
    worker = Worker()
    run = worker.start(simulation())
    try:
        assert motion_started.wait(3)
        run.control("pause")
        assert run.snapshot()["state"] == State.ASPIRATE
        with pytest.raises(ValueError, match="already running"):
            worker.start(simulation())
        with pytest.raises((ConnectionError, ValueError)):
            Worker().start(simulation())
        resume_motion.set()
        deadline = monotonic() + 3
        while run.snapshot()["state"] != State.PAUSED and monotonic() < deadline:
            sleep(0.01)
        assert run.snapshot()["state"] == State.PAUSED
        assert run.snapshot()["completed"] == 1
        assert observed == [(True, FIXTURE.source.work), (False, FIXTURE.balance.work)]
    finally:
        resume_motion.set()
        run.control("stop")
        snapshot = join(run)
    assert snapshot["state"] == State.CANCELLED
    assert len(repository.trials(run.run_id)) == 1


def test_resume_continues_from_checkpoint(monkeypatch):
    preflight, proceed = Event(), Event()
    original = SimulatedMotion.verify

    def hold_at_first_verify(self, *, reference=False):
        if not preflight.is_set():
            preflight.set()
            assert proceed.wait(4)
        return original(self, reference=reference)

    monkeypatch.setattr(SimulatedMotion, "verify", hold_at_first_verify)
    run = Worker().start(simulation(repetitions=1))
    try:
        assert preflight.wait(3)
        run.control("pause")
        proceed.set()
        deadline = monotonic() + 3
        while run.snapshot()["state"] != State.PAUSED and monotonic() < deadline:
            sleep(0.01)
        assert run.snapshot()["state"] == State.PAUSED
        assert repository.trials(run.run_id) == []
    finally:
        proceed.set()
        run.control("resume")
        result = join(run)
    assert result["state"] == State.COMPLETED


def test_live_requests_are_gated_before_opening_hardware(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Hardware opened before commissioning gates passed")

    monkeypatch.setattr(automation, "_hardware", forbidden)
    worker = Worker()
    with pytest.raises(ValueError, match="validated stations"):
        worker.start(live("wet_trial", None))
    version = fixture_revision()
    with pytest.raises(ValueError, match="supervision"):
        worker.start(live("water_move", version, authorized=False))
    with pytest.raises(ValueError, match="dry syringe"):
        worker.start(live("wet_trial", version))
    altered = replace(version, stations=replace(FIXTURE, xy_speed=99))
    with pytest.raises(ValueError, match="current validated"):
        worker.start(live("water_move", altered))
    repository.save_stations(version.stations, version.connection, version.version)
    with pytest.raises(ValueError, match="current validated"):
        worker.start(live("water_move", version))
    assert not repository.runs()


def test_manual_balance_allows_dry_stroke_but_blocks_automated_weighing(monkeypatch):
    version = fixture_revision()

    @contextmanager
    def fake_hardware(request):
        assert request.kind == "dry_syringe"
        yield SimulatedMotion(request.stations, SimulatedBalance()), None

    monkeypatch.setattr(automation, "_hardware", fake_hardware)
    worker = Worker()
    with HardwareLease():
        assert (
            join(worker.start(live("dry_syringe", version)))["state"] == State.COMPLETED
        )
        with pytest.raises(ConnectionError, match="KERN balance is already in use"):
            worker.start(live("wet_trial", version))
    assert [row["kind"] for row in repository.runs()] == ["dry_syringe"]


def confirm_evidence(revision, kind):
    request = live(kind, revision)
    run_id = repository.create_run(request.session, kind, revision, {}, 3200)
    if kind in ("water_move", "balance_move"):
        repository.mark_station_reached(run_id)
    repository.finish_run(run_id, "completed")
    repository.confirm_commissioning(run_id, "Operator")


class TestBalance(SimulatedBalance):
    __test__ = False

    def read_stable_mass(self, **kwargs):
        return replace(super().read_stable_mass(**kwargs), simulated=False)


def test_collect_to_dispense_visits_saved_stations_without_a_separate_preview(
    monkeypatch,
):
    config = replace(
        FIXTURE,
        source=replace(FIXTURE.source, x=110, y=233, approach_z=335, work_z=210),
        balance=replace(FIXTURE.balance, x=310, y=233, approach_z=335, work_z=283),
        minimum=(100, 233, 200),
        maximum=(320, 233, 340),
        travel_z=335,
    )
    repository.save_stations(
        config,
        Connection("http://mock-p1:7125"),
        None,
        firmware_key="config",
        validated_by="Operator",
        loaded_syringe_validated=True,
    )
    revision = repository.current_stations()
    for kind in ("water_move", "balance_move", "dry_syringe"):
        confirm_evidence(revision, kind)
    start = config.source.approach
    status = MachineStatus(
        state="ready",
        message="",
        homed_axes="xyz",
        xyz=start,
        live_xyz=start,
        gcode_xyz=start,
        min_xyz=(0, 0, 0),
        max_xyz=(350, 350, 350),
        idle=True,
        absolute=True,
        speed_factor=1.0,
        syringe_position=0,
        syringe_enabled=True,
        syringe_home_state=(1, 1.0),
        firmware_key="config",
        process_id=1,
        eventtime=1.0,
        syringe_settings={
            "microsteps": 16,
            "rotation_distance": 1.0,
            "full_steps_per_rotation": 200,
        },
        printer_settings={"max_velocity": 100, "max_z_velocity": 10},
    )
    visits = []

    class ObservedMotion(SimulatedMotion):
        def syringe(self, stroke, *, aspiration):
            visits.append((aspiration, self.position))
            super().syringe(stroke, aspiration=aspiration)

    @contextmanager
    def fake_hardware(request):
        balance = TestBalance(seed=23)
        balance.connect()
        yield ObservedMotion(request.stations, balance), balance

    worker = Worker()
    monkeypatch.setattr(automation, "_hardware", fake_hardware)
    monkeypatch.setattr("src.automation_ui.worker", worker)
    monkeypatch.setattr("src.automation_ui._status", lambda *args: status)
    record_syringe_position(revision.connection, status, config.controller_reference)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10
    )
    app.session_state["calibration_tab"] = "Calibration"
    app.run()
    assert app.button(key="auto_start").label == "Start Calibration"
    assert app.button(key="auto_start").disabled
    app.number_input(key="auto_displacement_wet_trial").set_value(0.5)
    app.number_input(key="auto_source_wet_trial").set_value(50.0)
    app.text_input(key="auto_operator").set_value("Operator")
    app.checkbox(key="auto_checks_wet_trial").set_value(True)
    app.run()
    assert not app.exception
    app.button(key="auto_start").click().run()
    assert not app.exception
    assert worker.current is not None
    assert worker.current.request.steps == (1600,)
    assert join(worker.current)["state"] == State.COMPLETED
    assert visits == [(True, config.source.work), (False, config.balance.work)]
    assert len(repository.trials(worker.current.run_id)) == 1
    app.run()
    assert not app.exception
    assert any("Measurement saved. Dispensed" in result.value for result in app.success)


def test_repeated_wet_requires_confirmed_trial_and_leaks_block_model_approval(
    monkeypatch,
):
    revision = fixture_revision()
    for kind in ("water_move", "balance_move", "dry_syringe"):
        confirm_evidence(revision, kind)
    worker = Worker()
    with pytest.raises(ValueError, match="single wet trial"):
        worker.start(live("repeated", revision))
    confirm_evidence(revision, "wet_trial")

    @contextmanager
    def fake_hardware(request):
        balance = TestBalance(seed=23)
        balance.connect()
        yield SimulatedMotion(request.stations, balance), balance

    monkeypatch.setattr(automation, "_hardware", fake_hardware)
    request = live("repeated", revision, steps=(1600, 3200))
    assert join(worker.start(request))["state"] == State.COMPLETED
    session_id = request.session.session_id
    (provisional,) = storage.list_models(session_id)
    assert provisional["validation_status"] == "pending"
    model_id = provisional["model_id"]
    assert storage.save_model(session_id) == model_id
    with pytest.raises(ValueError, match="leakage was unresolved"):
        storage.review_model(model_id, "Reviewer", approve=True)
    with pytest.raises(ValueError, match="leakage was unresolved"):
        storage.review_model(model_id, "Reviewer")
    assert storage.approved_model() is None
    assert storage.list_models(session_id)[0]["approval_status"] == "unapproved"


def test_movement_timeout_never_retries_and_requires_operator_recovery(monkeypatch):
    revision = fixture_revision()
    for kind in ("water_move", "balance_move", "dry_syringe"):
        confirm_evidence(revision, kind)
    commands = []

    class TimeoutMotion(SimulatedMotion):
        def syringe(self, stroke, *, aspiration):
            commands.append(aspiration)
            raise UncertainMotion("Movement may have executed.")

    @contextmanager
    def fake_hardware(request):
        balance = TestBalance()
        balance.connect()
        yield TimeoutMotion(request.stations, balance), balance

    monkeypatch.setattr(automation, "_hardware", fake_hardware)
    worker = Worker()
    run = worker.start(live("wet_trial", revision))
    assert join(run)["state"] == State.FAULT
    (trial,) = repository.trials(run.run_id)
    assert trial["state"] == State.ASPIRATE
    assert trial["status"] == "fault"
    assert commands == [True]
    with pytest.raises(ValueError, match="outstanding hardware fault"):
        worker.start(live("wet_trial", revision))
    worker.recover(run.run_id, "Operator")
    assert repository.current_stations().firmware_key is None
    with pytest.raises(ValueError, match="current validated"):
        worker.start(live("wet_trial", revision))


def test_recovery_marks_abandoned_trial_interrupted():
    request = simulation()
    run_id = repository.create_run(request.session, request.kind, None, {}, 3200)
    repository.begin_trial(run_id, 1, 1, stroke_for(FIXTURE, 3200))
    repository.update_trial(run_id, 1, State.MOVE_TO_SOURCE, initial=20)
    with pytest.raises(ValueError, match="interrupted-run recovery"):
        Worker().start(simulation())
    Worker().recover(run_id, "Inspector")
    (trial,) = repository.trials(run_id)
    assert trial["status"] == "interrupted"
    assert trial["state"] == State.MOVE_TO_SOURCE
    assert trial["initial_mass_g"] == 20
    (record,) = repository.runs()
    assert record["recovered_by"] == "Inspector"
    assert record["status"] == "fault"
