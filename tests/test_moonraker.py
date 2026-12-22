import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from src import automation_storage, machine_control, storage, xyz_route
from src.automation import LiveMotion, Request, Worker, manual_syringe_stroke
from src.automation_storage import StationVersion
from src.automation_ui import _status
from src.balance import MassMeasurement
from src.calibration import create_session
from src.hardware_access import HardwareLease
from src.machine_control import HomingApproval, HomingWorker, homing_interlock
from src.moonraker import (
    STEPPER,
    SYRINGE_HOMING_MODE,
    SYRINGE_HOMING_READ_TIMEOUT_S,
    Connection,
    Moonraker,
    MoonrakerError,
    UncertainMotion,
    known_syringe_position,
    record_syringe_position,
    verify_configuration,
    verify_homing_start,
)
from src.safety import Move, plan_station
from src.stations import SIMULATION_STATIONS as FIXTURE
from src.stations import StationDraft
from src.syringe import stroke_for
from src.xyz_route import RouteWorker, outstanding_xyz_route


@pytest.fixture
def printer():
    return {
        "webhooks": {"state": "ready", "state_message": "Printer is ready"},
        "toolhead": {
            "position": [10, 10, 40, 0],
            "homed_axes": "xyz",
            "axis_minimum": [0, 0, 0, 0],
            "axis_maximum": [100, 100, 70, 0],
            "print_time": 10,
            "estimated_print_time": 11,
        },
        "gcode_move": {
            "absolute_coordinates": True,
            "gcode_position": [10, 10, 40, 0],
            "homing_origin": [0, 0, 0, 0],
            "speed_factor": 1.0,
        },
        "motion_report": {"live_position": [10, 10, 40, 0], "live_velocity": 0.0},
        "idle_timeout": {"state": "Ready"},
        "print_stats": {"state": "standby"},
        "configfile": {
            "config": {},
            "settings": {
                STEPPER: {
                    "rotation_distance": 1,
                    "microsteps": 16,
                    "full_steps_per_rotation": 200,
                },
                "printer": {"max_velocity": 100, "max_z_velocity": 10},
            },
        },
        STEPPER: {"position": 0},
        "stepper_enable": {"steppers": {STEPPER: True}},
    }


class MockPrinter:
    def __init__(self, status):
        self.status = status
        self.requests = []
        self.scripts = []
        self.info = {
            "state": "ready",
            "state_message": "Printer is ready",
            "hostname": "P1",
            "software_version": "test-version",
            "config_file": "printer.cfg",
            "process_id": 42,
        }

    def __call__(self, request):
        self.requests.append(request)
        path = request.url.path
        if path == "/server/info":
            value = {"klippy_state": "ready"}
        elif path == "/printer/info":
            value = self.info
        elif path == "/printer/objects/list":
            value = {"objects": list(self.status)}
        elif path == "/printer/objects/query":
            value = {"status": self.status, "eventtime": len(self.requests)}
        else:
            assert path == "/printer/gcode/script"
            self.scripts.append(json.loads(request.content)["script"])
            value = "ok"
        return httpx.Response(200, json={"result": value})


CONNECTION = Connection("http://mock-p1:7125")


def test_syringe_motor_configuration_is_read_only_without_homing(printer):
    printer["toolhead"]["homed_axes"] = ""
    server = MockPrinter(printer)
    with Moonraker(CONNECTION, transport=httpx.MockTransport(server)) as client:
        motor = client.syringe_motor_configuration()
    assert motor.microsteps_per_revolution == 3200
    assert motor.displacement_per_microstep == pytest.approx(0.0003125)
    assert [request.method for request in server.requests] == ["GET", "GET"]
    assert server.requests[-1].url.params["configfile"] == "settings"
    assert not server.scripts
    motor.require_session_match(create_session(name="Existing session"))
    with pytest.raises(ValueError, match="differs from this session"):
        motor.require_session_match(create_session(name="Other motor", microsteps=32))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (None, "missing"),
        ({"microsteps": 16}, "invalid"),
        (
            {
                "microsteps": 16.5,
                "rotation_distance": 1,
                "full_steps_per_rotation": 200,
            },
            "invalid",
        ),
        ({"gear_ratio": [[2, 1]]}, "gear ratio"),
    ],
)
def test_syringe_motor_configuration_rejects_bad_settings(printer, settings, message):
    sections = printer["configfile"]["settings"]
    if settings is None:
        del sections[STEPPER]
    else:
        sections[STEPPER] = settings
    with (
        Moonraker(
            CONNECTION, transport=httpx.MockTransport(MockPrinter(printer))
        ) as client,
        pytest.raises(ValueError, match=message),
    ):
        client.syringe_motor_configuration()


@pytest.mark.parametrize(
    ("failure", "message"),
    [(httpx.ConnectError, "unreachable"), (httpx.ReadTimeout, "timed out")],
)
def test_syringe_motor_configuration_helps_diagnose_connection_failure(
    failure, message
):
    def transport(request):
        raise failure("mock failure", request=request)

    with (
        Moonraker(CONNECTION, transport=httpx.MockTransport(transport)) as client,
        pytest.raises(MoonrakerError, match=message),
    ):
        client.syringe_motor_configuration()


def test_syringe_motor_configuration_requires_klipper_ready(printer):
    server = MockPrinter(printer)
    server.info["state"] = "shutdown"
    with (
        Moonraker(CONNECTION, transport=httpx.MockTransport(server)) as client,
        pytest.raises(MoonrakerError, match="Klipper is shutdown"),
    ):
        client.syringe_motor_configuration()


@pytest.mark.parametrize(
    ("timeout", "single_station"), [(False, False), (False, True), (True, False)]
)
@pytest.mark.parametrize("from_home", [False, True])
def test_xyz_route_runs_directly_from_saved_coordinates(
    printer, tmp_path, monkeypatch, timeout, single_station, from_home
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    draft = StationDraft(
        {
            "source": {"x": 10, "y": 10, "approach_z": 40, "work_z": 20},
            "balance": {"x": 50, "y": 10, "approach_z": 40, "work_z": 22},
            "minimum": [0, 10, 0],
            "maximum": [100, 10, 70],
            "travel_z": 40,
            "upward_z_sign": 1,
            "xy_speed": 10,
            "z_speed": 3,
        }
    )
    start = (10, 10, 40)
    if from_home:
        start = (2, 1, 40.001875)
        draft.data["post_homing_xyz"] = list(start)
        printer["toolhead"]["position"] = [*start, 0]
        printer["motion_report"]["live_position"] = [*start, 0]
        printer["gcode_move"]["gcode_position"] = [*start, 0]
    server = MockPrinter(printer)

    def transport(request):
        response = server(request)
        if request.url.path == "/printer/gcode/script":
            script = server.scripts[-1]
            assert script.startswith("G1 ")
            assert script.endswith("\nM400")
            assert request.extensions["timeout"]["read"] > CONNECTION.timeout_s
            if timeout:
                raise httpx.ReadTimeout("mock route timeout", request=request)
            position = list(printer["toolhead"]["position"])
            for token in script.splitlines()[0].split()[1:]:
                if token[0] in "XYZ":
                    position["XYZ".index(token[0])] = float(token[1:])
            if from_home and position[1] == 10:
                position[1] += 1e-12
            printer["toolhead"]["position"] = position
            printer["motion_report"]["live_position"] = position
            printer["gcode_move"]["gcode_position"] = position
        return response

    def mock_client(connection, api_key=""):
        return Moonraker(connection, api_key, transport=httpx.MockTransport(transport))

    monkeypatch.setattr(xyz_route, "Moonraker", mock_client)
    monkeypatch.setattr("src.machine_control_ui.Moonraker", mock_client)
    revision = automation_storage.save_stations(draft, CONNECTION, None)
    if from_home:
        with mock_client(CONNECTION, "") as client:
            firmware = client.status().firmware_key
        revision = automation_storage.save_stations(
            draft,
            CONNECTION,
            revision,
            xyz_firmware_key=firmware,
            xyz_validated_by="Operator",
        )
    saved = automation_storage.current_stations()
    assert saved.version == revision
    assert saved.firmware_key is None
    control = RouteWorker()
    if from_home:
        with pytest.raises(ValueError, match="outside the saved station envelope"):
            control.start(saved, (3, 1, start[2]), "", authorized=True)
        assert not server.scripts
    with pytest.raises(ValueError, match="Confirm clearance"):
        control.start(saved, start, "", authorized=False)
    # COM6 can remain in use during this toolhead-only test.
    with HardwareLease():
        if timeout or not single_station:
            control.start(saved, start, "", authorized=True)
        else:
            monkeypatch.setattr("src.automation_ui.route_worker", control)
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10
            )
            app.session_state["calibration_tab"] = "Manual Control"
            app.run()
            assert not app.exception
            assert not any(
                button.key in ("xyz_preview", "xyz_start") for button in app.button
            )
            assert not app.button(key="xyz_collect").disabled
            assert not app.button(key="xyz_weigh").disabled
            assert not any(
                "home start" in expander.label.lower() for expander in app.expander
            )
            assert not any(
                widget.key == "auto_transfer_steps" for widget in app.number_input
            )
            app.button(key="xyz_collect").click().run()
            assert not app.exception
            assert control.thread is not None
            control.thread.join(5)
            assert not control.active
            assert control.progress.state == "At the collection point"
            assert printer["toolhead"]["position"][:3] == pytest.approx((10, 10, 20))
            app.run()
            assert not app.button(key="xyz_weigh").disabled
            app.button(key="xyz_weigh").click().run()
            assert not app.exception
        assert control.thread is not None
        control.thread.join(5)
        assert not control.active
    if timeout:
        assert len(server.scripts) == 1
        assert outstanding_xyz_route()["status"] == "fault"
        assert (
            homing_interlock()[0]
            == "Finish or recover the XYZ route test before homing."
        )
        printer["idle_timeout"]["state"] = "Printing"
        request_count = len(server.requests)
        monkeypatch.setattr("src.automation_ui.route_worker", control)
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10
        )
        app.session_state["calibration_tab"] = "Manual Control"
        app.run()
        assert not app.exception
        app.button(key="xyz_clear_fault").click().run()
        assert not app.exception
        assert not any(
            button.key in ("xyz_preview", "xyz_start") for button in app.button
        )
        assert all(
            request.url.path == "/printer/objects/query"
            for request in server.requests[request_count:]
        )
        assert outstanding_xyz_route() is None
        assert automation_storage.current_stations().xyz_firmware_key is None
        assert not app.button(key="xyz_weigh").disabled
        app.button(key="xyz_weigh").click().run()
        assert control.thread is not None
        control.thread.join(5)
        assert "stationary toolhead" in control.progress.error
        assert len(server.scripts) == 1
    else:
        assert outstanding_xyz_route() is None
        assert automation_storage.current_stations() == saved
        entry = (
            [
                "G1 X10.000000000 Y10.000000000 F600.000000000",
                "G1 Z40.000000000 F180.000000000",
            ]
            if from_home
            else []
        )
        expected = entry + [
            "G1 Z20.000000000 F180.000000000",
            "G1 Z40.000000000 F180.000000000",
            "G1 X50.000000000 Y10.000000000 F600.000000000",
            "G1 Z22.000000000 F180.000000000",
        ]
        if single_station:
            assert control.progress.state == "At the weighing point"
            assert printer["toolhead"]["position"][:3] == pytest.approx((50, 10, 22))
        else:
            expected.append("G1 Z40.000000000 F180.000000000")
        assert [script.splitlines()[0] for script in server.scripts] == expected
    assert not storage.list_sessions()


@pytest.mark.parametrize(
    ("case", "start", "destination", "waypoints"),
    [
        (
            "parked",
            (2, 192.99999999999997, 335.01125),
            "source",
            [(110, 233, 335.01125), (110, 233, 335), (110, 233, 210)],
        ),
        (
            "jogged",
            (102, 193, 300),
            "balance",
            [(102, 193, 335), (310, 233, 335), (310, 233, 283)],
        ),
        (
            "inverted_z",
            (102, 193, 50),
            "balance",
            [(102, 193, 5), (310, 233, 5), (310, 233, 57)],
        ),
        ("outside", (356, 193, 335), "source", []),
        ("unhomed", (2, 193, 335), "source", []),
    ],
)
def test_direct_station_visit_uses_live_gantry_limits(
    printer, tmp_path, monkeypatch, case, start, destination, waypoints
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    inverse = case == "inverted_z"
    travel = 5 if inverse else 335
    draft = StationDraft(
        {
            "source": {
                "x": 110,
                "y": 233,
                "approach_z": travel,
                "work_z": 130 if inverse else 210,
            },
            "balance": {
                "x": 310,
                "y": 233,
                "approach_z": travel,
                "work_z": 57 if inverse else 283,
            },
            "minimum": [110, 233, 5 if inverse else 210],
            "maximum": [310, 233, 130 if inverse else 335],
            "travel_z": travel,
            "upward_z_sign": -1 if inverse else 1,
            "xy_speed": 30,
            "z_speed": 8,
        }
    )
    automation_storage.save_stations(draft, CONNECTION, None)
    version = automation_storage.current_stations()
    printer["toolhead"]["axis_minimum"] = [0, 0, -5, 0]
    printer["toolhead"]["axis_maximum"] = [355, 364, 340, 0]
    if case == "unhomed":
        printer["toolhead"]["homed_axes"] = "xy"

    def set_position(position):
        printer["toolhead"]["position"] = position
        printer["motion_report"]["live_position"] = position
        printer["gcode_move"]["gcode_position"] = position

    set_position([*start, 0])
    server = MockPrinter(printer)
    visited = []

    def transport(request):
        response = server(request)
        if request.url.path == "/printer/gcode/script":
            script = server.scripts[-1]
            assert script.startswith("G1 ") and script.endswith("\nM400")
            position = list(printer["toolhead"]["position"])
            for token in script.splitlines()[0].split()[1:]:
                if token[0] in "XYZ":
                    position["XYZ".index(token[0])] = float(token[1:])
            set_position(position)
            visited.append(tuple(position[:3]))
        return response

    def mock_client(connection, api_key=""):
        return Moonraker(connection, api_key, transport=httpx.MockTransport(transport))

    control = RouteWorker()
    monkeypatch.setattr(xyz_route, "Moonraker", mock_client)
    monkeypatch.setattr("src.machine_control_ui.Moonraker", mock_client)
    if case == "parked":
        monkeypatch.setattr("src.automation_ui.route_worker", control)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.session_state["calibration_tab"] = "Manual Control"
        app.run()
        app.button(key="xyz_collect").click().run()
        assert not app.exception
    else:
        control.start(version, None, "", authorized=True, destination=destination)
    assert control.thread is not None
    control.thread.join(5)
    assert not control.active
    assert visited == waypoints
    assert outstanding_xyz_route() is None
    assert automation_storage.current_stations() == version
    if case == "outside":
        assert "outside Klipper's travel limits" in control.progress.error
    elif case == "unhomed":
        assert "X, Y and Z homed" in control.progress.error
    else:
        assert control.progress.error is None


P1_OVERRIDE = """
{% set home_all = not ('X' in params or 'Y' in params or 'Z' in params) %}
G90
{% if home_all or 'Y' in params or 'Z' in params %}
G4 P2000
G28 Y
G0 Y359 F900
G4 P2000
{% endif %}
{% if home_all or 'X' in params or 'Z' in params %}
G4 P2000
G28 X
G0 X350 F900
G4 P2000
{% endif %}
{% if home_all or 'Z' in params %}
G0 X10 Y193 F900
G28 Z
G91
G0 Z-5 F300
G90
{% endif %}
"""


@pytest.fixture
def p1(printer):
    printer["toolhead"]["homed_axes"] = ""
    printer["configfile"]["config"] = {
        "homing_override": {"axes": "xyz", "gcode": P1_OVERRIDE},
        "bed_mesh": {},
    }
    for axis in "xyz":
        printer["configfile"]["settings"][f"stepper_{axis}"] = {
            "homing_positive_dir": True
        }
    printer["configfile"]["settings"]["stepper_z"]["endstop_pin"] = (
        "probe:z_virtual_endstop"
    )
    printer["bed_mesh"] = {"profile_name": "", "mesh_matrix": [[]]}
    return MockPrinter(printer)


P1_HOME_OBJECT = "gcode_macro HOME_SYRINGE"
P1_HOME_FIXTURE = replace(FIXTURE, controller_reference=1.0, syringe_minimum=-0.75)


def configure_syringe_home(printer):
    printer["configfile"]["config"][STEPPER] = {"endstop_pin": "test_pin"}
    printer["configfile"]["config"][P1_HOME_OBJECT] = {}
    printer[P1_HOME_OBJECT] = {"homed": 0, "position": -1.0}


def set_printer_xyz(printer, xyz):
    position = [*xyz, 0]
    printer["toolhead"]["position"] = position
    printer["motion_report"]["live_position"] = position
    printer["gcode_move"]["gcode_position"] = position


@pytest.fixture
def prepared_printer(printer, tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    configure_syringe_home(printer)
    printer[P1_HOME_OBJECT] = {"homed": 1, "position": 1.0}
    printer[STEPPER]["position"] = 48.0
    config = replace(
        FIXTURE,
        syringe_reference=48.0,
        controller_reference=48.0,
        syringe_minimum=44.0,
        syringe_maximum=48.0,
        aspiration_speed=1.0,
        aspiration_acceleration=1.0,
        dispensing_speed=1.5,
        dispensing_acceleration=2.0,
    )
    server = MockPrinter(printer)
    events = []
    faults = set()

    def transport(request):
        response = server(request)
        if request.url.path == "/printer/gcode/script":
            script = server.scripts[-1].splitlines()[0]
            if script.startswith("MANUAL_STEPPER"):
                target = float(script.split("MOVE=")[1].split()[0])
                events.append(
                    ("stroke", target, tuple(printer["toolhead"]["position"][:3]))
                )
                if "stroke" in faults:
                    raise httpx.ReadTimeout("uncertain stroke", request=request)
                printer[STEPPER]["position"] = target
            else:
                assert script.startswith("G1 ")
                coordinates = {part[0]: float(part[1:]) for part in script.split()[1:]}
                xyz = tuple(
                    coordinates.get(axis, current)
                    for axis, current in zip(
                        "XYZ", printer["toolhead"]["position"][:3], strict=True
                    )
                )
                set_printer_xyz(printer, xyz)
                events.append(("xyz", xyz))
        return response

    def client(connection, api_key=""):
        return Moonraker(connection, api_key, transport=httpx.MockTransport(transport))

    monkeypatch.setattr("src.automation.Moonraker", client)
    monkeypatch.setattr("src.machine_control_ui.Moonraker", client)
    with client(CONNECTION) as moonraker:
        status = moonraker.status()
        record_syringe_position(CONNECTION, status, 48.0)
    automation_storage.save_stations(
        config,
        CONNECTION,
        None,
        firmware_key=status.firmware_key,
        validated_by="Test operator",
        loaded_syringe_validated=True,
    )
    return config, automation_storage.current_stations(), server, client, events, faults


def test_manual_syringe_controls_use_tracked_station_strokes(printer, prepared_printer):
    config, version, server, _, events, _ = prepared_printer
    set_printer_xyz(printer, config.balance.work)
    with pytest.raises(MoonrakerError, match="collection point"):
        manual_syringe_stroke(version, 1, aspiration=True)
    with pytest.raises(MoonrakerError, match="verified aspiration"):
        manual_syringe_stroke(version, 1, aspiration=False)
    assert not server.scripts

    set_printer_xyz(printer, config.source.work)
    with pytest.raises(ValueError, match="exceeds validated"):
        manual_syringe_stroke(version, 5, aspiration=True)
    with HardwareLease(automation=True), pytest.raises(ConnectionError, match="in use"):
        manual_syringe_stroke(version, 1, aspiration=True)

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    app.button(key="station_check").click().run()
    assert not app.exception
    assert {metric.label: metric.value for metric in app.metric}[
        "Calculated microsteps"
    ] == "3,200"
    app.button(key="manual_aspirate").click().run()
    assert not app.exception
    assert app.button(key="manual_aspirate").disabled
    assert {metric.label: metric.value for metric in app.metric}[
        "Commanded syringe position"
    ] == "47 mm"
    with pytest.raises(MoonrakerError, match="weighing point"):
        manual_syringe_stroke(version, 1, aspiration=False)

    set_printer_xyz(printer, config.balance.work)
    app.number_input(key="manual_syringe_mm").set_value(2.0).run()
    app.button(key="manual_dispense").click().run()
    assert not app.exception
    assert app.button(key="manual_dispense").disabled
    assert events == [
        ("stroke", 47.0, config.source.work),
        ("stroke", 48.0, config.balance.work),
    ]
    assert "SPEED=1.000000000 ACCEL=1.000000000" in server.scripts[0]
    assert "SPEED=1.500000000 ACCEL=2.000000000" in server.scripts[1]


def test_uncertain_manual_stroke_requires_recovery(printer, prepared_printer):
    config, version, server, client, _, faults = prepared_printer
    set_printer_xyz(printer, config.source.work)
    faults.add("stroke")
    with pytest.raises(UncertainMotion):
        manual_syringe_stroke(version, 1, aspiration=True)
    with client(CONNECTION) as moonraker:
        assert known_syringe_position(CONNECTION, moonraker.status()) is None
    assert homing_interlock()[1]["status"] == "fault"
    with pytest.raises(ValueError, match="Recover"):
        manual_syringe_stroke(version, 1, aspiration=True)
    assert len(server.scripts) == 1


@pytest.mark.parametrize(
    "mode", ["single", "repeated", "balance_error", "motion_error"]
)
def test_live_calibration_cycle_uses_station_interlocks_and_stable_mass(
    printer, prepared_printer, monkeypatch, mode
):
    config, version, server, client, events, faults = prepared_printer
    set_printer_xyz(printer, config.balance.work)
    for kind in ("water_move", "balance_move", "dry_syringe", "wet_trial"):
        evidence = create_session(
            name=kind, operator="Test operator", leakage_validated=True
        )
        run_id = automation_storage.create_run(evidence, kind, version, {}, 6400)
        if kind in ("water_move", "balance_move"):
            automation_storage.mark_station_reached(run_id)
        automation_storage.finish_run(run_id, "completed")
        automation_storage.confirm_commissioning(run_id, "Test operator")

    class MockBalance:
        reads = 0

        def __init__(self, **options):
            pass

        def connect(self):
            pass

        def disconnect(self):
            events.append(("disconnect",))

        def read_stable_mass(self, **options):
            self.reads += 1
            events.append(("weigh", tuple(printer["toolhead"]["position"][:3])))
            if mode == "balance_error" and self.reads == 2:
                raise TimeoutError("balance did not stabilize")
            dispensed = [event for event in events if event[:2] == ("stroke", 48.0)]
            mass = 20 + len(dispensed) * 0.1
            timestamp = datetime(2026, 12, 14, tzinfo=UTC) + timedelta(
                seconds=self.reads
            )
            return MassMeasurement(mass, timestamp, True, False, (mass,) * 5)

    if mode == "motion_error":
        faults.add("stroke")
    monkeypatch.setattr("src.automation.KernBalance", MockBalance)
    repeated = mode != "single"
    session = create_session(
        name=mode,
        operator="Test operator",
        leakage_validated=True,
        repetitions_per_point=2 if repeated else 1,
    )
    request = Request(
        session,
        "repeated" if repeated else "wet_trial",
        (3200, 6400) if repeated else (3200,),
        10.0,
        version=version,
        authorized=True,
        reference_verified=True,
        fixture_verified=True,
        expected_start=config.balance.work,
    )
    run = Worker().start(request)
    run.thread.join(10)
    assert not run.thread.is_alive()
    records = storage.load_records(session.session_id)
    strokes = [event for event in events if event[0] == "stroke"]
    assert events[0] == ("weigh", config.balance.work)
    assert events[-1] == ("disconnect",)
    assert all("HOME_SYRINGE" not in script for script in server.scripts)
    if mode.endswith("error"):
        assert run.snapshot()["state"] == "FAULT"
        assert not records
        assert len(strokes) == (1 if mode == "motion_error" else 2)
        with client(CONNECTION) as moonraker:
            assert known_syringe_position(CONNECTION, moonraker.status()) is None
    else:
        assert run.snapshot()["state"] == "COMPLETED"
        points = [47.0, 47.0, 46.0, 46.0] if repeated else [47.0]
        assert strokes == [
            event
            for point in points
            for event in (
                ("stroke", point, config.source.work),
                ("stroke", 48.0, config.balance.work),
            )
        ]
        assert len(records) == len(points)
        assert all(
            record["net_water_mass_mg"] == pytest.approx(100) for record in records
        )
        assert events[-2] == ("weigh", (*config.balance.work[:2], config.travel_z))
        models = storage.list_models(session.session_id)
        assert [model["validation_status"] for model in models] == (
            ["pending"] if repeated else []
        )
        with client(CONNECTION) as moonraker:
            assert known_syringe_position(CONNECTION, moonraker.status()) == 48.0


@pytest.mark.parametrize(
    ("case", "error", "send_home"),
    [
        ("ok", None, True),
        ("legacy", "Configure the syringe limit switch", False),
        ("bad_state", "Configure the syringe limit switch", False),
        ("missing_switch", "did not report the syringe limit switch", False),
        ("triggered_at_start", "already triggered", False),
        ("triggered_at_end", "did not report open", True),
        ("missing_end_switch", "did not report open", True),
        ("not_homed", "did not confirm homed", True),
        ("wrong_macro_position", "did not confirm homed", True),
        ("wrong_stepper_position", "Reported syringe position disagrees", True),
        ("no_stepper_telemetry", None, True),
        ("restart", "restarted or reported stale state", True),
        ("timeout", "Movement may have executed", True),
    ],
)
def test_p1_syringe_homing_checks_released_switch_and_macro_state(
    printer, case, error, send_home
):
    configure_syringe_home(printer)
    if case == "legacy":
        del printer[P1_HOME_OBJECT]
    elif case == "bad_state":
        printer[P1_HOME_OBJECT]["homed"] = True
    elif case == "no_stepper_telemetry":
        del printer[STEPPER]
    server = MockPrinter(printer)

    def transport(request):
        if request.url.path == "/printer/query_endstops/status":
            switch = (
                ("TRIGGERED" if case == "triggered_at_end" else "OPEN")
                if server.scripts
                else ("TRIGGERED" if case == "triggered_at_start" else "open")
            )
            missing = (
                case == "missing_end_switch"
                if server.scripts
                else case == "missing_switch"
            )
            return httpx.Response(
                200, json={"result": {} if missing else {STEPPER: switch}}
            )
        response = server(request)
        if request.url.path == "/printer/gcode/script":
            assert (
                request.extensions["timeout"]["read"] == SYRINGE_HOMING_READ_TIMEOUT_S
            )
            assert SYRINGE_HOMING_READ_TIMEOUT_S > 47 / 0.5
            if case == "timeout":
                raise httpx.ReadTimeout("Mocked interruption", request=request)
            printer[P1_HOME_OBJECT] = {
                "homed": 0 if case == "not_homed" else 1,
                "position": 0.0 if case == "wrong_macro_position" else 1.0,
            }
            if STEPPER in printer:
                printer[STEPPER]["position"] = (
                    0.0 if case == "wrong_stepper_position" else 1.0
                )
            if case == "restart":
                server.info["process_id"] += 1
        return response

    with Moonraker(CONNECTION, transport=httpx.MockTransport(transport)) as client:
        before = client.machine_status()
        if error is None:
            after = client.home_syringe(before)
            assert after.syringe_home_state == (1, 1.0)
        else:
            with pytest.raises(
                UncertainMotion if send_home else MoonrakerError, match=error
            ):
                client.home_syringe(before)
    assert server.scripts == (["HOME_SYRINGE\nM400"] if send_home else [])
    if case != "legacy":
        queries = [
            json.loads(request.content)["objects"]
            for request in server.requests
            if request.url.path == "/printer/objects/query"
        ]
        assert queries and all(P1_HOME_OBJECT in query for query in queries)


@pytest.mark.parametrize(
    ("case", "expected_scripts"),
    [
        ("ok", 2),
        ("unprepared", 0),
        ("oversize_stroke", 0),
        ("legacy_revision", 0),
        ("reference_unverified", 0),
        ("independent_reference", 0),
    ],
)
def test_dry_syringe_run_never_homes_during_calibration(
    printer, tmp_path, monkeypatch, case, expected_scripts
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    configure_syringe_home(printer)
    config = replace(
        FIXTURE,
        controller_reference=2.0,
        syringe_reference=2.0,
        syringe_minimum=1.0,
        syringe_maximum=2.0,
    )
    printer[STEPPER]["position"] = 2.0
    server = MockPrinter(printer)

    def transport(request):
        if request.url.path == "/printer/query_endstops/status":
            return httpx.Response(200, json={"result": {STEPPER: "open"}})
        response = server(request)
        if request.url.path == "/printer/gcode/script":
            script = server.scripts[-1]
            if script.startswith("HOME_SYRINGE"):
                printer[P1_HOME_OBJECT] = {"homed": 1, "position": 1.0}
                printer[STEPPER]["position"] = 1.0
            else:
                printer[STEPPER]["position"] = float(
                    script.split("MOVE=")[1].split()[0]
                )
        return response

    def mock_client(connection, api_key=""):
        return Moonraker(connection, api_key, transport=httpx.MockTransport(transport))

    monkeypatch.setattr("src.automation.Moonraker", mock_client)
    with mock_client(CONNECTION) as client:
        status = client.machine_status()
        firmware = status.firmware_key
        if case in ("ok", "unprepared"):
            homed = client.home_syringe(status)
            if case == "ok":
                client.prepare_syringe(homed, config)
            server.scripts.clear()
    automation_storage.save_stations(
        config,
        CONNECTION,
        None,
        firmware_key=firmware,
        validated_by="Operator",
        loaded_syringe_validated=case != "legacy_revision",
        syringe_preparation_validated=case in ("ok", "unprepared"),
    )
    request = Request(
        create_session(
            name="Dry homing",
            mode="real",
            operator="Operator",
            leakage_validated=False,
            repetitions_per_point=1,
        ),
        "dry_syringe",
        (6400 if case == "oversize_stroke" else 1600,),
        0,
        version=automation_storage.current_stations(),
        authorized=True,
        reference_verified=case != "reference_unverified",
        fixture_verified=True,
        expected_start=(10, 10, 40),
    )
    blocked = {
        "oversize_stroke": (ValueError, "exceeds validated syringe travel"),
        "legacy_revision": (ValueError, "Validate the loaded syringe stroke"),
        "reference_unverified": (ValueError, "verified reference"),
    }
    if case in blocked:
        exception, match = blocked[case]
        with pytest.raises(exception, match=match):
            Worker().start(request)
    else:
        run = Worker().start(request)
        run.thread.join(5)
        assert not run.thread.is_alive()
        assert run.snapshot()["state"] == (
            "FAULT" if case in ("unprepared", "independent_reference") else "COMPLETED"
        )
    assert len(server.scripts) == expected_scripts
    assert all("HOME_SYRINGE" not in script for script in server.scripts)
    if expected_scripts:
        assert "MOVE=1.500000000" in server.scripts[0]
        assert "MOVE=2.000000000" in server.scripts[1]


@pytest.mark.parametrize("release_switch", [True, False])
def test_station_syringe_homing_shows_result_and_shares_motion_lease(
    printer, tmp_path, monkeypatch, release_switch
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    automation_storage.save_stations(StationDraft({}), CONNECTION, None)
    printer["toolhead"]["homed_axes"] = ""
    configure_syringe_home(printer)
    server = MockPrinter(printer)
    started, finish = Event(), Event()

    def transport(request):
        if request.url.path == "/printer/query_endstops/status":
            switch = "TRIGGERED" if server.scripts and not release_switch else "OPEN"
            return httpx.Response(200, json={"result": {STEPPER: switch}})
        response = server(request)
        if request.url.path == "/printer/gcode/script":
            started.set()
            assert finish.wait(10)
            printer[P1_HOME_OBJECT] = {"homed": 1, "position": 1.0}
            printer[STEPPER]["position"] = 1.0
        return response

    def mock_client(connection, api_key=""):
        return Moonraker(connection, api_key, transport=httpx.MockTransport(transport))

    worker = HomingWorker()
    monkeypatch.setattr(machine_control, "Moonraker", mock_client)
    monkeypatch.setattr("src.machine_control_ui.Moonraker", mock_client)
    monkeypatch.setattr("src.machine_control_ui.homing_worker", worker)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    button = "machine_home_syringe"
    assert not app.button(key=button).disabled
    app.button(key=button).click().run()
    assert not server.scripts
    app.button(key="machine_cancel_home").click().run()
    assert not server.scripts
    app.button(key=button).click().run()
    assert not app.button(key="machine_confirm_home").disabled
    assert app.button(key="machine_confirm_home").label == "Start syringe homing"
    assert not any(
        item.value == "**Home Syringe**"
        or "Disconnect the syringe plunger" in item.value
        for item in app.markdown
    )
    try:
        app.button(key="machine_confirm_home").click().run()
        assert started.wait(5)
        assert not app.exception
        assert app.button(key="machine_home_xyz").disabled
        assert any("Syringe homing" in alert.value for alert in app.info)
        with pytest.raises(ConnectionError, match="in use"):
            HardwareLease(automation=True)
        assert homing_interlock()[1]["axes"] == SYRINGE_HOMING_MODE
    finally:
        finish.set()
        assert worker.thread is not None
        worker.thread.join(5)
    app.run()
    assert not app.exception
    assert server.scripts == ["HOME_SYRINGE\nM400"]
    if release_switch:
        assert any("position 1.0 mm" in alert.value for alert in app.success)
        assert homing_interlock()[1] is None
    else:
        assert any("did not report open" in alert.value for alert in app.error)
        assert homing_interlock()[1]["status"] == "fault"
        assert app.button(key=button).disabled


@pytest.mark.parametrize(
    "case",
    [
        "reported",
        "commanded",
        "disabled",
        "restart",
        "timeout",
        "wrong_position",
        "unvalidated",
        "unsafe_limits",
    ],
)
def test_syringe_preparation_uses_absolute_reference_and_verified_tracking(
    printer, tmp_path, monkeypatch, case
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    configure_syringe_home(printer)
    if case == "commanded":
        del printer[STEPPER]
    server = MockPrinter(printer)
    fixture = replace(
        FIXTURE,
        syringe_reference=48.0,
        controller_reference=48.0,
        syringe_minimum=2.0 if case == "unsafe_limits" else 1.0,
        syringe_maximum=48.0,
        preparation_speed=2.5 if case == "commanded" else 4.0,
        preparation_acceleration=3.0 if case == "commanded" else 4.0,
    )

    def transport(request):
        if request.url.path == "/printer/query_endstops/status":
            return httpx.Response(200, json={"result": {STEPPER: "open"}})
        response = server(request)
        if request.url.path == "/printer/gcode/script":
            script = server.scripts[-1]
            if script.startswith("HOME_SYRINGE"):
                printer[P1_HOME_OBJECT] = {"homed": 1, "position": 1.0}
                if STEPPER in printer:
                    printer[STEPPER]["position"] = 1.0
            else:
                target = float(script.split("MOVE=")[1].split()[0])
                if case == "timeout":
                    raise httpx.ReadTimeout("mock preparation timeout", request=request)
                if STEPPER in printer:
                    printer[STEPPER]["position"] = target + (
                        1.0 if case == "wrong_position" else 0
                    )
        return response

    def mock_client(connection, api_key=""):
        return Moonraker(connection, api_key, transport=httpx.MockTransport(transport))

    monkeypatch.setattr(machine_control, "Moonraker", mock_client)
    monkeypatch.setattr("src.automation.Moonraker", mock_client)
    monkeypatch.setattr("src.machine_control_ui.Moonraker", mock_client)
    worker = HomingWorker()
    monkeypatch.setattr("src.machine_control_ui.homing_worker", worker)
    with mock_client(CONNECTION) as client:
        before = client.machine_status()
        automation_storage.save_stations(
            fixture,
            CONNECTION,
            None,
            firmware_key=before.firmware_key,
            validated_by="Operator",
            loaded_syringe_validated=True,
            syringe_preparation_validated=case != "unvalidated",
        )
        version = automation_storage.current_stations()
        with pytest.raises(MoonrakerError, match="uncertain"):
            client.prepare_syringe(before, replace(fixture, syringe_minimum=1.0))
        after = client.home_syringe(before)
        assert known_syringe_position(CONNECTION, after) == 1.0
        request_count = len(server.requests)
        readout = client.live_readout(observe_syringe=True)
        assert readout is not None and readout.syringe_position == 1.0
        (poll,) = server.requests[request_count:]
        assert poll.url.path == "/printer/objects/query"
        objects = json.loads(poll.content)["objects"]
        assert objects[P1_HOME_OBJECT] == ["homed", "position"]
        assert objects["stepper_enable"] == ["steppers"]
        assert "configfile" not in objects
        if case in ("reported", "commanded"):
            with pytest.raises(MoonrakerError, match="before starting calibration"):
                LiveMotion(client, version, require_prepared=True).verify(
                    reference=True
                )

        if case in ("disabled", "restart"):
            if case == "disabled":
                printer["stepper_enable"]["steppers"][STEPPER] = False
                readout = client.live_readout(observe_syringe=True)
                assert readout is not None and readout.syringe_position is None
            else:
                server.info["process_id"] += 1
            assert known_syringe_position(CONNECTION, client.machine_status()) is None
            printer["stepper_enable"]["steppers"][STEPPER] = True
            with pytest.raises(MoonrakerError, match="uncertain"):
                worker.prepare(version, client.machine_status())
        elif case in ("unvalidated", "unsafe_limits"):
            with pytest.raises(ValueError, match="Validate the loaded|must include"):
                worker.prepare(version, client.machine_status())
        else:
            with (
                HardwareLease(automation=True),
                pytest.raises(ConnectionError, match="in use"),
            ):
                worker.prepare(version, client.machine_status())
            if case == "reported":
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py")
                )
                app.session_state["calibration_tab"] = "Manual Control"
                app.run()
                app.button(key="station_check").click().run()
                assert not app.button(key="machine_prepare_syringe").disabled
                assert any(
                    "Commanded position 1.000 mm" in caption.value
                    for caption in app.caption
                )
                request_count = len(server.requests)
                app.run()
                assert [
                    request.url.path for request in server.requests[request_count:]
                ] == ["/printer/objects/query"]
                printer["motion_report"]["live_velocity"] = 2.0
                app.run()
                assert app.button(key="machine_prepare_syringe").disabled
                assert server.scripts == ["HOME_SYRINGE\nM400"]
                printer["motion_report"]["live_velocity"] = 0.0
                app.run()
                assert not app.button(key="machine_prepare_syringe").disabled
                app.button(key="machine_prepare_syringe").click().run()
                assert not app.exception
            else:
                worker.prepare(version, client.machine_status())
            assert worker.thread is not None
            worker.thread.join(5)
            assert not worker.active
            assert server.scripts[1] == (
                "MANUAL_STEPPER STEPPER=syringe MOVE=48.000000000 "
                f"SPEED={fixture.preparation_speed:.9f} "
                f"ACCEL={fixture.preparation_acceleration:.9f} SYNC=1\nM400"
            )
            assert printer[P1_HOME_OBJECT] == {"homed": 1, "position": 1.0}
            tracked = known_syringe_position(CONNECTION, client.machine_status())
            if case in ("timeout", "wrong_position"):
                assert tracked is None
                assert homing_interlock()[1]["status"] == "fault"
                with pytest.raises((ValueError, MoonrakerError)):
                    worker.prepare(version, client.machine_status())
            else:
                assert tracked == 48.0
                assert homing_interlock()[1] is None
                motion = LiveMotion(
                    client, version, require_prepared=True, dry_syringe=True
                )
                motion.verify(reference=True)
                stroke = stroke_for(fixture, 1600)
                motion.syringe(stroke, aspiration=True)
                assert "MOVE=47.500000000" in server.scripts[-1]
                motion.syringe(stroke, aspiration=False)
                assert "MOVE=48.000000000" in server.scripts[-1]
                assert (
                    known_syringe_position(CONNECTION, client.machine_status()) == 48.0
                )
                if case == "reported":
                    app.run()
                    assert any(
                        "Commanded position 48.000 mm" in caption.value
                        for caption in app.caption
                    )

    if case in ("unvalidated", "unsafe_limits", "disabled", "restart"):
        assert server.scripts == ["HOME_SYRINGE\nM400"]


def test_validate_syringe_preparation_while_parked_without_full_calibration(
    printer, tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    geometry = {
        "minimum": [110, 233, 210],
        "maximum": [310, 233, 335],
        "travel_z": 335,
    }
    automation_storage.save_stations(StationDraft(geometry), CONNECTION, None)
    configure_syringe_home(printer)
    parked = [2, 193, 335.01125, 0]
    printer["toolhead"].update(position=parked, axis_maximum=[355, 364, 340, 0])
    printer["gcode_move"]["gcode_position"] = parked
    printer["motion_report"]["live_position"] = parked
    server = MockPrinter(printer)

    def transport(request):
        if request.url.path == "/printer/query_endstops/status":
            return httpx.Response(200, json={"result": {STEPPER: "open"}})
        response = server(request)
        if request.url.path == "/printer/gcode/script":
            script = server.scripts[-1]
            if script.startswith("HOME_SYRINGE"):
                printer[P1_HOME_OBJECT] = {"homed": 1, "position": 1.0}
                printer[STEPPER]["position"] = 1.0
            else:
                printer[STEPPER]["position"] = float(
                    script.split("MOVE=")[1].split()[0]
                )
        return response

    def mock_client(connection, api_key=""):
        return Moonraker(connection, api_key, transport=httpx.MockTransport(transport))

    worker = HomingWorker()
    monkeypatch.setattr(machine_control, "Moonraker", mock_client)
    monkeypatch.setattr("src.machine_control_ui.Moonraker", mock_client)
    monkeypatch.setattr("src.machine_control_ui.homing_worker", worker)
    monkeypatch.setattr("src.automation_ui.Moonraker", mock_client)
    with mock_client(CONNECTION) as client:
        client.home_syringe(client.machine_status())

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["calibration_tab"] = "Settings"
    app.run()
    validate = "stations_validate_preparation"
    app.button(key=validate).click().run()
    assert any(
        "Confirm the loaded preparation path" in item.value for item in app.error
    )
    app.checkbox(key="station_1_syringe_preparation_checked").set_value(True).run()
    app.button(key=validate).click().run()
    assert any("Physical dispensing reference" in item.value for item in app.error)
    assert automation_storage.current_stations().version == 1

    for field, value in (
        ("syringe_reference", 48.0),
        ("syringe_minimum", 1.0),
        ("syringe_maximum", 48.0),
    ):
        app.number_input(key=f"station_1_{field}").set_value(value)
    app.button(key=validate).click().run()
    assert not app.exception
    saved = automation_storage.current_stations()
    assert saved.version == 2 and saved.syringe_preparation_firmware_key
    assert not saved.firmware_key and not saved.loaded_syringe_validated
    assert all(saved.draft.data[key] == value for key, value in geometry.items())
    with pytest.raises(ValueError, match="validated station revision"):
        saved.validated_stations()
    assert server.scripts == ["HOME_SYRINGE\nM400"]
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    assert not app.button(key="machine_prepare_syringe").disabled

    app.button(key="machine_prepare_syringe").click().run()
    assert worker.thread is not None
    worker.thread.join(5)
    assert not worker.active
    assert len(server.scripts) == 2
    assert "MOVE=48.000000000" in server.scripts[-1]


def test_home_all_reports_live_coordinate_and_speed_blockers(p1):
    p1.status["gcode_move"].update(
        absolute_coordinates=False,
        homing_origin=[0, 0, 0.125, 0],
        gcode_position=[10, 10, 39.875, 0],
        speed_factor=0.8,
    )
    with Moonraker(CONNECTION, transport=httpx.MockTransport(p1)) as client:
        status = client.machine_status()
    with pytest.raises(MoonrakerError) as blocked:
        verify_homing_start(status, "XYZ")
    message = str(blocked.value)
    assert "relative XYZ mode" not in message
    assert "homing origin of (0.0, 0.0, 0.125) mm" in message
    assert "G-code XYZ (10.0, 10.0, 39.875) mm" in message
    assert "speed override of 80.0%" in message
    assert not p1.scripts


def test_home_all_does_not_run_an_overridden_g90_to_exit_relative_mode(p1):
    p1.status["gcode_move"]["absolute_coordinates"] = False
    p1.status["configfile"]["config"]["gcode_macro G90"] = {"gcode": "G4 P1"}
    with Moonraker(CONNECTION, transport=httpx.MockTransport(p1)) as client:
        before = client.machine_status()
        with pytest.raises(MoonrakerError, match="G90 is overridden"):
            client.home_axes("XYZ", before)
    assert not p1.scripts


def test_unhomed_status_interprets_cleared_mesh_and_inspects_real_override(p1):
    with Moonraker(CONNECTION, transport=httpx.MockTransport(p1)) as client:
        status = client.status()
        assert status.homed_axes == ""
        assert status.homing_profile == "P1 top homing"
        assert status.capture_blockers == ()
        verify_homing_start(status, "XYZ")
        for axes in ("X", "Y"):
            with pytest.raises(MoonrakerError, match="other axes homed"):
                verify_homing_start(status, axes, 40)
        with pytest.raises(MoonrakerError, match="no reviewed"):
            verify_homing_start(status, "Z")
        p1.status["configfile"]["config"]["homing_override"]["gcode"] += "\nG4 P1000"
        assert client.machine_status().homing_profile is None
    assert not p1.scripts


@pytest.mark.parametrize(
    ("velocity", "idle"), [(-1.1102230246251565e-16, True), (0.001, False)]
)
def test_homing_distinguishes_velocity_rounding_from_motion(p1, velocity, idle):
    p1.status["motion_report"]["live_velocity"] = velocity
    with Moonraker(CONNECTION, transport=httpx.MockTransport(p1)) as client:
        status = client.machine_status()
    assert status.idle is idle
    if idle:
        verify_homing_start(status, "XYZ")
    else:
        with pytest.raises(MoonrakerError, match="must be idle"):
            verify_homing_start(status, "XYZ")
    assert not p1.scripts


def test_reports_exact_mesh_and_override_blockers(p1):
    p1.status["bed_mesh"] = {"profile_name": "", "mesh_matrix": [[0.0, 0.0]]}
    p1.status["configfile"]["config"]["gcode_macro M400"] = {}
    with Moonraker(CONNECTION, transport=httpx.MockTransport(p1)) as client:
        status = client.machine_status()
        assert status.capture_blockers == (
            "[gcode_macro m400] overrides M400",
            "[bed_mesh] reports an active unnamed mesh",
        )
        with pytest.raises(MoonrakerError, match="active unnamed mesh"):
            client.status()
        with pytest.raises(MoonrakerError, match="overrides M400"):
            client.home_axes("XYZ", status)
    assert not p1.scripts


@pytest.mark.parametrize("already_homed", [False, True])
def test_home_xyz_waits_for_m400_idle_and_verified_homed_axes(p1, already_homed):
    if already_homed:
        p1.status["toolhead"]["homed_axes"] = "xyz"
        p1.status["configfile"]["config"]["homing_override"]["gcode"] += "\nG4 P1000"
    post_move_queries = 0

    def transport(request):
        nonlocal post_move_queries
        if p1.scripts and request.url.path == "/printer/objects/query":
            post_move_queries += 1
            p1.status["idle_timeout"]["state"] = (
                "Printing" if post_move_queries == 1 else "Ready"
            )
            if post_move_queries == 2:
                p1.status["toolhead"]["homed_axes"] = "xyz"
        return p1(request)

    with Moonraker(CONNECTION, transport=httpx.MockTransport(transport)) as client:
        before = client.machine_status()
        if already_homed:
            assert before.homed_axes == "xyz"
            assert before.homing_profile is None
            with pytest.raises(MoonrakerError, match="no reviewed"):
                client.home_axes("X", before, partial_clearance_z=40)
        after = client.home_axes("XYZ", before)
    assert after.homed_axes == "xyz"
    assert post_move_queries == 2
    assert p1.scripts == ["G28\nM400"]


def test_gcode_success_cannot_substitute_for_homed_axes(p1):
    with (
        Moonraker(CONNECTION, transport=httpx.MockTransport(p1)) as client,
        pytest.raises(UncertainMotion, match="did not report all expected axes"),
    ):
        client.home_axes("XYZ", client.machine_status())
    assert p1.scripts == ["G28\nM400"]


def test_single_axis_requires_ready_idle_safe_z_and_homed_prerequisites(p1):
    p1.status["toolhead"]["homed_axes"] = "yz"

    def transport(request):
        response = p1(request)
        if request.url.path == "/printer/gcode/script":
            p1.status["toolhead"]["homed_axes"] = "xyz"
        return response

    with Moonraker(CONNECTION, transport=httpx.MockTransport(transport)) as client:
        before = client.machine_status()
        with pytest.raises(MoonrakerError, match="idle"):
            client.home_axes("X", replace(before, idle=False), partial_clearance_z=40)
        with pytest.raises(MoonrakerError, match="clearance height"):
            client.home_axes("X", before, partial_clearance_z=41)
        assert client.home_axes("X", before, partial_clearance_z=40).homed_axes == "xyz"
    assert p1.scripts == ["G28 X\nM400"]


def test_homing_worker_lock_timeout_and_explicit_recovery(p1, tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    sent, release = Event(), Event()
    commands = []

    def transport(request):
        if request.url.path == "/printer/gcode/script":
            commands.append(json.loads(request.content)["script"])
            sent.set()
            assert release.wait(5)
            raise httpx.ReadTimeout("mock timeout after dispatch", request=request)
        return p1(request)

    def mock_client(connection, api_key):
        return Moonraker(connection, api_key, transport=httpx.MockTransport(transport))

    monkeypatch.setattr(machine_control, "Moonraker", mock_client)
    with mock_client(CONNECTION, "") as client:
        status = client.machine_status()
    approval = HomingApproval.validate_route(
        CONNECTION, None, status, "Operator", ("XYZ",), None, inspected=True
    )
    control = HomingWorker()
    with pytest.raises(ValueError, match="path is clear"):
        control.start("XYZ", approval, status, "", path_clear=False)
    with HardwareLease(automation=True), pytest.raises(ConnectionError, match="in use"):
        control.start("XYZ", approval, status, "", path_clear=True)
    run_id = automation_storage.create_run(
        create_session(name="Simulated calibration", mode="simulation"),
        "simulation",
        None,
        {},
        0,
    )
    with pytest.raises(ValueError, match="calibration run"):
        control.start("XYZ", approval, status, "", path_clear=True)
    automation_storage.finish_run(run_id, "completed")
    control.start("XYZ", approval, status, "", path_clear=True)
    try:
        assert sent.wait(5)
        with pytest.raises(ValueError, match="already in progress"):
            control.start("XYZ", approval, status, "", path_clear=True)
        with pytest.raises(ConnectionError, match="in use"):
            HardwareLease(automation=True)
    finally:
        release.set()
        control.thread.join(5)
    assert commands == ["G28\nM400"]
    assert homing_interlock()[1]["status"] == "fault"
    with pytest.raises(ValueError, match="recover"):
        HomingWorker().start("XYZ", approval, status, "", path_clear=True)
    with pytest.raises(ValueError, match="outstanding homing attempt"):
        automation_storage.create_run(
            create_session(
                name="Live calibration", mode="real", leakage_validated=False
            ),
            "water_move",
            None,
            {},
            0,
        )
    control.recover(CONNECTION, "", "Operator", inspected=True)
    assert homing_interlock()[1] is None


@pytest.mark.parametrize("first_status", [None, "ready", "busy", "relative"])
def test_home_all_sends_one_g28_after_clear_path_confirmation(
    p1, tmp_path, monkeypatch, first_status
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    automation_storage.save_stations(StationDraft({"travel_z": 40.0}), CONNECTION, None)
    p1.status["gcode_move"]["absolute_coordinates"] = first_status != "relative"
    with Moonraker(CONNECTION, transport=httpx.MockTransport(p1)) as client:
        status = client.machine_status()
    initial_status = replace(status, idle=first_status != "busy")
    refresh = Mock(return_value=(True, "ready", initial_status, None))
    monkeypatch.setattr("src.machine_control_ui._refresh", refresh)
    worker = HomingWorker()
    monkeypatch.setattr("src.machine_control_ui.homing_worker", worker)

    def transport(request):
        response = p1(request)
        if request.url.path == "/printer/gcode/script":
            if p1.scripts[-1].startswith("G90\n"):
                p1.status["gcode_move"]["absolute_coordinates"] = True
            p1.status["toolhead"]["homed_axes"] = "xyz"
        return response

    def mock_client(connection, api_key=""):
        return Moonraker(connection, api_key, transport=httpx.MockTransport(transport))

    monkeypatch.setattr(
        machine_control,
        "Moonraker",
        mock_client,
    )
    monkeypatch.setattr("src.machine_control_ui.Moonraker", mock_client)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10
    )
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    if first_status is not None:
        app.button(key="station_check").click().run()
        assert any("Klipper ready" in caption.value for caption in app.caption)
    assert not app.exception
    assert any(caption.value == "X — · Y — · Z —" for caption in app.caption)
    if first_status == "busy":
        app.button(key="machine_home_xyz").click().run()
        assert app.button(key="machine_confirm_home").disabled
        assert any("Klipper must be idle" in alert.value for alert in app.error)
        assert not p1.scripts
        app.button(key="machine_cancel_home").click().run()
    refresh.return_value = (True, "ready", status, None)
    app.button(key="machine_home_xyz").click().run()
    assert not app.exception
    assert not any(
        item.value == "**Home all**"
        or "Check that the toolhead homing path" in item.value
        for item in app.markdown
    )
    assert not app.button(key="machine_home_xyz").disabled
    assert [
        button.label
        for button in app.button
        if (button.key or "").startswith("machine_home_")
    ] == [
        "Home all",
        "Home X",
        "Home Y",
        "Home Z",
        "Home Syringe",
    ]
    assert all(
        app.button(key=f"machine_home_{axis}").disabled for axis in ("x", "y", "z")
    )
    assert not p1.scripts
    with HardwareLease():
        app.button(key="machine_confirm_home").click().run()
        assert not app.exception
        assert worker.thread is not None
        worker.thread.join(5)
        assert not worker.active
    expected_script = "G90\nG28\nM400" if first_status == "relative" else "G28\nM400"
    assert p1.scripts == [expected_script]
    assert p1.status["gcode_move"]["absolute_coordinates"] is True
    app.run()
    assert not any(button.key == "machine_confirm_home" for button in app.button)
    assert any(
        caption.value == "X 10.00 mm · Y 10.00 mm · Z 40.00 mm"
        for caption in app.caption
    )
    p1.status["motion_report"].update(live_position=[12.5, 14, 39, 0], live_velocity=2)
    request_count = len(p1.requests)
    app.run()
    assert any(
        caption.value == "X 12.50 mm · Y 14.00 mm · Z 39.00 mm"
        for caption in app.caption
    )
    assert [request.url.path for request in p1.requests[request_count:]] == [
        "/printer/objects/query"
    ]
    assert p1.scripts == [expected_script]


def test_station_status_can_read_p1_while_manual_balance_owns_com6(
    printer, tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    server = MockPrinter(printer)
    monkeypatch.setattr(
        "src.automation_ui.Moonraker",
        lambda connection: Moonraker(connection, transport=httpx.MockTransport(server)),
    )
    with HardwareLease():
        status = _status(CONNECTION)
        status.verify_stationary()
        assert status.homed_axes == "xyz"
    assert all("X-Api-Key" not in request.headers for request in server.requests)
    assert not server.scripts


def test_read_only_status_and_optional_syringe_telemetry(printer):
    server = MockPrinter(printer)
    with Moonraker(
        CONNECTION, "mock-key", transport=httpx.MockTransport(server)
    ) as client:
        assert client.connectivity()["klippy_state"] == "ready"
        status = client.status()
        assert status.xyz == (10, 10, 40)
        assert status.homed_axes == "xyz"
        assert status.syringe_position == 0
        verify_configuration(FIXTURE, status)
        del printer[STEPPER]
        assert client.status().syringe_position is None
    assert {request.headers["X-Api-Key"] for request in server.requests} == {"mock-key"}
    assert not server.scripts


def test_generated_scripts_use_only_one_movement_plane_and_wait(printer):
    server = MockPrinter(printer)
    with Moonraker(CONNECTION, transport=httpx.MockTransport(server)) as client:
        client.move_xyz(FIXTURE, Move((10, 10, 40), (50, 25, 40), 30))
        client.move_xyz(FIXTURE, Move((50, 25, 40), (50, 25, 30), 8))
        stroke = stroke_for(FIXTURE, 3200)
        client.move_syringe(FIXTURE, stroke.aspiration_target, aspiration=True)
        client.move_syringe(FIXTURE, stroke.dispense_target, aspiration=False)
        with pytest.raises(ValueError):
            client.move_xyz(FIXTURE, Move((10, 10, 40), (50, 25, 30), 30))
    assert server.scripts[0] == "G1 X50.000000000 Y25.000000000 F1800.000000000\nM400"
    assert server.scripts[1] == "G1 Z30.000000000 F480.000000000\nM400"
    assert server.scripts[2].startswith(
        "MANUAL_STEPPER STEPPER=syringe MOVE=-1.000000000 "
    )
    assert server.scripts[3].startswith(
        "MANUAL_STEPPER STEPPER=syringe MOVE=0.000000000 "
    )
    assert all(
        script.endswith("\nM400") and "SET_POSITION" not in script
        for script in server.scripts
    )


def test_timed_out_script_is_sent_once():
    requests = []

    def fail(request):
        requests.append(request)
        raise httpx.ReadTimeout("simulated network timeout", request=request)

    with (
        Moonraker(CONNECTION, transport=httpx.MockTransport(fail)) as client,
        pytest.raises(UncertainMotion, match="may have executed"),
    ):
        client.move_xyz(FIXTURE, Move((10, 10, 40), (50, 25, 40), 30))
    assert len(requests) == 1
    assert requests[0].url.path == "/printer/gcode/script"


def test_rejects_stale_coordinates_config_and_shutdown(printer):
    server = MockPrinter(printer)
    with Moonraker(CONNECTION, transport=httpx.MockTransport(server)) as client:
        status = client.status()
        for changed in (
            replace(status, homed_axes="xy"),
            replace(status, gcode_xyz=(10, 10, 30)),
            replace(status, max_xyz=(80, 80, 60)),
            replace(
                status, syringe_settings={"rotation_distance": 2, "microsteps": 16}
            ),
        ):
            with pytest.raises(MoonrakerError):
                verify_configuration(FIXTURE, changed)
        server.info["state"] = "shutdown"
        with pytest.raises(MoonrakerError, match="shutdown"):
            client.status()
    assert not server.scripts


def test_active_bed_mesh_rejected_before_capture(printer):
    printer["bed_mesh"] = {"mesh_matrix": [[0.0, 0.1], [0.2, 0.3]]}
    server = MockPrinter(printer)
    with (
        Moonraker(CONNECTION, transport=httpx.MockTransport(server)) as client,
        pytest.raises(MoonrakerError, match="coordinate transform"),
    ):
        client.status()
    assert not server.scripts


def test_fixed_y_envelope_checks_klipper_limits_and_rejects_leaving_lane(printer):
    config = replace(
        FIXTURE,
        source=replace(FIXTURE.source, x=110, y=233, approach_z=335, work_z=210),
        balance=replace(FIXTURE.balance, x=310, y=233, approach_z=335, work_z=283),
        minimum=(100, 233, 200),
        maximum=(320, 233, 340),
        travel_z=335,
        xy_speed=10,
        z_speed=3,
    )
    start = (110, 233, 335)
    printer["toolhead"].update(position=[*start, 0], axis_maximum=[350, 350, 350, 0])
    printer["motion_report"]["live_position"] = [*start, 0]
    printer["gcode_move"]["gcode_position"] = [*start, 0]
    server = MockPrinter(printer)
    with Moonraker(CONNECTION, transport=httpx.MockTransport(server)) as client:
        status = client.status()
        verify_configuration(config, status)
        plan = plan_station(config, start, config.balance)
        assert [move.target for move in plan] == [(310, 233, 335), (310, 233, 283)]
        with pytest.raises(ValueError, match="outside the validated envelope"):
            client.move_xyz(config, Move(start, (310, 233.001, 335), 10))
        with pytest.raises(MoonrakerError, match="exceeds current Klipper limits"):
            verify_configuration(config, replace(status, max_xyz=(350, 232.9, 350)))
    assert not server.scripts


def test_post_motion_polls_stationarity_and_checks_position(printer, monkeypatch):
    server = MockPrinter(printer)
    with Moonraker(CONNECTION, transport=httpx.MockTransport(server)) as moonraker:
        start = moonraker.status()
    final = replace(
        start, xyz=(50, 25, 40), live_xyz=(50, 25, 40), gcode_xyz=(50, 25, 40)
    )
    client = Mock(timeout_s=1)
    client.status.side_effect = [
        start,
        replace(start, eventtime=start.eventtime + 1),
        replace(final, eventtime=start.eventtime + 2, idle=False),
        replace(final, eventtime=start.eventtime + 3),
        replace(final, eventtime=start.eventtime + 4, process_id=start.process_id + 1),
    ]
    monkeypatch.setattr("src.automation.sleep", lambda timeout: None)
    motion = LiveMotion(
        client, StationVersion(1, FIXTURE, CONNECTION, start.firmware_key, "Operator")
    )
    motion.verify(reference=True)
    motion.move(Move(start.xyz, final.xyz, 30))
    assert client.move_xyz.call_count == 1
    with pytest.raises(MoonrakerError, match="restarted"):
        motion.verify(reference=True)
