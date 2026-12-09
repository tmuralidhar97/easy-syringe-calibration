import json
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from src import automation_storage, machine_control, storage, xyz_route
from src.automation import LiveMotion
from src.automation_storage import StationVersion
from src.automation_ui import _status
from src.calibration import create_session
from src.hardware_access import HardwareLease
from src.machine_control import HomingApproval, HomingWorker, homing_interlock
from src.moonraker import (
    STEPPER,
    Connection,
    Moonraker,
    MoonrakerError,
    UncertainMotion,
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
                STEPPER: {"rotation_distance": 1, "microsteps": 16},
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


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("from_home", [False, True])
def test_xyz_route_uses_only_validated_xyz_motion(
    printer, tmp_path, monkeypatch, timeout, from_home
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
            "geometry_notes": "Mock fixture clearance",
        }
    )
    start = (10, 10, 40)
    if from_home:
        start = (2, 1, 40.001875)
        if timeout:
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

    def mock_client(connection, api_key):
        return Moonraker(connection, api_key, transport=httpx.MockTransport(transport))

    monkeypatch.setattr(xyz_route, "Moonraker", mock_client)
    revision = automation_storage.save_stations(draft, CONNECTION, None)
    with pytest.raises(ValueError, match="Validate the XYZ route"):
        RouteWorker().start(
            automation_storage.current_stations(), start, "", authorized=True
        )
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
        with pytest.raises(ValueError, match="outside the validated station route"):
            control.start(saved, (3, 1, start[2]), "", authorized=True)
        assert not server.scripts
    with pytest.raises(ValueError, match="Confirm clearance"):
        control.start(saved, start, "", authorized=False)
    # COM6 can remain in use during this toolhead-only test.
    with HardwareLease():
        if timeout:
            control.start(saved, start, "", authorized=True)
        else:

            def read_status(connection, api_key):
                with mock_client(connection, api_key) as client:
                    return client.status()

            monkeypatch.setattr("src.automation_ui.route_worker", control)
            monkeypatch.setattr("src.automation_ui._status", read_status)
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10
            )
            app.session_state["calibration_tab"] = "Automated"
            app.session_state["auto_sim"] = False
            app.run()
            assert not app.exception
            assert app.button(key="xyz_start").disabled
            if from_home:
                assert app.button(key="xyz_save_home").disabled
                app.checkbox(key=f"xyz_home_clear_{revision}").set_value(True).run()
                app.button(key="xyz_save_home").click().run()
                assert not app.exception
                updated = automation_storage.current_stations()
                assert updated.version > revision
                assert updated.draft.post_homing_xyz == start
                assert updated.draft.for_xyz() == draft.for_xyz()
                assert not server.scripts
                revision = updated.version
            assert not any(
                widget.key == "auto_transfer_steps" for widget in app.number_input
            )
            app.checkbox(key=f"xyz_arm_{revision}_0").set_value(True).run()
            app.button(key="xyz_start").click().run()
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
        control.recover(CONNECTION, "", "Operator", inspected=True)
        assert outstanding_xyz_route() is None
        assert automation_storage.current_stations().xyz_firmware_key is None
    else:
        assert outstanding_xyz_route() is None
        entry = (
            [
                "G1 X10.000000000 Y10.000000000 F600.000000000",
                "G1 Z40.000000000 F180.000000000",
            ]
            if from_home
            else []
        )
        assert [script.splitlines()[0] for script in server.scripts] == entry + [
            "G1 Z20.000000000 F180.000000000",
            "G1 Z40.000000000 F180.000000000",
            "G1 X50.000000000 Y10.000000000 F600.000000000",
            "G1 Z22.000000000 F180.000000000",
            "G1 Z40.000000000 F180.000000000",
        ]
    assert not storage.list_sessions()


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


def test_home_xyz_waits_for_m400_idle_and_verified_homed_axes(p1):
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


def test_home_all_sends_one_g28_after_clear_path_confirmation(
    p1, tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    automation_storage.save_stations(StationDraft({"travel_z": 40.0}), CONNECTION, None)
    with Moonraker(CONNECTION, transport=httpx.MockTransport(p1)) as client:
        status = client.machine_status()
    monkeypatch.setattr(
        "src.machine_control_ui._refresh", lambda *args: (True, "ready", status, None)
    )
    worker = HomingWorker()
    monkeypatch.setattr("src.machine_control_ui.homing_worker", worker)

    def transport(request):
        response = p1(request)
        if request.url.path == "/printer/gcode/script":
            p1.status["toolhead"]["homed_axes"] = "xyz"
        return response

    monkeypatch.setattr(
        machine_control,
        "Moonraker",
        lambda connection, key: Moonraker(
            connection, key, transport=httpx.MockTransport(transport)
        ),
    )
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10
    )
    app.session_state["calibration_tab"] = "Station setup"
    app.run()
    app.button(key="station_check").click().run()
    assert not app.exception
    assert any("Klipper ready" in caption.value for caption in app.caption)
    assert all(
        next(metric for metric in app.metric if metric.label == axis).value == "—"
        for axis in "XYZ"
    )
    assert app.button(key="machine_home_xyz").disabled
    app.checkbox(key="machine_path_clear_1_1").set_value(True).run()
    assert not app.exception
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
    ]
    assert all(
        app.button(key=f"machine_home_{axis}").disabled for axis in ("x", "y", "z")
    )
    assert not p1.scripts
    with HardwareLease():
        app.button(key="machine_home_xyz").click().run()
        assert not app.exception
        assert worker.thread is not None
        worker.thread.join(5)
        assert not worker.active
    assert p1.scripts == ["G28\nM400"]
    app.run()
    assert app.button(key="machine_home_xyz").disabled


def test_station_status_can_read_p1_while_manual_balance_owns_com6(
    printer, tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    server = MockPrinter(printer)
    monkeypatch.setattr(
        "src.automation_ui.Moonraker",
        lambda connection, key: Moonraker(
            connection, key, transport=httpx.MockTransport(server)
        ),
    )
    with HardwareLease():
        status = _status(CONNECTION, "")
        status.verify_stationary()
        assert status.homed_axes == "xyz"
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
