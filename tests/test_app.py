import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import storage
from src.automation_storage import current_stations, save_stations
from src.balance import MassMeasurement
from src.calibration import create_measurement_record, create_session
from src.hardware_access import HardwareLease, ManualKernBalance
from src.moonraker import Connection
from src.stations import SIMULATION_STATIONS
from src.syringe import MotorConfiguration

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def mock_motor_configuration(monkeypatch, configuration):
    save_stations(SIMULATION_STATIONS, Connection("http://mock-p1:7125"), None)
    monkeypatch.setattr(
        "src.moonraker.Moonraker.syringe_motor_configuration",
        lambda client: configuration[0],
    )
    monkeypatch.setattr(
        "src.machine_control_ui.Moonraker.live_readout", lambda *args, **kwargs: None
    )


def test_real_session_stores_the_live_motor_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    mock_motor_configuration(monkeypatch, [MotorConfiguration(400, 32, 2.0)])
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    app.session_state["calibration_tab"] = "Settings"
    app.run()
    app.button(key="refresh_motor_configuration").click().run()
    assert not app.exception
    assert any(
        "12,800 microsteps/revolution" in caption.value for caption in app.caption
    )
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    assert not any(
        widget.key == "new_session_microsteps" for widget in app.number_input
    )
    next(
        button for button in app.button if button.label == "Create session"
    ).click().run()
    assert not app.exception
    (session,) = storage.list_sessions()
    assert MotorConfiguration.from_session(session) == MotorConfiguration(400, 32, 2.0)


def test_real_session_requires_motor_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    next(
        button for button in app.button if button.label == "Create session"
    ).click().run()
    assert not app.exception
    assert not storage.list_sessions()
    assert any("Save the Moonraker connection" in error.value for error in app.error)


def test_real_balance_connection_can_be_reused_after_browser_reload(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    monkeypatch.setattr("src.hardware_access.manual_kern_balance", ManualKernBalance())
    motor = [MotorConfiguration(200, 16, 1.0)]
    mock_motor_configuration(monkeypatch, motor)
    storage.create_session(create_session(name="Manual KERN", mode="real"))
    opened = []

    class SerialBalance:
        is_open = True
        timeout = 5.0

        def reset_input_buffer(self):
            pass

        def readline(self):
            return b"S S 12.3456 g\r\n"

        def close(self):
            self.is_open = False

    def open_serial(**kwargs):
        serial_connection = SerialBalance()
        opened.append(serial_connection)
        return serial_connection

    monkeypatch.setattr("src.balance.serial.Serial", open_serial)
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    with HardwareLease():
        app.button(key="connect_balance").click().run()
        message = " ".join(error.value for error in app.error)
        assert "COM6 is in use" in message
        assert "Wait for automated weighing to finish" in message

    app.button(key="connect_balance").click().run()
    app.button(key="capture_initial").click().run()
    assert not app.exception
    assert not app.button(key="capture_final").disabled
    reopened = AppTest.from_file(str(APP_PATH))
    reopened.session_state["calibration_tab"] = "Manual Control"
    reopened.run()
    assert not reopened.exception
    assert not any(button.key == "connect_balance" for button in reopened.button)
    reopened.button(key="read_weight").click().run()
    assert not reopened.exception
    assert any("12.3456 g" in line.value for line in reopened.markdown)
    assert len(opened) == 1
    motor[0] = MotorConfiguration(200, 32, 1.0)
    app.button(key="capture_final").click().run()
    assert app.button(key="save_measurement").disabled
    assert any("differs from this session" in warning.value for warning in app.warning)
    motor[0] = MotorConfiguration(200, 16, 1.0)
    app.button(key="refresh_motor_configuration").click().run()
    assert not app.button(key="capture_initial").disabled
    assert app.button(key="capture_final").disabled
    reopened.button(key="disconnect_balance").click().run()
    assert not opened[0].is_open
    reopened.button(key="connect_balance").click().run()
    app.run()
    assert not app.exception
    assert app.button(key="capture_final").disabled
    reopened.button(key="disconnect_balance").click().run()


def test_automated_live_controls_require_station_setup_without_a_manual_session(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    app = AppTest.from_file(str(APP_PATH), default_timeout=10)
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Calibration",
        "Manual Control",
        "Results & History",
        "Settings",
    ]
    assert not any(
        widget.key in ("auto_kind", "calibration_kind") for widget in app.selectbox
    )
    assert not any(widget.key == "auto_start" for widget in app.button)
    assert not app.button(key="xyz_collect").disabled
    assert not app.button(key="xyz_weigh").disabled
    app.session_state["calibration_tab"] = "Calibration"
    app.run()
    assert not app.exception
    assert app.button(key="auto_preview_button").disabled
    assert app.button(key="auto_start").disabled
    assert not storage.list_sessions()
    mock_motor_configuration(monkeypatch, [MotorConfiguration(200, 16, 1.0)])
    app.session_state["calibration_machine"] = True
    app.run()
    assert not app.exception
    assert app.button(key="machine_home_xyz").label == "Home XYZ"
    assert app.button(key="machine_home_syringe").label == "Home Syringe"
    assert app.button(key="machine_prepare_syringe").label == "Prepare Syringe"
    assert app.button(key="machine_prepare_syringe").disabled
    assert not any(button.key == "machine_home_x" for button in app.button)


def test_station_configuration_starts_without_physical_coordinates(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Settings"
    app.run()
    assert not app.exception
    assert app.number_input(key="station_new_water_x").value is None
    assert app.number_input(key="station_new_travel_z").value is None
    assert not app.button(key="stations_validate").disabled
    assert not any(button.key == "stations_validate_xyz" for button in app.button)
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    assert not app.button(key="xyz_collect").disabled
    assert not app.button(key="xyz_weigh").disabled
    app.button(key="xyz_collect").click().run()
    assert any("Save the station coordinates" in alert.value for alert in app.error)


def test_offline_station_draft_survives_restart_and_lists_validation_issues(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)

    def unexpected_connection(*args, **kwargs):
        raise AssertionError("Saving or rejecting this draft must not connect.")

    monkeypatch.setattr("src.automation_ui._status", unexpected_connection)
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Settings"
    app.run()
    values = {
        "water_x": 110.0,
        "water_y": 233.0,
        "water_approach_z": 335.0,
        "water_work_z": 210.0,
        "balance_x": 310.0,
        "balance_y": 233.0,
        "balance_approach_z": 335.0,
        "balance_work_z": 283.0,
        "travel_z": 335.0,
        "minimum_Y": 233.0,
        "maximum_Y": 233.0,
        "xy_speed": 10.0,
        "z_speed": 3.0,
    }
    for field, value in values.items():
        app.number_input(key=f"station_new_{field}").set_value(value)
    app.button(key="stations_save").click().run()
    assert not app.exception
    assert any(
        "Saved unvalidated station revision 1" in alert.value for alert in app.success
    )
    saved = current_stations()
    assert saved.firmware_key is None
    assert saved.validated_by is None
    assert saved.connection.url == ""

    reopened = AppTest.from_file(str(APP_PATH))
    reopened.session_state["calibration_tab"] = "Settings"
    reopened.run()
    assert not reopened.exception
    for field, value in values.items():
        assert reopened.number_input(key=f"station_1_{field}").value == value
    assert reopened.number_input(key="station_1_syringe_reference").value is None
    assert reopened.number_input(key="station_1_max_load_g").value is None
    assert not any(
        field.label == "Validating operator" for field in reopened.text_input
    )
    reopened.number_input(key="station_1_aspiration_speed").set_value(-1.0)
    reopened.button(key="stations_validate").click().run()
    assert not reopened.exception
    errors = " ".join(alert.value for alert in reopened.error)
    assert "Physical dispensing reference (mm) is required." in errors
    assert "Aspiration speed (mm/s) must be positive." in errors
    assert "Confirm the physical checks before validating." in errors
    assert current_stations() == saved

    reopened.session_state["calibration_tab"] = "Calibration"
    reopened.run()
    assert not reopened.exception
    assert reopened.button(key="auto_start").label == "Start Calibration"
    assert reopened.button(key="auto_start").disabled
    assert (
        reopened.number_input(key="auto_displacement_wet_trial").label
        == "Plunger displacement (mm)"
    )


def test_station_display_formats_do_not_round_saved_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    monkeypatch.setattr(
        "src.machine_control_ui.Moonraker.live_readout",
        lambda client, *, observe_syringe: None,
    )
    config = replace(
        SIMULATION_STATIONS,
        source=replace(SIMULATION_STATIONS.source, x=10.123456789),
        travel_z=40.123456789,
        syringe_reference=-0.123456789,
        aspiration_speed=1.23456789,
        aspiration_acceleration=5.23456789,
        aspiration_settle=0.123456789,
    )
    revision = save_stations(config, Connection("http://mock-p1:7125"), None)
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Settings"
    app.run()
    assert not app.exception
    for field, raw_value, display_format in (
        ("water_x", config.source.x, "%.2f"),
        ("travel_z", config.travel_z, "%.2f"),
        ("syringe_reference", config.syringe_reference, "%.3f"),
        ("aspiration_speed", config.aspiration_speed, "%.2f"),
        ("aspiration_acceleration", config.aspiration_acceleration, "%.2f"),
        ("aspiration_settle", config.aspiration_settle, "%.1f"),
    ):
        widget = app.number_input(key=f"station_{revision}_{field}")
        assert widget.proto.format == display_format
        assert widget.value == raw_value
    app.button(key="stations_save").click().run()
    assert not app.exception
    assert current_stations().draft.for_motion() == config


def test_app_renders_and_creates_session(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    mock_motor_configuration(monkeypatch, [MotorConfiguration(200, 16, 1.0)])

    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()

    assert not app.exception
    app.text_input(key="new_session_name").set_value("AppTest session")
    app.button(key="FormSubmitter:create_session_form-Create session").click()
    app.run()

    assert not app.exception
    sessions = storage.list_sessions()
    assert len(sessions) == 1
    assert sessions[0].name == "AppTest session"


def test_app_analysis_saves_model_with_calibration_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    session = create_session(name="Analysis AppTest session")
    storage.create_session(session)
    for movement, net_mass_g in ((100, 0.05), (200, 0.10)):
        record = create_measurement_record(
            session,
            movement=movement,
            movement_unit="microsteps",
            repetition=1,
            initial=MassMeasurement(30.0, datetime.now(UTC), True, False),
            final=MassMeasurement(30.0 + net_mass_g, datetime.now(UTC), True, False),
        )
        storage.append_record(session.session_id, record)

    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Results & History"
    app.run()
    reopened = AppTest.from_file(str(APP_PATH))
    reopened.session_state["calibration_tab"] = "Results & History"
    reopened.run()
    assert not reopened.exception

    assert not app.exception
    (model,) = storage.list_models(session.session_id)
    assert model["session_id"] == session.session_id
    assert model["calibration_temperature_c"] == session.water_temperature_c
    assert model["hardware_configuration"]["microsteps_per_full_step"] == 16
    assert model["approval_status"] == "unapproved"
    assert not (tmp_path / session.session_id).exists()
    table = next(
        table for table in app.dataframe if "Net water mass (mg)" in table.value
    )
    columns = json.loads(table.proto.columns)
    assert columns["Net water mass (mg)"]["type_config"]["format"] == "%.1f"
    assert columns["Calculated volume (mL)"]["type_config"]["format"] == "%.4f"
    assert table.value["Calculated volume (mL)"].iloc[-1] == record.calculated_volume_ml


def test_saved_simulated_trial_is_visible_in_history(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    session = create_session(name="Simulated manual trial", mode="simulation")
    storage.create_session(session)
    timestamp = datetime.now(UTC)
    record = create_measurement_record(
        session,
        movement=1,
        movement_unit="mm",
        repetition=1,
        initial=MassMeasurement(20.0, timestamp, True, True),
        final=MassMeasurement(20.1, timestamp, True, True),
    )
    storage.append_record(session.session_id, record)
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    assert not app.exception
    assert not any(widget.key == "simulated_mass_g" for widget in app.number_input)
    assert app.button(key="connect_balance")
    assert app.button(key="capture_initial").disabled
    assert app.button(key="save_measurement").disabled

    reopened = AppTest.from_file(str(APP_PATH))
    reopened.session_state["calibration_tab"] = "Results & History"
    reopened.run()
    assert not reopened.exception
    assert reopened.selectbox(key="history_session").value == session.session_id
    assert any("No production model" in info.value for info in reopened.caption)
    (saved,) = storage.load_records(session.session_id)
    assert saved["simulated"] is True


def test_simulation_uses_custom_motor_settings_without_moonraker(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)

    def unexpected(*args, **kwargs):
        raise AssertionError("Simulation must not call Moonraker")

    monkeypatch.setattr(
        "src.moonraker.Moonraker.syringe_motor_configuration", unexpected
    )
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Manual Control"
    app.run()
    app.selectbox(key="new_session_mode").select("simulation").run()
    app.number_input(key="new_session_microsteps").set_value(32)
    next(
        button for button in app.button if button.label == "Create session"
    ).click().run()
    assert not app.exception
    (session,) = storage.list_sessions()
    assert session.mode == "simulation"
    assert session.microsteps == 32
    app.button(key="connect_balance").click().run()
    app.number_input(key="simulated_mass_g").set_value(25.0).run()
    app.button(key="capture_initial").click().run()
    assert not app.exception
    assert not app.button(key="capture_final").disabled


def test_history_reopens_saved_fit_and_compares_compatible_sessions(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(storage, "DATA_DIRECTORY", tmp_path)
    reference = create_session(name="Reference", syringe_id="P1-01")
    compatible = create_session(name="Follow-up", syringe_id="P1-01")
    incompatible = create_session(name="Other syringe", syringe_id="P1-02")
    for day, session in enumerate((reference, compatible, incompatible), start=1):
        storage.create_session(session)
        source_ids = []
        for movement in (100, 200):
            time = datetime(2026, 12, day, tzinfo=UTC) + timedelta(seconds=movement)
            record = create_measurement_record(
                session,
                movement=movement,
                movement_unit="microsteps",
                repetition=1,
                initial=MassMeasurement(30.0, time, True, False),
                final=MassMeasurement(30.0 + movement * 0.0005, time, True, False),
            )
            storage.append_record(session.session_id, record)
            source_ids.append(record.measurement_id)
        if session == reference:
            model_id = storage.save_model(session.session_id, source_ids)
        if session in (reference, compatible):
            storage.set_session_status(session.session_id, "completed")

    app = AppTest.from_file(str(APP_PATH))
    app.session_state["calibration_tab"] = "Results & History"
    app.run()
    app.selectbox(key="history_session").set_value(reference.session_id).run()
    app.selectbox(key=f"history_model_{reference.session_id}").set_value(model_id).run()
    assert not app.exception

    def review(label):
        reviewer = next(
            widget for widget in app.text_input if widget.label == "Reviewer"
        )
        reviewer.set_value("Reviewer")
        app.button(key=f"FormSubmitter:review_{model_id}-{label}").click().run()
        assert not app.exception

    next(
        widget
        for widget in app.selectbox
        if widget.label == "Independent accuracy-test session"
    ).set_value(compatible.session_id)
    next(
        widget
        for widget in app.number_input
        if widget.label == "Maximum acceptable volume error (mL)"
    ).set_value(0.001)
    review("Check independent accuracy")
    review("Approve production model")
    assert any("Approved production model" in message.value for message in app.success)
    assert storage.approved_model()["model_id"] == model_id

    app.selectbox(key="compare_history_session").set_value(compatible.session_id).run()
    assert not app.exception
    assert any("Slope (mL/microstep)" in table.value.columns for table in app.dataframe)
    app.selectbox(key="compare_history_session").set_value(
        incompatible.session_id
    ).run()
    assert not app.exception
    assert any(
        "different or unverified hardware" in warning.value for warning in app.warning
    )
