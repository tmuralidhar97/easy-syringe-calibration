from __future__ import annotations

import logging
import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime

import httpx
import streamlit as st

from src import storage
from src.automation_storage import current_stations
from src.automation_ui import (
    render_calibration_runs,
    render_machine,
    render_run_records,
    render_station_moves,
    render_stations,
    render_syringe_control,
)
from src.balance import Balance, MassMeasurement, SimulatedBalance
from src.calibration import (
    CalibrationSession,
    create_measurement_record,
    create_session,
    movement_equivalents,
)
from src.config import BALANCE, CALIBRATION, SYRINGE
from src.hardware_access import BalanceInUse, HardwareLease, manual_kern_balance
from src.history import (
    render_history,
    session_label,
)
from src.moonraker import STEPPER, Moonraker, MoonrakerError
from src.syringe import MotorConfiguration
from src.ui_format import MOVEMENT_FORMATS, format_steps
from src.volume import water_density_g_ml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
STORAGE_ERRORS = (OSError, sqlite3.Error, ValueError, MoonrakerError)

st.set_page_config(
    page_title="EasyAnalysis — P1 Syringe Calibration",
    page_icon=":material/science:",
    layout="wide",
)


def _manual_balance() -> Balance | None:
    session = st.session_state.get("active_session")
    if session is None or session.mode == "real":
        return manual_kern_balance
    return st.session_state.get("simulated_balance")


def _clear_manual_session() -> None:
    st.session_state["last_measurement"] = None
    st.session_state["trial_initial"] = None
    st.session_state["trial_final"] = None
    st.session_state["trial_error"] = None
    st.session_state["balance_error"] = None


def _on_session_change() -> None:
    _clear_manual_session()
    st.session_state.pop("simulated_balance", None)
    st.session_state.pop("motor_session_error", None)


def _refresh_motor_configuration() -> MotorConfiguration:
    connected = False
    try:
        station = current_stations()
        if station is None:
            raise ValueError("Save the Moonraker connection in Settings first.")
        with HardwareLease(automation=True), Moonraker(station.connection) as client:
            connected = True
            motor = client.syringe_motor_configuration()
    except STORAGE_ERRORS as error:
        if isinstance(error.__cause__, httpx.TransportError):
            connected = False
        st.session_state["motor_status"] = (connected, str(error))
        st.session_state.pop("motor_configuration", None)
        raise
    st.session_state["motor_status"] = (True, None)
    st.session_state["motor_configuration"] = motor
    st.session_state["motor_retrieved_at"] = datetime.now(UTC)
    return motor


def _check_session_motor(session: CalibrationSession) -> None:
    if session.mode == "real":
        try:
            _refresh_motor_configuration().require_session_match(session)
        except STORAGE_ERRORS as error:
            st.session_state["trial_initial"] = None
            st.session_state["trial_final"] = None
            st.session_state["motor_session_error"] = str(error)
            raise
        previous_error = st.session_state.pop("motor_session_error", None)
        if previous_error and st.session_state.get("trial_error") == previous_error:
            st.session_state["trial_error"] = None


def _render_motor_configuration() -> None:
    with st.container(border=True, gap="small"):
        st.markdown("**Syringe motor configuration**")
        if st.button("Refresh Configuration", key="refresh_motor_configuration"):
            session = st.session_state.get("active_session")
            try:
                if session is not None and session.mode == "real":
                    _check_session_motor(session)
                else:
                    _refresh_motor_configuration()
            except STORAGE_ERRORS as error:
                st.warning(str(error))
        connected, error = st.session_state.get("motor_status", (None, None))
        if connected is None:
            st.caption("Moonraker connection and configuration pending.")
        else:
            st.caption("Moonraker connected" if connected else "Moonraker unavailable")
        if error:
            st.caption(f"Configuration retrieval failed. {error}")
        if motor := st.session_state.get("motor_configuration"):
            st.caption(
                f"Configuration retrieved · {STEPPER.removeprefix('manual_stepper ')} · Direct drive"
            )
            st.caption(
                f"{motor.full_steps_per_rotation} full steps/revolution · "
                f"{motor.microsteps} microsteps/full step · "
                f"{motor.rotation_distance_mm:g} mm rotation distance"
            )
            st.caption(
                f"{motor.microsteps_per_revolution:,} microsteps/revolution · "
                f"{motor.displacement_per_microstep:.8g} mm/microstep"
            )
        if retrieved := st.session_state.get("motor_retrieved_at"):
            st.caption(f"Last successful retrieval {retrieved:%Y-%m-%d %H:%M:%S %Z}")


def _create_session_from_form() -> None:
    try:
        mode = st.session_state["new_session_mode"]
        motor = (
            MotorConfiguration(
                st.session_state["new_session_full_steps"],
                st.session_state["new_session_microsteps"],
                st.session_state["new_session_rotation_distance"],
            )
            if mode == "simulation"
            else _refresh_motor_configuration()
        )
        session = create_session(
            name=st.session_state["new_session_name"],
            syringe_id=st.session_state["new_session_syringe"],
            water_temperature_c=st.session_state["new_session_temperature"],
            repetitions_per_point=st.session_state["new_session_repetitions"],
            required_stable_readings=st.session_state["new_session_stable_readings"],
            stability_tolerance_mg=st.session_state["new_session_tolerance"],
            measurement_timeout_s=st.session_state["new_session_timeout"],
            mode=mode,
            **asdict(motor),
            leakage_validated=False if mode == "real" else None,
        )
        storage.create_session(session)
        _on_session_change()
        st.session_state["session_picker"] = session.session_id
        st.session_state["session_message"] = f"Created session {session.name}."
    except STORAGE_ERRORS as error:
        st.session_state["session_error"] = str(error)


def _read_balance(*, stable: bool) -> MassMeasurement:
    balance = _manual_balance()
    if balance is None or not balance.is_connected:
        raise ConnectionError("Connect to a balance before requesting a reading.")
    if isinstance(balance, SimulatedBalance):
        balance.set_mass(st.session_state["simulated_mass_g"])
    if stable:
        session: CalibrationSession = st.session_state["active_session"]
        return balance.read_stable_mass(
            required_readings=session.required_stable_readings,
            tolerance_mg=session.stability_tolerance_mg,
            timeout=session.measurement_timeout_s,
        )
    return balance.read_mass()


def _capture_measurement(
    *, stable: bool, error_key: str = "balance_error"
) -> MassMeasurement | None:
    st.session_state[error_key] = None
    try:
        measurement = _read_balance(stable=stable)
        st.session_state["last_measurement"] = measurement
        return measurement
    except (ConnectionError, OSError, TimeoutError, ValueError) as error:
        logger.exception("Balance measurement failed")
        st.session_state[error_key] = str(error)
        return None


def _connect_balance() -> None:
    try:
        _clear_manual_session()
        session = st.session_state.get("active_session")
        if session is not None and session.mode == "simulation":
            balance = SimulatedBalance(noise_g=0)
            balance.connect()
            st.session_state["simulated_balance"] = balance
        else:
            manual_kern_balance.connect()
    except BalanceInUse:
        st.session_state["balance_error"] = (
            f"{BALANCE.port} is in use. Wait for automated weighing to finish, or close the "
            "other EasyAnalysis instance or serial tool using the balance."
        )
    except STORAGE_ERRORS as error:
        logger.exception("Could not connect to balance")
        st.session_state["balance_error"] = str(error)


def _disconnect_from_panel() -> None:
    try:
        balance = _manual_balance()
        if balance is not None:
            balance.disconnect()
        _clear_manual_session()
    except OSError as error:
        logger.exception("Could not disconnect balance cleanly")
        st.session_state["balance_error"] = str(error)


def _render_balance_panel(*, has_session: bool, readings: bool = True) -> bool:
    balance_driver = _manual_balance()
    connected = balance_driver is not None and balance_driver.is_connected
    with st.container(gap="small", border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Balance", anchor=False, width="content")
            if connected:
                st.badge("Connected", icon=":material/check_circle:", color="green")
                st.button(
                    "Disconnect",
                    key="disconnect_balance",
                    on_click=_disconnect_from_panel,
                )
            else:
                session = st.session_state.get("active_session")
                st.button(
                    "Connect simulated balance"
                    if session is not None and session.mode == "simulation"
                    else "Connect KERN balance",
                    key="connect_balance",
                    on_click=_connect_balance,
                    type="primary",
                    icon=":material/link:",
                )
        if readings:
            with st.container(horizontal=True, gap="small"):
                st.button(
                    "Read weight",
                    disabled=not connected,
                    key="read_weight",
                    on_click=_capture_measurement,
                    kwargs={"stable": False},
                )
                st.button(
                    "Read stable weight",
                    disabled=not connected or not has_session,
                    key="read_stable_weight",
                    on_click=_capture_measurement,
                    kwargs={"stable": True},
                )
            if isinstance(balance_driver, SimulatedBalance):
                st.number_input(
                    "Simulated mass (g)", min_value=0.0, key="simulated_mass_g"
                )
            latest: MassMeasurement | None = st.session_state.get("last_measurement")
            if latest is not None:
                reading = "stable" if latest.stable else "live"
                st.write(
                    f"**{latest.mass_g:.4f} g** · {latest.mass_mg:.1f} mg · {reading} · "
                    f"{latest.timestamp:%H:%M:%S %Z}"
                )
        if st.session_state.get("balance_error"):
            st.error(st.session_state["balance_error"])
    return connected


def _trial_settings() -> dict[str, str | float | int]:
    return {
        "session_id": st.session_state["active_session"].session_id,
        "movement": float(st.session_state["commanded_movement"]),
        "movement_unit": st.session_state["movement_unit"],
        "repetition": int(st.session_state["repetition_number"]),
        "balance_epoch": manual_kern_balance.epoch,
    }


def _current_trial_mass(slot: str) -> MassMeasurement | None:
    captured = st.session_state.get(slot)
    if captured and all(
        captured.get(key) == value for key, value in _trial_settings().items()
    ):
        return captured["measurement"]
    return None


def _capture_trial_mass(slot: str) -> None:
    try:
        _check_session_motor(st.session_state["active_session"])
    except STORAGE_ERRORS as error:
        st.session_state["trial_error"] = str(error)
        return
    settings = _trial_settings()
    st.session_state[slot] = None
    st.session_state["trial_final"] = None
    if slot == "trial_final" and _current_trial_mass("trial_initial") is None:
        st.session_state["trial_error"] = (
            "Capture a new initial mass for the current movement and repetition."
        )
        return
    measurement = _capture_measurement(stable=True, error_key="trial_error")
    if measurement is not None:
        st.session_state[slot] = {**settings, "measurement": measurement}


def _session_form(sessions: list[CalibrationSession]) -> None:
    with st.sidebar:
        st.header("EasyAnalysis", anchor=False)
        if sessions:
            session_by_id = {session.session_id: session for session in sessions}
            current_id = st.session_state.get("session_picker")
            if current_id not in session_by_id:
                st.session_state["session_picker"] = sessions[0].session_id
            st.selectbox(
                "Active session",
                options=[session.session_id for session in sessions],
                format_func=lambda session_id: session_label(session_by_id[session_id]),
                key="session_picker",
                on_change=_on_session_change,
            )
        with st.expander(
            "New session", expanded=not sessions, icon=":material/add_circle:"
        ):
            mode = st.selectbox(
                "Calibration mode",
                ("real", "simulation"),
                format_func={"real": "Real hardware", "simulation": "Simulation"}.get,
                key="new_session_mode",
            )
            with st.form("create_session_form", border=False):
                st.text_input(
                    "Session name", value="P1 water calibration", key="new_session_name"
                )
                st.text_input(
                    "Syringe identifier", value="P1", key="new_session_syringe"
                )
                st.number_input(
                    "Water temperature (°C)",
                    min_value=0.0,
                    max_value=40.0,
                    value=CALIBRATION.water_temperature_c,
                    step=0.5,
                    format="%.1f",
                    key="new_session_temperature",
                )
                st.number_input(
                    "Repetitions per point",
                    min_value=1,
                    max_value=100,
                    value=CALIBRATION.repetitions,
                    step=1,
                    key="new_session_repetitions",
                )
                with st.popover("Advanced settings", width="stretch"):
                    st.markdown("**Balance stability**")
                    st.number_input(
                        "Required stable readings",
                        min_value=2,
                        max_value=50,
                        value=5,
                        step=1,
                        key="new_session_stable_readings",
                    )
                    st.number_input(
                        "Stability tolerance (mg)",
                        min_value=0.01,
                        value=0.5,
                        step=0.1,
                        key="new_session_tolerance",
                    )
                    st.number_input(
                        "Stable-reading timeout (s)",
                        min_value=1.0,
                        value=30.0,
                        step=1.0,
                        key="new_session_timeout",
                    )
                if mode == "simulation":
                    st.markdown("**Simulated motor configuration**")
                    st.number_input(
                        "Full steps per rotation",
                        min_value=1,
                        value=SYRINGE.full_steps_per_rotation,
                        step=1,
                        key="new_session_full_steps",
                    )
                    st.number_input(
                        "Microsteps per full step",
                        min_value=1,
                        value=SYRINGE.microsteps,
                        step=1,
                        key="new_session_microsteps",
                    )
                    st.number_input(
                        "Rotation distance (mm)",
                        min_value=0.001,
                        value=SYRINGE.rotation_distance_mm,
                        step=0.1,
                        format="%.3f",
                        key="new_session_rotation_distance",
                    )
                st.form_submit_button(
                    "Create session",
                    on_click=_create_session_from_form,
                    type="primary",
                    icon=":material/add:",
                    width="stretch",
                )

        if st.session_state.get("session_message"):
            st.success(st.session_state["session_message"])
            st.session_state["session_message"] = None
        if st.session_state.get("session_error"):
            st.error(st.session_state["session_error"])
            st.session_state["session_error"] = None


def _change_session_status(session_id: str, status: str) -> None:
    try:
        storage.set_session_status(session_id, status)
        _clear_manual_session()
    except STORAGE_ERRORS as error:
        st.sidebar.error(str(error))
    else:
        st.rerun()


def _render_manual_trial(
    active_session: CalibrationSession, session_open: bool
) -> None:
    records = storage.load_records(active_session.session_id)
    temperature_density = water_density_g_ml(active_session.water_temperature_c)
    connected = _render_balance_panel(has_session=True)
    motor_error = st.session_state.get("motor_session_error")
    if motor_error:
        st.warning(
            f"{motor_error} Recheck the motor configuration before recording more trials."
        )
        if st.button("Recheck motor configuration", key="refresh_motor_configuration"):
            try:
                _check_session_motor(active_session)
            except STORAGE_ERRORS as error:
                st.error(str(error))
            else:
                st.rerun()
    can_measure = session_open and not motor_error

    with st.container():
        st.header("Manual trial", anchor=False, divider="blue")
        if not session_open:
            st.info(
                "This session is read-only. Select an open session to record trials."
            )
        with st.grid(3, min_column_width=160):
            movement = st.number_input(
                "Commanded movement",
                min_value=0.001,
                value=1.0,
                step=0.1,
                format=MOVEMENT_FORMATS[st.session_state.get("movement_unit", "mm")],
                key="commanded_movement",
            )
            movement_unit = st.selectbox(
                "Movement unit",
                ["mm", "motor revolutions", "full steps", "microsteps"],
                key="movement_unit",
            )
            repetition = st.number_input(
                "Replicate",
                min_value=1,
                max_value=active_session.repetitions_per_point,
                value=1,
                step=1,
                key="repetition_number",
            )

        equivalents = movement_equivalents(
            float(movement),
            movement_unit,  # type: ignore[arg-type]
            full_steps_per_rotation=active_session.full_steps_per_rotation,
            microsteps=active_session.microsteps,
            rotation_distance_mm=active_session.rotation_distance_mm,
        )
        with st.expander("Movement details"):
            st.write(
                f"**{equivalents.nominal_displacement_mm:.3f} mm** nominal travel · "
                f"{equivalents.revolutions:.5f} motor revolutions · "
                f"{format_steps(equivalents.full_steps)} full steps · "
                f"{format_steps(equivalents.microsteps)} microsteps"
            )
            st.caption(
                "Movement equivalents use the session's Klipper configuration. "
                f"Water density at {active_session.water_temperature_c:.1f} °C is "
                f"{temperature_density:.6f} g/mL."
            )

        repetitions_done = sum(
            1
            for record in records
            if record["included"]
            and abs(record["commanded_microsteps"] - equivalents.microsteps) < 1e-9
        )
        st.progress(
            min(repetitions_done / active_session.repetitions_per_point, 1.0),
            text=(
                f"{repetitions_done} of {active_session.repetitions_per_point} "
                "repetitions accepted at this movement"
            ),
        )

        initial = _current_trial_mass("trial_initial")
        final = _current_trial_mass("trial_final")
        if session_open:
            if not connected:
                st.caption("Connect the balance to weigh the container.")
            elif initial is None:
                st.caption("Put the empty receiving container on the balance.")
            elif final is None:
                st.caption(
                    "Dispense the water manually, then return the container to the balance."
                )

        steps = st.grid(2, min_column_width=220)
        with steps.cell(), st.container(gap="small", border=True):
            st.metric("Initial mass", f"{initial.mass_g:.4f} g" if initial else "—")
            st.button(
                "Weigh before",
                key="capture_initial",
                disabled=not can_measure or not connected,
                type="primary"
                if initial is None and connected and session_open
                else "secondary",
                width="stretch",
                on_click=_capture_trial_mass,
                args=("trial_initial",),
            )
        with steps.cell(), st.container(gap="small", border=True):
            st.metric("Final mass", f"{final.mass_g:.4f} g" if final else "—")
            st.button(
                "Weigh after",
                key="capture_final",
                disabled=not can_measure or not connected or initial is None,
                type="primary"
                if initial is not None and final is None
                else "secondary",
                width="stretch",
                on_click=_capture_trial_mass,
                args=("trial_final",),
            )
        if trial_error := st.session_state.get("trial_error"):
            st.error(trial_error)

        net_mass_g = None
        if initial is not None and final is not None:
            net_mass_g = final.mass_g - initial.mass_g
            if net_mass_g > 0:
                with st.grid(2, min_column_width=200):
                    st.metric(
                        "Dispensed water", f"{net_mass_g * 1000:.1f} mg", border=True
                    )
                    st.metric(
                        "Calculated volume",
                        f"{net_mass_g / temperature_density:.4f} mL",
                        border=True,
                    )
            else:
                st.error(
                    "Final mass must be greater than initial mass. Capture the final mass again."
                )

        with st.expander("Notes"):
            notes = st.text_area("Trial notes (optional)", key="trial_notes")
        if (
            st.button(
                "Save measurement",
                type="primary",
                icon=":material/save:",
                disabled=not can_measure or net_mass_g is None or net_mass_g <= 0,
                key="save_measurement",
            )
            and initial is not None
            and final is not None
        ):
            try:
                _check_session_motor(active_session)
                record = create_measurement_record(
                    active_session,
                    movement=float(movement),
                    movement_unit=movement_unit,  # type: ignore[arg-type]
                    repetition=int(repetition),
                    initial=initial,
                    final=final,
                    notes=notes,
                )
                updated = storage.append_record(active_session.session_id, record)
                if (
                    len(
                        {
                            row["commanded_microsteps"]
                            for row in updated
                            if row["included"]
                        }
                    )
                    >= 2
                ):
                    try:
                        storage.save_model(active_session.session_id)
                    except STORAGE_ERRORS as error:
                        logger.warning(
                            "Measurement saved. Provisional fit unavailable: %s", error
                        )
                st.session_state["trial_initial"] = None
                st.session_state["trial_final"] = None
                st.session_state["trial_error"] = None
                st.session_state["measurement_saved"] = (
                    f"Saved {record.net_water_mass_mg:.1f} mg water "
                    f"({record.calculated_volume_ml:.4f} mL)."
                )
                st.rerun()
            except STORAGE_ERRORS as error:
                st.error(str(error))


def _render_manual_control(available_sessions: list[CalibrationSession]) -> None:
    _session_form(available_sessions)
    active_id = st.session_state.get("session_picker")
    active_session = next(
        (session for session in available_sessions if session.session_id == active_id),
        None,
    )
    st.session_state["active_session"] = active_session
    render_machine()
    render_station_moves()
    render_syringe_control()
    with st.expander(
        "Commissioning tests", key="manual_commissioning", on_change="rerun"
    ) as commissioning:
        if commissioning.open:
            render_calibration_runs(commissioning=True)
    with st.expander(
        "Run recovery and commissioning records",
        key="manual_run_records",
        on_change="rerun",
    ) as records:
        if records.open:
            render_run_records()
    if active_session is None:
        _render_balance_panel(has_session=False)
        st.info("Create a session in the sidebar to save manual trials.")
        return
    session_open = (
        active_session.status == "open"
        and storage.automation_context(active_session.session_id) is None
    )
    if active_session.status != "archived":
        with st.sidebar.expander("Manage session"):
            if session_open and st.button(
                "Mark session completed", key="complete_session", width="stretch"
            ):
                _change_session_status(active_session.session_id, "completed")
            if st.button("Archive session", key="archive_session", width="stretch"):
                _change_session_status(active_session.session_id, "archived")
    if message := st.session_state.pop("measurement_saved", None):
        st.success(message)
    _render_manual_trial(active_session, session_open)


for state_key, default in (
    ("last_measurement", None),
    ("balance_error", None),
    ("trial_initial", None),
    ("trial_final", None),
    ("session_picker", None),
):
    if state_key not in st.session_state:
        st.session_state[state_key] = default

st.title("P1 syringe calibration", anchor=False, icon=":material/science:")

try:
    available_sessions = storage.list_sessions()
except STORAGE_ERRORS as error:
    st.error(f"Could not open calibration storage. {error}")
    st.stop()

calibration_tab, manual_tab, results_tab, settings_tab = st.tabs(
    ["Calibration", "Manual Control", "Results & History", "Settings"],
    key="calibration_tab",
    on_change="rerun",
)
if calibration_tab.open:
    with calibration_tab:
        render_calibration_runs()
elif manual_tab.open:
    with manual_tab:
        _render_manual_control(available_sessions)
elif results_tab.open:
    with results_tab:
        render_history(available_sessions)
elif settings_tab.open:
    with settings_tab:
        st.session_state["active_session"] = None
        render_stations()
        with st.expander("KERN balance connection"):
            st.caption(
                f"Serial port {BALANCE.port} · {BALANCE.baudrate} baud · {BALANCE.timeout_s:g} s timeout"
            )
            _render_balance_panel(has_session=False, readings=False)
        with st.expander("Motor configuration and diagnostics"):
            _render_motor_configuration()
