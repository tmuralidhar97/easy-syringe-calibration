from __future__ import annotations

import sqlite3

import streamlit as st

from src.automation_storage import StationVersion
from src.hardware_access import HardwareLease
from src.machine_control import (
    HomingApproval,
    homing_interlock,
    homing_worker,
    verify_preparation_ready,
)
from src.moonraker import (
    SYRINGE_HOMING_MODE,
    SYRINGE_PREPARATION_MODE,
    Connection,
    MachineStatus,
    Moonraker,
    MoonrakerError,
    invalidate_syringe_position,
    known_syringe_position,
    syringe_tracking_active,
    verify_homing_start,
)
from src.safety import same_position
from src.stations import P1_DISPENSING_REFERENCE, XYZ

UI_ERRORS = (ValueError, MoonrakerError, OSError, sqlite3.Error)
HOME_LABELS = {
    "XYZ": "Home all",
    "X": "Home X",
    "Y": "Home Y",
    "Z": "Home Z",
    SYRINGE_HOMING_MODE: "Home Syringe",
}


def _refresh(
    connection: Connection,
) -> tuple[bool, str, MachineStatus | None, str | None]:
    connected = False
    state = "Unavailable"
    try:
        with Moonraker(connection) as client:
            info = client.connectivity()
            connected = True
            state = info.get("klippy_state", "unknown")
            if info.get("klippy_connected") is False or state != "ready":
                invalidate_syringe_position(connection)
                return connected, state, None, info.get("klippy_state_message")
            status = client.machine_status()
            return connected, status.state, status, None
    except UI_ERRORS as error:
        invalidate_syringe_position(connection)
        return connected, state, None, str(error)


def _axis_status(live: tuple[XYZ, str] | None) -> None:
    coordinates = dict.fromkeys("XYZ", "—")
    if live is not None:
        position, homed_axes = live
        for axis, value in zip("XYZ", position, strict=True):
            if axis.lower() in homed_axes:
                coordinates[axis] = f"{value:.2f} mm"
    st.caption(" · ".join(f"{axis} {value}" for axis, value in coordinates.items()))


def _stationary(status: MachineStatus) -> bool:
    return status.idle and same_position(status.xyz, status.live_xyz)


def render_machine_control(
    connection: Connection,
    station_version: int | None,
    partial_clearance_z: float | None,
    station: StationVersion | None = None,
    *,
    calibration_only: bool = False,
) -> None:
    st.subheader("Machine", anchor=False)
    status_line = st.empty()
    settings = st.container(horizontal=True, gap="small")
    controls = st.container(horizontal=True, gap="small")
    manual_refresh = settings.button(
        "Refresh status", key="station_check", disabled=not connection.url
    )
    if manual_refresh:
        st.session_state["machine_report"] = (connection, _refresh(connection))
        st.session_state.pop("machine_pending_home", None)
    active = homing_worker.active
    progress = homing_worker.progress
    reported = st.session_state.get("machine_report")
    connected, state, status, error = (
        reported[1]
        if reported and reported[0] == connection
        else (
            False,
            "Unknown",
            None,
            None,
        )
    )
    if (
        progress
        and progress.connection == connection
        and progress.status is not None
        and (
            not reported
            or reported[0] != connection
            or (
                status is not None
                and progress.status.process_id == status.process_id
                and progress.status.eventtime > status.eventtime
            )
        )
    ):
        status = progress.status
        connected, state = True, status.state

    calibration_block, attempt = homing_interlock()
    if attempt and not active:
        invalidate_syringe_position(connection)
    observed_stationary = st.session_state.get("machine_observed_stationary")
    if (
        not (manual_refresh or active or calibration_block or attempt)
        and syringe_tracking_active(connection)
        and (
            status is None
            or known_syringe_position(connection, status) is None
            or observed_stationary == (connection, not _stationary(status))
        )
    ):
        connected, state, status, error = _refresh(connection)
        st.session_state["machine_report"] = (
            connection,
            (connected, state, status, error),
        )
    if error:
        st.error(error)
    if status and status.capture_blockers:
        st.error("Motion is blocked by " + "; ".join(status.capture_blockers) + ".")
    if calibration_block:
        st.warning(calibration_block)
    if attempt and not active:
        _render_recovery(connection, attempt)
    if active:
        status_line.caption(
            "Syringe preparation in progress"
            if progress and progress.axes == SYRINGE_PREPARATION_MODE
            else "Homing in progress"
        )
    elif status:
        homed = f"{status.homed_axes.upper()} homed" if status.homed_axes else "Unhomed"
        status_line.caption(f"Klipper {state} · {status.activity} · {homed}")
    elif connected:
        status_line.caption(f"Moonraker connected · Klipper {state}")
    elif connection.url:
        status_line.caption("Klipper status is checked before homing.")
    else:
        status_line.caption("Enter the Moonraker URL in Printer connection.")

    reasons = {"Z": "P1 homes all three axes for G28 Z. Use Home all."}
    for axes in ("X", "Y"):
        if status is None:
            reasons[axes] = "Refresh status to check the machine."
        else:
            try:
                verify_homing_start(status, axes, partial_clearance_z)
            except MoonrakerError as error:
                reasons[axes] = str(error)

    homing_block = (
        "Homing is already in progress."
        if active
        else calibration_block
        or ("Clear the interrupted homing attempt." if attempt else None)
        or (
            "Enter the Moonraker URL in Printer connection."
            if not connection.url
            else None
        )
    )
    if homing_block:
        st.session_state.pop("machine_pending_home", None)
    preparation_reason = homing_block or _preparation_reason(
        connection, station, status
    )
    with controls:
        for axes, label in HOME_LABELS.items():
            if calibration_only and axes in {"X", "Y", "Z"}:
                continue
            reason = homing_block or reasons.get(axes)
            if st.button(
                "Home XYZ" if calibration_only and axes == "XYZ" else label,
                key=f"machine_home_{axes.lower()}",
                disabled=reason is not None,
                help=reason,
                type="primary" if axes == "XYZ" else "secondary",
            ):
                st.session_state["machine_report"] = (connection, _refresh(connection))
                st.session_state["machine_pending_home"] = (
                    connection,
                    station_version,
                    axes,
                )
                st.rerun()
        if (
            st.button(
                "Prepare Syringe"
                if calibration_only
                else "Move to Dispensing Reference",
                key="machine_prepare_syringe",
                disabled=preparation_reason is not None,
                help=preparation_reason,
            )
            and station is not None
            and status is not None
        ):
            try:
                report = _refresh(connection)
                st.session_state["machine_report"] = (connection, report)
                if report[2] is None:
                    raise MoonrakerError(report[3] or "Klipper status is unavailable.")
                homing_worker.prepare(station, report[2])
            except UI_ERRORS as error:
                st.error(str(error))
            else:
                st.rerun()
    pending = st.session_state.get("machine_pending_home")
    if pending and pending[:2] == (connection, station_version):
        _confirm_homing(
            connection, station_version, pending[2], partial_clearance_z, status
        )
    else:
        st.session_state.pop("machine_pending_home", None)
    watch_xyz = bool(
        connection.url
        and (
            (station and station.connection.url == connection.url)
            or (reported and reported[0] == connection)
            or (progress and progress.connection == connection)
        )
    )
    _render_live_machine_readout(
        connection,
        station,
        status,
        watch_xyz,
        active,
        (calibration_block, attempt),
        preparation_reason,
    )


def _preparation_reason(
    connection: Connection, station: StationVersion | None, status: MachineStatus | None
) -> str | None:
    if station is None or station.connection != connection:
        return "Save and validate the loaded syringe preparation settings."
    if status is None:
        return "Refresh Klipper status, then home the syringe."
    try:
        verify_preparation_ready(station, status)
        with HardwareLease(automation=True):
            pass
    except UI_ERRORS as error:
        return str(error)
    return None


@st.fragment(run_every=1)
def _render_live_machine_readout(
    connection: Connection,
    station: StationVersion | None,
    status: MachineStatus | None,
    watch_xyz: bool,
    was_active: bool,
    interlock: tuple[str | None, dict | None],
    preparation_reason: str | None,
) -> None:
    active = homing_worker.active
    if active != was_active or homing_interlock() != interlock:
        st.rerun()

    readout = None
    observe_syringe = not (active or any(interlock)) and syringe_tracking_active(
        connection
    )
    progress = homing_worker.progress
    xyz_homing = active and progress is not None and progress.axes in ("XYZ", "X", "Y")
    if (watch_xyz or observe_syringe) and not xyz_homing:
        try:
            with Moonraker(Connection(connection.url, 1.0)) as client:
                readout = client.live_readout(observe_syringe=observe_syringe)
        except UI_ERRORS:
            pass
    if observe_syringe:
        if not syringe_tracking_active(connection):
            st.session_state.pop("machine_observed_stationary", None)
            st.rerun()
        if readout and readout.syringe_position is not None:
            previous = st.session_state.get("machine_observed_stationary")
            observed = (connection, readout.stationary)
            st.session_state["machine_observed_stationary"] = observed
            if (
                previous != observed
                and status
                and _stationary(status) != readout.stationary
                and station
                and station.syringe_preparation_validated
            ):
                st.rerun()
    _axis_status((readout.live_xyz, readout.homed_axes) if readout else None)
    position = readout.syringe_position if readout else None
    reference = station.draft.data.get("controller_reference") if station else None
    shown_position = f"{position:.3f} mm" if position is not None else "unknown"
    if type(reference) not in (int, float):
        shown_reference = f"{P1_DISPENSING_REFERENCE:g} mm proposed, not saved"
    elif station and station.syringe_preparation_validated:
        shown_reference = f"{reference:g} mm"
    else:
        shown_reference = f"{reference:g} mm, validation pending"
    st.caption(
        f"Syringe {'homed' if position is not None else 'home unconfirmed'} · "
        f"Commanded position {shown_position} · Dispensing reference {shown_reference}"
    )
    st.caption(preparation_reason or "Ready to move to the dispensing reference.")
    _render_progress(connection)


def _confirm_homing(
    connection: Connection,
    station_version: int | None,
    axes: str,
    clearance_z: float | None,
    status: MachineStatus | None,
) -> None:
    with st.container(border=True):
        syringe = axes == SYRINGE_HOMING_MODE
        approval = None
        try:
            if status is None:
                raise MoonrakerError(
                    "Klipper status is unavailable. Check the connection and try again."
                )
            if syringe:
                approval = HomingApproval.validate_unloaded_syringe(
                    connection, station_version, status, inspected=True
                )
            else:
                approval = HomingApproval.validate_route(
                    connection,
                    station_version,
                    status,
                    "",
                    (axes,),
                    clearance_z,
                    inspected=True,
                )
        except UI_ERRORS as error:
            st.error(str(error))
        with st.container(horizontal=True):
            start = st.button(
                "Start syringe homing" if syringe else "Start homing",
                key="machine_confirm_home",
                disabled=approval is None,
                type="primary",
                help=(
                    "Before starting, disconnect the plunger and verify the carriage path is clear."
                    if syringe
                    else "Before starting, verify the toolhead path is clear and you have exclusive control of P1."
                ),
            )
            cancel = st.button("Cancel", key="machine_cancel_home")
        if start and approval is not None and status is not None:
            try:
                homing_worker.start(axes, approval, status, "", path_clear=True)
            except UI_ERRORS as error:
                st.error(str(error))
            else:
                st.session_state.pop("machine_pending_home", None)
                st.rerun()
        if cancel:
            st.session_state.pop("machine_pending_home", None)
            st.rerun()


def _render_progress(connection: Connection) -> None:
    progress = homing_worker.progress
    if not progress or progress.connection != connection:
        return
    if progress.error:
        st.error(f"{progress.phase}. {progress.error}")
    elif progress.axes == SYRINGE_PREPARATION_MODE:
        if progress.status is not None:
            st.success(progress.phase)
        else:
            st.info(progress.phase)
    elif progress.axes == SYRINGE_HOMING_MODE:
        if progress.status and progress.status.syringe_home_state:
            _, position = progress.status.syringe_home_state
            st.success(
                f"Syringe homed. Klipper reports position {position:.1f} mm, homed = 1 "
                "and the limit switch OPEN."
            )
        else:
            st.info(f"Syringe homing. {progress.phase}.")
    elif progress.status:
        st.success(
            f"{progress.phase}. Klipper reports {progress.status.homed_axes.upper()} homed."
        )
    else:
        st.info(f"{progress.axes} · {progress.phase}.")


def _render_recovery(connection: Connection, attempt: dict) -> None:
    st.error(
        attempt["error"]
        or "Homing may have been interrupted. Inspect P1 before issuing more motion."
    )
    with st.form("machine_recovery"):
        operator = st.text_input(
            "Operator inspecting P1", key="machine_recovery_operator"
        )
        st.write(
            "Inspect P1 and verify motion has stopped and the homing queue is empty before recording recovery."
        )
        if st.form_submit_button("Confirm inspection and recover"):
            try:
                homing_worker.recover(connection, "", operator, inspected=True)
            except UI_ERRORS as error:
                st.error(str(error))
            else:
                st.session_state.pop("machine_report", None)
                st.rerun()
