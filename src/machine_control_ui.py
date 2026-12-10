from __future__ import annotations

import sqlite3

import streamlit as st

from src.machine_control import HomingApproval, homing_interlock, homing_worker
from src.moonraker import (
    HOMING_COMMANDS,
    Connection,
    MachineStatus,
    Moonraker,
    MoonrakerError,
    verify_homing_start,
)

UI_ERRORS = (ValueError, MoonrakerError, OSError, sqlite3.Error)
HOME_LABELS = {"XYZ": "Home all", "X": "Home X", "Y": "Home Y", "Z": "Home Z"}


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
                return connected, state, None, info.get("klippy_state_message")
            status = client.machine_status()
            return connected, status.state, status, None
    except UI_ERRORS as error:
        return connected, state, None, str(error)


def _refresh_when_armed(connection: Connection, key: str) -> None:
    if st.session_state[key]:
        st.session_state["machine_report"] = (connection, _refresh(connection))


def _axis_status(status: MachineStatus | None, *, homing: bool) -> None:
    coordinates = dict.fromkeys("XYZ", "—")
    if status is not None and status.idle and status.state == "ready" and not homing:
        for axis, value in zip("XYZ", status.xyz, strict=True):
            if axis.lower() in status.homed_axes:
                coordinates[axis] = f"{value:.2f} mm"
    st.caption(" · ".join(f"{axis} {value}" for axis, value in coordinates.items()))


def render_machine_control(
    connection: Connection,
    station_version: int | None,
    partial_clearance_z: float | None,
) -> None:
    st.subheader("Machine", anchor=False)
    status_line = st.empty()
    settings = st.container(horizontal=True, gap="small")
    confirmation = st.container()
    controls = st.container(horizontal=True, gap="small")
    if settings.button(
        "Refresh status", key="station_check", disabled=not connection.url
    ):
        st.session_state["machine_report"] = (connection, _refresh(connection))
        st.session_state["machine_arm_nonce"] = (
            st.session_state.get("machine_arm_nonce", 0) + 1
        )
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

    if error:
        st.error(error)
    if status and status.capture_blockers:
        st.error(
            "Motion is blocked by "
            + "; ".join(status.capture_blockers)
            + "."
        )
    if status and status.homing_profile != "P1 top homing":
        st.caption("Home all uses Klipper’s configured homing routine.")

    calibration_block, attempt = homing_interlock()
    if calibration_block:
        st.warning(calibration_block)
    if attempt and not active:
        _render_recovery(connection, attempt)
    if active:
        status_line.caption("Homing in progress")
    elif status:
        homed = f"{status.homed_axes.upper()} homed" if status.homed_axes else "Unhomed"
        status_line.caption(f"Klipper {state} · {status.activity} · {homed}")
    elif connected:
        status_line.caption(f"Moonraker connected · Klipper {state}")
    elif connection.url and (reported is None or reported[0] != connection):
        status_line.caption("Confirm the homing path to check Klipper.")
    else:
        status_line.caption("Refresh status before homing.")
    reasons: dict[str, str | None] = dict.fromkeys(
        HOME_LABELS, "Refresh status to check the machine."
    )
    if not connection.url:
        reasons["XYZ"] = "Enter the Moonraker URL in Printer connection."
    elif reported and reported[0] == connection and status is None:
        reasons["XYZ"] = error or f"Klipper is {state}."
    if status:
        for axes in HOMING_COMMANDS:
            try:
                verify_homing_start(status, axes, partial_clearance_z)
            except MoonrakerError as error:
                reasons[axes] = str(error)
            else:
                reasons[axes] = None
    reasons["Z"] = "P1 homes all three axes for G28 Z. Use Home all."

    homing_block = (
        "Homing is already in progress."
        if active
        else calibration_block
        or ("Clear the interrupted homing attempt." if attempt else None)
    )
    nonce = st.session_state.get("machine_arm_nonce", 0)
    arm_key = f"machine_path_clear_{station_version}_{nonce}"
    armed = False
    if connection.url and not homing_block:
        with confirmation:
            armed = st.checkbox(
                "Klipper’s configured homing path is clear and I have exclusive control of P1.",
                key=arm_key,
                on_change=_refresh_when_armed,
                args=(connection, arm_key),
                help=(
                    "Verify clearance from the current toolhead height with the syringe, water container, "
                    "balance and cables in place."
                ),
            )
    if not homing_block and reasons["XYZ"] and (armed or not connection.url):
        confirmation.caption(f"Home all unavailable. {reasons['XYZ']}")
        if armed:
            confirmation.caption("When P1 is ready, uncheck and confirm the path again.")
    with controls:
        for axes, label in HOME_LABELS.items():
            reason = homing_block or reasons[axes]
            enabled = armed and reason is None
            if st.button(
                label,
                key=f"machine_home_{axes.lower()}",
                disabled=not enabled,
                help=reason
                or (None if enabled else "Confirm that the full homing path is clear."),
                type="primary" if axes == "XYZ" else "secondary",
            ):
                st.session_state["machine_arm_nonce"] = nonce + 1
                try:
                    if status is None:
                        raise MoonrakerError("Confirm the homing path to check Klipper.")
                    approval = HomingApproval.validate_route(
                        connection,
                        station_version,
                        status,
                        "",
                        (axes,),
                        partial_clearance_z,
                        inspected=armed,
                    )
                    homing_worker.start(
                        axes, approval, status, "", path_clear=armed
                    )
                except UI_ERRORS as blocked:
                    st.session_state["machine_start_error"] = str(blocked)
                st.rerun()
    _axis_status(status, homing=active)
    if notice := st.session_state.pop("machine_start_error", None):
        st.error(notice)
    st.fragment(_render_progress, run_every=0.5 if active else None)(connection, active)


def _render_progress(connection: Connection, was_active: bool) -> None:
    if was_active and not homing_worker.active:
        st.rerun()
    progress = homing_worker.progress
    if not progress or progress.connection != connection:
        return
    if progress.error:
        st.error(f"{progress.phase}. {progress.error}")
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
        checked = st.checkbox(
            "I inspected P1 and verified motion has stopped and no homing commands remain queued.",
            key="machine_recovery_checked",
        )
        if st.form_submit_button("Record homing recovery"):
            try:
                homing_worker.recover(connection, "", operator, inspected=checked)
            except UI_ERRORS as error:
                st.error(str(error))
            else:
                st.session_state.pop("machine_report", None)
                st.rerun()
