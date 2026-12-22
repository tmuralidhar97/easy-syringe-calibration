from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from math import isfinite

import pandas as pd
import streamlit as st

from src import automation_storage as repository
from src.automation import (
    LIVE_SYRINGE_RUNS,
    LIVE_WEIGHING_RUNS,
    STATION_TESTS,
    Request,
    canonical_position,
    manual_syringe_stroke,
    preview,
    station_test_plan,
    worker,
)
from src.calibration import create_session
from src.config import CALIBRATION
from src.hardware_access import HardwareLease, manual_kern_balance
from src.machine_control import homing_interlock, homing_worker
from src.machine_control_ui import render_machine_control
from src.moonraker import (
    Connection,
    MachineStatus,
    Moonraker,
    MoonrakerError,
    known_syringe_position,
    verify_configuration,
    verify_preparation_limits,
    verify_syringe_configuration,
    verify_syringe_homing_setup,
    verify_syringe_position,
)
from src.stations import (
    P1_DISPENSING_REFERENCE,
    PREPARATION_DEFAULTS,
    PREPARATION_FIELDS,
    SETTING_LABELS,
    StationDraft,
    XYZRoute,
)
from src.syringe import MotorConfiguration, steps_for_displacement, stroke_for
from src.ui_format import format_xyz, number_columns
from src.xyz_route import (
    outstanding_xyz_route,
    route_worker,
)

UI_ERRORS = (ValueError, MoonrakerError, OSError, sqlite3.Error)
KINDS = {
    "wet_trial": "Single Trial",
    "water_move": "Water station movement test",
    "balance_move": "Balance station movement test",
    "dry_syringe": "Dry syringe stroke",
    "repeated": "Repeated Calibration",
}
SETTING_FORMATS = {
    "aspiration_settle": "%.1f",
    "dispensing_settle": "%.1f",
    "syringe_reference": "%.3f",
    "controller_reference": "%.3f",
    "syringe_minimum": "%.3f",
    "syringe_maximum": "%.3f",
    "max_load_g": "%.4f",
    "max_water_g_per_mm": "%.4f",
}
STROKE_DEFAULTS = {
    "aspiration_speed": 1.0,
    "dispensing_speed": 1.0,
    "aspiration_acceleration": 1.0,
    "dispensing_acceleration": 1.0,
}
TRIAL_FORMATS = {
    "microsteps": "%d",
    "full_steps": "%g",
    "displacement_mm": "%.3f",
    "initial_mass_g": "%.4f",
    "final_mass_g": "%.4f",
    "net_mass_mg": "%.1f",
    "volume_ml": "%.4f",
    "transfer_s": "%.1f",
    "water_temperature_c": "%.1f",
    "aspiration_speed_mm_s": "%.2f",
    "dispensing_speed_mm_s": "%.2f",
    "aspiration_settling_s": "%.1f",
    "dispensing_settling_s": "%.1f",
}


def _status(connection: Connection) -> MachineStatus:
    with HardwareLease(automation=True), Moonraker(connection) as client:
        return client.status()


def _status_caption(status: MachineStatus) -> None:
    syringe = (
        "unavailable"
        if status.syringe_position is None
        else f"{status.syringe_position:.3f} mm"
    )
    st.caption(
        f"Klipper {status.state} · homed axes {status.homed_axes or 'none'} · "
        f"XYZ {format_xyz(status.xyz)} mm · syringe coordinate {syringe}."
    )


def render_stations() -> None:
    st.header("Stations and syringe", anchor=False, divider="blue")
    saved = repository.current_stations()
    suffix = f"station_{saved.version if saved else 'new'}"
    cfg = saved.draft.data if saved else {}
    blocked = (
        homing_worker.active
        or route_worker.active
        or (worker.active and worker.current.request.kind != "simulation")
    )
    if saved and saved.firmware_key:
        validation = (
            "Calibration validated"
            if saved.loaded_syringe_validated
            else "Loaded syringe validation pending"
        )
        st.caption(f"Revision {saved.version} · {validation}")
    elif saved and saved.syringe_preparation_validated:
        st.caption(
            f"Revision {saved.version} · Syringe preparation validated · Full calibration pending"
        )
    elif saved:
        st.caption(f"Revision {saved.version} · Draft · Live calibration disabled")
    else:
        st.caption("Save a draft to keep any coordinates you have measured.")
    if notice := st.session_state.pop("station_notice", None):
        st.success(notice)

    def number(field: str, label: str, value: float | None = None):
        return st.number_input(
            label,
            value=float(value) if value is not None else None,
            step=0.01,
            format=SETTING_FORMATS.get(field, "%.2f"),
            key=f"{suffix}_{field}",
            disabled=blocked,
        )

    with st.expander(
        "Printer connection", expanded=not bool(saved and saved.connection.url)
    ):
        url = st.text_input(
            "Moonraker URL",
            value=saved.connection.url if saved else "",
            placeholder="http://printer:7125",
            key=f"{suffix}_url",
            disabled=blocked,
        )
        timeout = st.number_input(
            "Request timeout (s)",
            1.0,
            300.0,
            saved.connection.timeout_s if saved else 10.0,
            key=f"{suffix}_timeout",
            disabled=blocked,
        )
    connection = Connection(url.strip(), timeout)

    data: dict = {}
    with st.expander(
        "Syringe preparation",
        expanded=not bool(saved and saved.syringe_preparation_validated),
    ):
        with st.grid(3, min_column_width=170):
            for field in PREPARATION_FIELDS:
                proposed = (
                    P1_DISPENSING_REFERENCE
                    if field == "controller_reference"
                    else PREPARATION_DEFAULTS.get(field)
                )
                value = cfg.get(field)
                data[field] = number(
                    field, SETTING_LABELS[field], proposed if value is None else value
                )
        preparation_checked = st.checkbox(
            "I verified the loaded path from 1.0 mm to the dispensing reference at these settings.",
            key=f"{suffix}_syringe_preparation_checked",
            disabled=blocked,
        )
        validate_preparation = st.button(
            "Validate syringe preparation",
            key="stations_validate_preparation",
            disabled=blocked,
        )
    with st.grid(2, min_column_width=260, border=True) as stations:
        for key, title, action, baseline in (
            ("water", "Water source", "Aspiration", cfg.get("source", {})),
            ("balance", "Weighing station", "Dispensing", cfg.get("balance", {})),
        ):
            with stations.cell():
                st.subheader(
                    title,
                    anchor=False,
                    icon=":material/water_drop:"
                    if key == "water"
                    else ":material/scale:",
                )
                values = {}
                with st.grid(2, min_column_width=110):
                    for field, label in (
                        ("x", "X (mm)"),
                        ("y", "Y (mm)"),
                        ("approach_z", "Approach Z (mm)"),
                        ("work_z", f"{action} Z (mm)"),
                    ):
                        values[field] = number(
                            f"{key}_{field}", label, baseline.get(field)
                        )
                data["source" if key == "water" else key] = values
    with st.expander(
        "Travel limits and clearance",
        expanded=not bool(saved and (saved.xyz_firmware_key or saved.firmware_key)),
    ):
        for field in ("minimum", "maximum"):
            bounds = cfg.get(field, (None, None, None))
            with st.grid(3, min_column_width=130):
                data[field] = [
                    number(f"{field}_{axis}", f"{axis} {field} (mm)", value)
                    for axis, value in zip("XYZ", bounds, strict=True)
                ]
        with st.grid(2, min_column_width=150):
            data["travel_z"] = number(
                "travel_z", "Safe travel Z (mm)", cfg.get("travel_z")
            )
            data["upward_z_sign"] = st.selectbox(
                "Z direction away from containers",
                (1, -1),
                index={1: 0, -1: 1}.get(cfg.get("upward_z_sign")),
                format_func=lambda sign: "Increasing Z" if sign > 0 else "Decreasing Z",
                key=f"{suffix}_direction",
                disabled=blocked,
            )
            for field in ("xy_speed", "z_speed"):
                data[field] = number(field, SETTING_LABELS[field], cfg.get(field))
        data["geometry_notes"] = st.text_area(
            "Clearance notes",
            value=cfg.get("geometry_notes") or "",
            key=f"{suffix}_geometry",
            disabled=blocked,
            help="Record toolhead clearance at travel height and at both stations.",
        )
    with st.expander("Syringe and balance"):
        with st.grid(3, min_column_width=170):
            for field, label in SETTING_LABELS.items():
                if field not in ("xy_speed", "z_speed", *PREPARATION_FIELDS):
                    data[field] = number(
                        field, label, cfg.get(field, STROKE_DEFAULTS.get(field))
                    )
        loaded_checked = st.checkbox(
            "I verified the fixture and the loaded Hamilton syringe stroke and dispensing reference.",
            key=f"{suffix}_loaded_syringe_checked",
            disabled=blocked,
            help="Confirm both station paths, tip clearance, loaded travel, speeds and load limits. Check the physical dispensing position against the entered Klipper coordinate.",
        )
        validate = st.button(
            "Validate full calibration",
            key="stations_validate",
            disabled=blocked,
        )
    save = st.button("Save draft", key="stations_save", disabled=blocked)
    if save or validate or validate_preparation:
        try:
            draft = StationDraft(data)
            options = {}
            if validate_preparation:
                if not preparation_checked:
                    raise ValueError(
                        "Confirm the loaded preparation path before validating it."
                    )
                preparation = draft.for_syringe_preparation()
                verify_preparation_limits(preparation)
                status = _status(connection)
                verify_syringe_homing_setup(status)
                verify_syringe_configuration(preparation, status)
                options["syringe_preparation_firmware_key"] = status.firmware_key
                if (
                    saved
                    and saved.firmware_key == status.firmware_key
                    and saved.connection == connection
                ):
                    try:
                        same_calibration = (
                            draft.for_motion() == saved.validated_stations()
                        )
                    except ValueError:
                        same_calibration = False
                    if same_calibration:
                        options.update(
                            firmware_key=saved.firmware_key,
                            validated_by=saved.validated_by,
                            loaded_syringe_validated=saved.loaded_syringe_validated,
                        )
            elif validate:
                issues = draft.validation_errors()
                try:
                    connection.validate()
                except ValueError as error:
                    issues.append(str(error))
                if not loaded_checked:
                    issues.append("Confirm the physical checks before validating.")
                if issues:
                    st.error(
                        "Check these settings before validating.\n\n"
                        + "\n".join(f"- {issue}" for issue in issues)
                    )
                    return
                status = _status(connection)
                candidate = draft.for_motion()
                verify_configuration(candidate, status)
                if preparation_checked:
                    verify_preparation_limits(candidate)
                else:
                    verify_syringe_position(status, candidate.controller_reference)
                preview(candidate, status.xyz)
                options = {
                    "firmware_key": status.firmware_key,
                    "validated_by": "Station setup",
                    "loaded_syringe_validated": True,
                    "syringe_preparation_firmware_key": status.firmware_key
                    if preparation_checked
                    else None,
                }
            if (
                saved
                and saved.syringe_preparation_firmware_key
                and saved.connection == connection
                and not options.get("syringe_preparation_firmware_key")
                and options.get("firmware_key", saved.syringe_preparation_firmware_key)
                == saved.syringe_preparation_firmware_key
                and all(
                    draft.data.get(field)
                    == cfg.get(field, PREPARATION_DEFAULTS.get(field))
                    for field in PREPARATION_FIELDS
                )
            ):
                options["syringe_preparation_firmware_key"] = (
                    saved.syringe_preparation_firmware_key
                )
            revision = repository.save_stations(
                draft,
                connection,
                saved.version if saved else None,
                operator=saved.operator if saved else "",
                **options,
            )
        except UI_ERRORS as error:
            st.error(str(error))
        else:
            if validate_preparation:
                st.session_state["station_notice"] = (
                    "Loaded syringe preparation validated."
                )
            elif validate:
                st.session_state["station_notice"] = (
                    f"Validated and saved station revision {revision}."
                )
            else:
                st.session_state["station_notice"] = (
                    f"Saved unvalidated station revision {revision}."
                )
            st.rerun()


def _render_preview(
    config: XYZRoute, paths: dict, steps: tuple[int, ...], position
) -> None:
    st.caption(f"Preview starts at XYZ {format_xyz(position)} mm.")
    segments = [
        {
            "Phase": name,
            "Start XYZ (mm)": format_xyz(move.start),
            "Target XYZ (mm)": format_xyz(move.target),
            "Speed (mm/s)": move.speed,
        }
        for name, sequence in paths.items()
        for move in sequence
    ]
    if segments:
        st.dataframe(
            pd.DataFrame(segments),
            column_config=number_columns({"Speed (mm/s)": "%.2f"}),
            hide_index=True,
            alt="Ordered Z-first station movement segments",
        )
    if steps:
        strokes = [asdict(stroke_for(config, count)) for count in steps]
        st.dataframe(
            pd.DataFrame(strokes),
            column_config=number_columns(
                {
                    "microsteps": "%d",
                    "full_steps": "%g",
                    "displacement": "%.3f",
                    "aspiration_target": "%.3f",
                    "dispense_target": "%.3f",
                }
            ),
            hide_index=True,
            alt="Absolute aspiration and dispensing targets",
        )


def render_station_moves() -> None:
    st.header("Station moves", anchor=False, divider="blue")
    saved = repository.current_stations()
    _, homing_attempt = homing_interlock()
    homing_blocks_start = homing_worker.active or homing_attempt is not None
    if homing_blocks_start:
        st.info("Finish or recover homing before starting a move.")
    geometry = saved.draft.data if saved else {}
    for key, label in (("source", "Collection point"), ("balance", "Weighing station")):
        station = geometry.get(key) or {}
        xyz = tuple(station.get(axis) for axis in ("x", "y", "work_z"))
        if all(value is not None for value in xyz):
            st.caption(f"{label} · XYZ {format_xyz(xyz)} mm")

    active = route_worker.active
    attempt = outstanding_xyz_route()

    with st.container(horizontal=True):
        collect = st.button(
            "Collect",
            key="xyz_collect",
            type="primary",
            icon=":material/water_drop:",
        )
        weigh = st.button("Weighing", key="xyz_weigh", icon=":material/scale:")
    if collect or weigh:
        try:
            if saved is None:
                raise ValueError(
                    "Save the station coordinates and travel limits in Settings."
                )
            if attempt or homing_blocks_start:
                raise ValueError(
                    "Finish or recover the outstanding motion operation first."
                )
            route_worker.start(
                saved,
                None,
                "",
                authorized=True,
                destination="source" if collect else "balance",
            )
        except UI_ERRORS as error:
            st.error(str(error))
        else:
            st.rerun()

    if attempt and not active:
        st.error(attempt["error"] or "An interrupted XYZ route needs inspection.")
        st.caption(
            "After stopping P1 and clearing any queued moves, clear the test fault."
        )
        if st.button("Clear XYZ test fault", key="xyz_clear_fault"):
            try:
                route_worker.clear_fault(attempt["attempt_id"])
            except UI_ERRORS as error:
                st.error(str(error))
            else:
                st.rerun()
        return
    if saved is None:
        st.info("Save the station coordinates and travel limits in Settings.")
        return
    issues = saved.draft.validation_errors(xyz_only=True)
    if issues:
        if not (collect or weigh):
            with st.expander("Missing or invalid XYZ settings"):
                st.markdown("\n".join(f"- {issue}" for issue in issues))
        return
    st.fragment(_render_xyz_progress, run_every=0.5 if active else None)(active)


def _render_xyz_progress(was_active: bool) -> None:
    if was_active and not route_worker.active:
        st.rerun()
    progress = route_worker.progress
    if progress.error:
        st.error(progress.error)
    elif progress.state != "Idle":
        st.caption(progress.state)
    if route_worker.active:
        st.button("Stop XYZ route", on_click=route_worker.stop.set)


def render_machine(*, calibration_only: bool = False) -> None:
    saved = repository.current_stations()
    if saved is None or not saved.connection.url:
        st.info("Save the printer connection in Settings to use machine controls.")
        return
    render_machine_control(
        saved.connection,
        saved.version,
        saved.draft.data.get("travel_z"),
        saved,
        calibration_only=calibration_only,
    )


def render_syringe_control() -> None:
    st.subheader("Syringe control", anchor=False)
    saved = repository.current_stations()
    if saved is None or not saved.firmware_key or not saved.loaded_syringe_validated:
        st.info(
            "Validate the full calibration setup and loaded syringe limits in Settings."
        )
        return
    config = saved.validated_stations()
    report = st.session_state.get("machine_report")
    status = report[1][2] if report and report[0] == saved.connection else None
    progress = homing_worker.progress
    if (
        progress
        and progress.connection == saved.connection
        and progress.status
        and (
            not report
            or report[0] != saved.connection
            or (
                status is not None
                and progress.status.process_id == status.process_id
                and progress.status.eventtime > status.eventtime
            )
        )
    ):
        status = progress.status
    if status and status.firmware_key != saved.firmware_key:
        status = None
    displacement = st.number_input(
        "Plunger movement (mm)",
        min_value=0.0,
        value=1.0,
        step=0.01,
        format="%.6f",
        key="manual_syringe_mm",
    )
    steps = None
    stroke_valid = False
    position = None
    aspirated = None
    block, attempt = homing_interlock()
    busy = bool(
        block or attempt or homing_worker.active or route_worker.active or worker.active
    )
    if status is not None and not busy:
        position = known_syringe_position(saved.connection, status)
        aspirated = known_syringe_position(
            saved.connection, status, aspirated_only=True
        )
        try:
            motor = MotorConfiguration.from_klipper(status.syringe_settings)
            steps = steps_for_displacement(displacement, motor)
            stroke_for(config, steps, motor=motor)
        except ValueError as error:
            st.caption(str(error))
        else:
            stroke_valid = True
    st.caption("Aspirate at the collection point. Dispense at the weighing point.")
    with st.container(horizontal=True):
        aspirate = st.button(
            "Aspirate",
            key="manual_aspirate",
            disabled=busy
            or not stroke_valid
            or position != config.controller_reference,
        )
        dispense = st.button(
            "Dispense",
            key="manual_dispense",
            disabled=busy or aspirated is None,
            help="Returns the tracked aspiration stroke to the dispensing reference.",
        )
    if aspirate or dispense:
        try:
            with st.spinner("Moving syringe…"):
                status = manual_syringe_stroke(saved, displacement, aspiration=aspirate)
        except UI_ERRORS as error:
            st.session_state["manual_syringe_result"] = (False, str(error))
        else:
            st.session_state["machine_report"] = (
                saved.connection,
                (True, status.state, status, None),
            )
            st.session_state["manual_syringe_result"] = (
                True,
                "Aspiration complete." if aspirate else "Dispensing complete.",
            )
        st.rerun()
    if message := st.session_state.pop("manual_syringe_result", None):
        (st.success if message[0] else st.error)(message[1])
    with st.grid(3, min_column_width=145):
        st.metric("Calculated microsteps", f"{steps:,}" if steps is not None else "—")
        st.metric(
            "Commanded syringe position",
            f"{position:.6g} mm" if position is not None else "Unknown",
        )
        st.metric("Dispensing reference", f"{config.controller_reference:.6g} mm")
    if position is None and not busy:
        st.caption(
            "Refresh machine status, then home and prepare the syringe if its position is unknown."
        )


def render_calibration_runs(*, commissioning: bool = False) -> None:
    saved = repository.current_stations()
    options = (*STATION_TESTS, "dry_syringe") if commissioning else LIVE_WEIGHING_RUNS
    kind = st.segmented_control(
        "Commissioning test" if commissioning else "Calibration mode",
        options,
        default=options[0],
        required=True,
        format_func=KINDS.get,
        key="commissioning_kind" if commissioning else "calibration_kind",
    )
    wet = kind in LIVE_WEIGHING_RUNS
    config = saved.validated_stations() if saved and saved.firmware_key else None
    calibration_block, homing_attempt = homing_interlock()
    motion_blocked = (
        worker.active
        or calibration_block is not None
        or homing_worker.active
        or homing_attempt is not None
        or route_worker.active
        or outstanding_xyz_route() is not None
    )
    if not commissioning:
        with st.expander(
            "Machine controls", key="calibration_machine", on_change="rerun"
        ) as machine:
            if machine.open:
                render_machine(calibration_only=True)
        report = st.session_state.get("machine_report")
        status = (
            report[1][2] if saved and report and report[0] == saved.connection else None
        )
        if st.button(
            "Check readiness", key="auto_status", disabled=not saved or motion_blocked
        ):
            try:
                status = _status(saved.connection)
                st.session_state["machine_report"] = (
                    saved.connection,
                    (True, status.state, status, None),
                )
            except UI_ERRORS as error:
                status = None
                st.session_state.pop("machine_report", None)
                st.error(str(error))
        loaded = bool(saved and saved.firmware_key and saved.loaded_syringe_validated)
        position = (
            known_syringe_position(saved.connection, status)
            if saved and status
            else None
        )
        with st.container(horizontal=True):
            st.badge(
                "XYZ homed"
                if status and set("xyz") <= set(status.homed_axes)
                else "XYZ home unconfirmed"
            )
            st.badge(
                "Syringe prepared"
                if loaded
                and config is not None
                and position == config.controller_reference
                else "Syringe homed, preparation unconfirmed"
                if position is not None
                else "Syringe home unconfirmed"
            )
            st.badge(
                "Loaded limits validated"
                if loaded
                else "Validate loaded limits in Settings"
            )
            st.badge(
                "KERN in use by Manual Control"
                if manual_kern_balance.is_connected
                else "KERN connects at start"
            )
    if config is None:
        st.info("Validate the full calibration setup in Settings to run live trials.")
    if motion_blocked and not worker.active:
        st.info(
            calibration_block
            or "Finish or recover the outstanding motion operation first."
        )

    if reset_kind := st.session_state.pop("auto_reset_kind", None):
        st.session_state[f"auto_checks_{reset_kind}"] = False
    displacements: tuple[float, ...] = ()
    invalid_stroke = False
    if kind == "repeated":
        values = st.text_input(
            "Plunger displacements (mm)",
            key="auto_displacements",
            help="Separate settings with commas.",
        )
        try:
            displacements = tuple(float(value.strip()) for value in values.split(","))
            invalid_stroke = any(not isfinite(mm) or mm <= 0 for mm in displacements)
        except ValueError:
            invalid_stroke = True
        if invalid_stroke and values:
            st.caption("Enter positive displacements separated by commas.")
    elif kind not in STATION_TESTS:
        displacement = st.number_input(
            "Plunger displacement (mm)",
            min_value=0.000001,
            value=None,
            step=0.01,
            format="%.6f",
            key=f"auto_displacement_{kind}",
        )
        if displacement is not None:
            displacements = (displacement,)
        invalid_stroke = not displacements

    repetitions, temperature, water = 1, CALIBRATION.water_temperature_c, 0.0
    if wet:
        with st.grid(4, min_column_width=145):
            if kind == "repeated":
                repetitions = st.number_input(
                    "Repetitions per displacement",
                    1,
                    100,
                    CALIBRATION.repetitions,
                    key=f"auto_reps_{kind}",
                )
            else:
                st.metric("Repetitions", 1)
            temperature = st.number_input(
                "Water temperature (°C)",
                0.0,
                40.0,
                CALIBRATION.water_temperature_c,
                step=0.5,
                key="auto_temperature",
            )
            water = st.number_input(
                "Usable source water (g)",
                min_value=0.0,
                value=0.0,
                step=0.1,
                key=f"auto_source_{kind}",
                help="Water above the minimum immersion level at the validated aspiration height.",
            )
            st.metric(
                "Total measurements",
                0 if invalid_stroke else len(displacements) * repetitions,
            )

    operator = st.text_input("Supervising operator", key="auto_operator")
    with st.container(border=True):
        st.subheader("Pre-run checklist", anchor=False)
        st.markdown(
            "- Check the toolhead and syringe path and take exclusive control of P1.\n"
            "- Confirm the dispensing reference and loaded syringe clearance."
            + (
                "\n- Check usable water and container capacity, and release the KERN balance from Manual Control."
                if wet
                else ""
            )
        )
        confirmed = st.checkbox(
            "I have completed these checks and authorize this run.",
            key=f"auto_checks_{kind}",
        )
        leakage = st.checkbox("Syringe leak repair verified", key="auto_leakage")
        if wet and not leakage:
            st.caption("Measurements remain experimental while leakage is unresolved.")

    def read_plan():
        if saved is None or config is None:
            raise ValueError("Validate the station settings first.")
        status = _status(saved.connection)
        motor = verify_configuration(config, status)
        if status.firmware_key != saved.firmware_key:
            raise ValueError(
                "Klipper configuration changed. Revalidate the stations in Settings."
            )
        if kind in LIVE_SYRINGE_RUNS and (
            known_syringe_position(saved.connection, status)
            != config.controller_reference
        ):
            raise MoonrakerError(
                "Prepare the homed syringe at its dispensing reference first."
            )
        position = status.xyz
        if (
            kind == "dry_syringe"
            and canonical_position(config, position)[2] != config.travel_z
        ):
            raise ValueError(
                "Place the toolhead at the validated travel height before starting."
            )
        if kind in STATION_TESTS:
            paths = {KINDS[kind]: station_test_plan(config, position, kind)[:1]}
        else:
            paths = preview(config, position) if wet else {}
        steps = tuple(steps_for_displacement(mm, motor) for mm in displacements)
        if len(steps) != len(set(steps)):
            raise ValueError(
                "Each displacement must produce a distinct, positive whole microstep command."
            )
        for step in steps:
            stroke_for(config, step, motor=motor)
        return position, paths, motor, steps

    signature = (kind, saved.version if saved else None, displacements, repetitions)
    readings, tolerance, timeout = 5, 0.5, 30.0
    with st.expander("Advanced settings and movement preview"):
        if wet:
            with st.grid(3, min_column_width=140):
                readings = st.number_input(
                    "Required stable readings", 2, 50, 5, key="auto_readings"
                )
                tolerance = st.number_input(
                    "Stability tolerance (mg)", 0.01, 50.0, 0.5, key="auto_tolerance"
                )
                timeout = st.number_input(
                    "Stable reading timeout (s)", 1.0, 300.0, 30.0, key="auto_timeout"
                )
        if st.button(
            "Preview movement",
            key="auto_preview_button",
            disabled=config is None or invalid_stroke or motion_blocked,
        ):
            st.session_state.pop("auto_preview", None)
            try:
                position, paths, _, steps = read_plan()
                st.session_state["auto_preview"] = (signature, position, paths, steps)
            except UI_ERRORS as error:
                st.error(str(error))
        shown = st.session_state.get("auto_preview")
        preview_matches = shown is not None and shown[0] == signature
        if preview_matches and config is not None:
            _render_preview(config, shown[2], shown[3], shown[1])
    eligible = (
        not motion_blocked
        and not invalid_stroke
        and saved is not None
        and config is not None
        and confirmed
        and operator.strip()
        and (kind in STATION_TESTS or saved.loaded_syringe_validated)
        and (not wet or not manual_kern_balance.is_connected)
        and (not commissioning or preview_matches)
    )
    if st.button(
        "Start Calibration" if wet else "Run commissioning test",
        key="auto_start",
        type="primary",
        icon=":material/play_arrow:",
        disabled=not eligible,
    ):
        try:
            position, _, motor, steps = read_plan()
            session = create_session(
                name=KINDS[kind],
                operator=operator,
                syringe_id="Hamilton 81420 / P1",
                water_temperature_c=temperature,
                repetitions_per_point=repetitions,
                required_stable_readings=readings,
                stability_tolerance_mg=tolerance,
                measurement_timeout_s=timeout,
                leakage_validated=leakage,
                **asdict(motor),
            )
            worker.start(
                Request(
                    session,
                    kind,
                    steps,
                    water,
                    version=saved,
                    authorized=confirmed,
                    reference_verified=confirmed,
                    fixture_verified=confirmed,
                    expected_start=shown[1] if preview_matches else position,
                )
            )
        except UI_ERRORS as error:
            st.error(str(error))
        else:
            st.session_state["auto_reset_kind"] = kind
            st.session_state.pop("auto_preview", None)
            st.rerun()
    active = worker.active
    st.fragment(_render_monitor, run_every=0.6 if active else None)(active)


def _render_monitor(was_active: bool) -> None:
    run = worker.current
    if was_active and not worker.active:
        st.rerun()
    if run is None:
        return
    snapshot = run.snapshot()
    st.subheader("Run status", anchor=False)
    with st.grid(3, min_column_width=145, border=True):
        st.metric("State", snapshot["state"])
        st.metric("Repetition", snapshot["repetition"] or "—")
        mass = snapshot["mass"]
        st.metric("Latest stable mass (g)", f"{mass:.4f}" if mass is not None else "—")
    printer_label = "Virtual P1" if run.request.kind == "simulation" else "Klipper"
    st.caption(
        f"{printer_label} {'ready' if snapshot['printer_ready'] else 'idle or disconnected'} · "
        f"Balance {'connected' if snapshot['balance_connected'] else 'disconnected'}"
    )
    if snapshot["total"]:
        st.progress(
            snapshot["completed"] / snapshot["total"],
            text=f"{snapshot['completed']} of {snapshot['total']} trials saved or completed",
        )
    if snapshot["stopping"] and not snapshot["finished"]:
        st.caption("Software stop requested. A trial in motion may finish first.")
    if snapshot["state"] == "FAULT":
        st.error(snapshot["log"][-1])
    if worker.active:
        st.button(
            "Stop",
            key="auto_stop",
            on_click=run.control,
            args=("stop",),
            disabled=snapshot["stopping"],
        )
    with st.expander("Advanced activity log"):
        st.code("\n".join(snapshot["log"]), language="text", height=180)
    if rows := repository.trials(run.run_id):
        if snapshot["finished"] and snapshot["completed"]:
            latest = [row for row in rows if row["status"] == "completed"][-1]
            st.success(
                f"Measurement saved. Dispensed {latest['net_mass_mg']:.1f} mg "
                f"({latest['volume_ml']:.4f} mL)."
            )
        st.dataframe(
            pd.DataFrame(rows),
            column_config=number_columns(TRIAL_FORMATS),
            hide_index=True,
            alt="Recorded trials in the current run",
        )


def render_run_records() -> None:
    rows = repository.runs()
    if not rows:
        return
    st.subheader("Recorded runs")
    by_id = {row["run_id"]: row for row in rows}
    run_id = st.selectbox(
        "Run",
        list(by_id),
        key="auto_results",
        format_func=lambda key: (
            f"{KINDS.get(by_id[key]['kind'], 'Simulation')} · {by_id[key]['status']} · {key[:8]}"
        ),
    )
    run = by_id[run_id]
    settings = json.loads(run["settings"])
    simulated = run["kind"] == "simulation"
    source = (
        "Simulation"
        if simulated
        else (
            "Experimental · leakage validated"
            if run["leakage_validated"]
            else "Experimental · leakage unresolved"
        )
    )
    st.caption(
        f"{source} · Station revision {run['station_version'] or 'virtual'} · Run {run_id}"
    )
    if run["error"]:
        st.error(run["error"])
    if run["status"] in ("running", "fault") and not run["recovered_at"]:
        with st.form("recover_automation"):
            operator = st.text_input(
                "Inspecting operator", key="auto_recovery_operator"
            )
            checked = st.checkbox(
                "I inspected the interrupted operation. For live hardware I verified motion has stopped and checked the machine, syringe and fixtures."
            )
            if st.form_submit_button("Record inspection and recover"):
                try:
                    if not checked:
                        raise ValueError("Confirm the inspection first.")
                    worker.recover(run_id, operator)
                except UI_ERRORS as error:
                    st.error(str(error))
                else:
                    st.rerun()
    can_confirm = run["kind"] in ("dry_syringe", "wet_trial") or settings.get(
        "reached_work"
    )
    if run["status"] == "completed" and can_confirm and not run["confirmed_by"]:
        with st.form("confirm_commissioning"):
            reviewer = st.text_input(
                "Operator confirming physical outcome", key="auto_confirmation_operator"
            )
            passed = st.checkbox(
                "I supervised the run and verified the expected movement and clearances."
            )
            if st.form_submit_button("Confirm commissioning stage"):
                try:
                    if not passed:
                        raise ValueError("Confirm the observed physical outcome first.")
                    repository.confirm_commissioning(run_id, reviewer)
                except UI_ERRORS as error:
                    st.error(str(error))
                else:
                    st.rerun()
    if run["confirmed_by"]:
        st.caption(f"Commissioning outcome confirmed by {run['confirmed_by']}.")
    trial_rows = repository.trials(run_id)
    if trial_rows:
        frame = pd.DataFrame(trial_rows)
        st.dataframe(
            frame,
            column_config=number_columns(TRIAL_FORMATS),
            hide_index=True,
            alt="Recorded and interrupted trials for the selected run",
        )
        st.download_button(
            "Download trial records CSV",
            frame.to_csv(index=False),
            file_name=f"{run_id}_trials.csv",
            mime="text/csv",
            on_click="ignore",
        )
