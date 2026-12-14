from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict

import pandas as pd
import streamlit as st

from src import automation_storage as repository
from src import storage
from src.analysis import fit_volume_model, grouped_summary, model_to_dict
from src.automation import (
    LIVE_SYRINGE_RUNS,
    STATION_TESTS,
    Request,
    canonical_position,
    preview,
    station_test_plan,
    worker,
)
from src.calibration import create_session
from src.hardware_access import HardwareLease
from src.machine_control import homing_interlock, homing_worker
from src.machine_control_ui import render_machine_control
from src.moonraker import (
    SYRINGE_HOME_POSITION,
    Connection,
    MachineStatus,
    Moonraker,
    MoonrakerError,
    known_syringe_position,
    verify_configuration,
    verify_loaded_homing_reference,
    verify_preparation_limits,
    verify_syringe_configuration,
    verify_syringe_homing_setup,
    verify_syringe_position,
)
from src.plots import calibration_figure, repeatability_figure, residuals_figure
from src.stations import (
    P1_DISPENSING_REFERENCE,
    PREPARATION_DEFAULTS,
    PREPARATION_FIELDS,
    SETTING_LABELS,
    StationDraft,
    Stations,
    XYZRoute,
)
from src.syringe import stroke_for
from src.ui_format import format_xyz, number_columns
from src.volume import water_density_g_ml
from src.xyz_route import (
    outstanding_xyz_route,
    route_worker,
)

UI_ERRORS = (ValueError, MoonrakerError, OSError, sqlite3.Error)
KINDS = {
    "wet_trial": "Collect to dispense",
    "water_move": "Water station movement test",
    "balance_move": "Balance station movement test",
    "dry_syringe": "Dry syringe stroke",
    "repeated": "Repeated calibration",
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
    st.header("Station setup", anchor=False, divider="blue")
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

    render_machine_control(
        connection, saved.version if saved else None, cfg.get("travel_z"), saved
    )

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
                    data[field] = number(field, label, cfg.get(field))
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
        st.info("Finish or recover homing in Station setup before starting a move.")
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
                    "Save the station coordinates and travel limits in Station setup."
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
        st.info("Save the station coordinates and travel limits in Station setup.")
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


def render_calibration_runs() -> None:
    st.header("Calibration runs", anchor=False, divider="blue")
    saved = repository.current_stations()
    kind = st.segmented_control(
        "Calibration type",
        tuple(KINDS),
        default="wet_trial",
        required=True,
        format_func=KINDS.get,
        key="calibration_kind",
    )
    _, homing_attempt = homing_interlock()
    homing_blocks_start = homing_worker.active or homing_attempt is not None
    if homing_blocks_start:
        st.info("Finish or recover homing in Station setup before starting a run.")
    config = None
    if saved:
        if saved.firmware_key:
            config = saved.validated_stations()
        elif not saved.draft.validation_errors():
            config = Stations.from_dict(saved.draft.data)
    st.warning(
        "Use the physical emergency stop for an immediate stop. Software Stop waits for a verified checkpoint."
    )
    if saved and saved.firmware_key:
        st.caption(f"Station revision {saved.version} · {saved.connection.url}")
    else:
        st.info("Validate the calibration in Station setup before running it live.")
    loaded_ready = bool(saved and saved.firmware_key and saved.loaded_syringe_validated)
    if kind in LIVE_SYRINGE_RUNS and not loaded_ready:
        st.info(
            "Validate the loaded syringe stroke and dispensing reference in Station setup."
        )
    if saved and st.button(
        "Read Klipper status", key="auto_status", disabled=worker.active
    ):
        try:
            _status_caption(_status(saved.connection))
        except UI_ERRORS as error:
            st.error(str(error))
    if kind in ("wet_trial", "repeated"):
        st.caption(
            "Disconnect the balance on the Manual tab before automated weighing."
        )
    if kind == "wet_trial" and saved:
        geometry = saved.draft.data
        route = []
        for key, label in (("source", "Collect"), ("balance", "Dispense")):
            station = geometry.get(key) or {}
            xyz = tuple(station.get(axis) for axis in ("x", "y", "work_z"))
            if all(value is not None for value in xyz):
                route.append(f"{label} at {format_xyz(xyz)} mm")
        if route:
            st.caption(" → ".join(route))
    if config is not None and kind not in STATION_TESTS:
        with st.expander("Syringe timing"), st.grid(4, min_column_width=140):
            for tag in (
                "aspiration_speed",
                "dispensing_speed",
                "aspiration_settle",
                "dispensing_settle",
            ):
                value = SETTING_FORMATS.get(tag, "%.2f") % getattr(config, tag)
                st.caption(f"{SETTING_LABELS[tag]} · {value}")

    if reset_kind := st.session_state.pop("auto_reset_kind", None):
        for field in ("arm", "reference", "fixture", "loaded_home_path"):
            st.session_state[f"auto_{field}_{reset_kind}"] = False
    wet = kind in ("wet_trial", "repeated")
    transfer_steps = None
    if kind == "wet_trial":
        transfer_steps = st.number_input(
            "Transfer stroke (microsteps)",
            min_value=1,
            value=None,
            step=1,
            key="auto_transfer_steps",
            help="Enter one stroke within the verified syringe limits.",
        )
    steps_text = (
        st.text_input(
            "Stroke settings (microsteps)",
            key=f"auto_steps_{kind}",
            help="Separate different settings with commas.",
        )
        if kind not in STATION_TESTS and kind != "wet_trial"
        else ""
    )
    repetitions = 1
    with st.grid(3, min_column_width=150):
        if kind == "repeated":
            repetitions = st.number_input(
                "Repetitions per point",
                1,
                100,
                1,
                step=1,
                key=f"auto_reps_{kind}",
            )
        temperature = st.number_input(
            "Water temperature (°C)",
            0.0,
            40.0,
            20.0,
            step=0.5,
            format="%.1f",
            disabled=not wet,
            key="auto_temperature",
        )
        water = st.number_input(
            "Usable source water (g)",
            min_value=0.0,
            value=0.0,
            step=0.1,
            format="%.4f",
            disabled=not wet,
            key=f"auto_source_{kind}",
            help="Enter usable water above the minimum immersion level at the validated aspiration height.",
        )
    if wet:
        with st.expander("Balance stability"), st.grid(3, min_column_width=140):
            readings = st.number_input(
                "Required stable readings", 2, 50, 5, key="auto_readings"
            )
            tolerance = st.number_input(
                "Stability tolerance (mg)", 0.01, 50.0, 0.5, key="auto_tolerance"
            )
            timeout = st.number_input(
                "Stable reading timeout (s)", 1.0, 300.0, 30.0, key="auto_timeout"
            )
    else:
        readings, tolerance, timeout = 5, 0.5, 30.0

    operator = st.text_input("Supervising operator", key="auto_operator")
    leakage = st.checkbox("Syringe leak repair verified", key="auto_leakage")
    if not leakage:
        st.warning(
            "Measurements stay experimental until the syringe leak repair is verified."
        )
    home_syringe = (
        kind in LIVE_SYRINGE_RUNS
        and loaded_ready
        and config is not None
        and config.controller_reference == SYRINGE_HOME_POSITION
        and st.checkbox(
            "Home syringe at start",
            key=f"auto_home_syringe_{kind}",
            help="Uses HOME_SYRINGE when its 1.0 mm retract position matches the independently validated dispensing reference.",
        )
    )
    loaded_home_path = home_syringe and st.checkbox(
        "I verified the complete switch-seeking and retract path with the syringe attached.",
        key=f"auto_loaded_home_path_{kind}",
    )
    reference = st.checkbox(
        "I independently verified the syringe dispensing reference for this setup.",
        key=f"auto_reference_{kind}",
    )
    fixture = st.checkbox(
        "I checked toolhead and syringe clearance, water level and load where applicable, and have exclusive control.",
        key=f"auto_fixture_{kind}",
    )
    armed = st.checkbox("Authorize live motion", key=f"auto_arm_{kind}")

    steps = ()
    invalid_steps = False
    if kind == "wet_trial":
        steps = (transfer_steps,) if transfer_steps is not None else ()
        invalid_steps = not steps
    elif kind not in STATION_TESTS:
        try:
            steps = tuple(int(value.strip()) for value in steps_text.split(","))
            if any(step <= 0 for step in steps) or len(steps) != len(set(steps)):
                raise ValueError
        except ValueError:
            st.caption("Enter different positive whole numbers of microsteps.")
            invalid_steps = True
    signature = (
        kind,
        saved.version if saved else None,
        steps,
        repetitions,
        config,
        home_syringe,
    )

    def read_plan(*, show_status: bool = False):
        if saved is None or config is None:
            raise ValueError("Configure the stations before previewing movement.")
        status = _status(saved.connection)
        motor = verify_configuration(config, status)
        if home_syringe:
            verify_syringe_homing_setup(status)
            verify_loaded_homing_reference(config)
        if saved.firmware_key and status.firmware_key != saved.firmware_key:
            raise ValueError("Klipper configuration changed. Revalidate stations.")
        if (
            kind in LIVE_SYRINGE_RUNS
            and saved.syringe_preparation_validated
            and not home_syringe
            and known_syringe_position(saved.connection, status)
            != config.controller_reference
        ):
            raise MoonrakerError(
                "Move the homed syringe to its dispensing reference in Station setup."
            )
        position = status.xyz
        if show_status:
            _status_caption(status)
        if kind in ("dry_syringe", "wet_trial", "repeated") and (
            canonical_position(config, position)[2] != config.travel_z
        ):
            raise ValueError(
                "Place the toolhead at the validated travel height before this stage."
            )
        if kind in STATION_TESTS:
            paths = {KINDS[kind]: station_test_plan(config, position, kind)[:1]}
        elif kind == "dry_syringe":
            paths = {}
        else:
            paths = preview(config, position)
        for step in steps:
            stroke_for(config, step)
        return position, paths, motor

    shown = st.session_state.get("auto_preview")
    if st.button(
        "Preview movement",
        key="auto_preview_button",
        disabled=config is None or invalid_steps or worker.active,
    ):
        st.session_state.pop("auto_preview", None)
        shown = None
        try:
            position, paths, _ = read_plan(show_status=True)
            shown = st.session_state["auto_preview"] = (signature, position, paths)
        except UI_ERRORS as error:
            st.error(str(error))
    preview_matches = shown is not None and shown[0] == signature
    if preview_matches and config is not None:
        _render_preview(config, shown[2], steps, shown[1])
    eligible = (
        not worker.active
        and not homing_blocks_start
        and not route_worker.active
        and outstanding_xyz_route() is None
        and not invalid_steps
        and saved is not None
        and saved.firmware_key
        and armed
        and reference
        and (kind not in LIVE_SYRINGE_RUNS or loaded_ready)
        and (not home_syringe or loaded_home_path)
        and fixture
        and operator.strip()
        and (kind == "wet_trial" or preview_matches)
    )
    if st.button(
        KINDS[kind]
        if kind == "wet_trial"
        else ("Start calibration" if wet else "Run movement test"),
        key="auto_start",
        type="primary",
        icon=":material/play_arrow:",
        disabled=not eligible,
    ):
        try:
            current_position, _, motor = read_plan()
            if preview_matches:
                expected_start = shown[1]
            else:
                expected_start = current_position
            session = create_session(
                name=f"Automated calibration · {KINDS[kind]}",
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
                    authorized=armed,
                    reference_verified=reference,
                    home_syringe=home_syringe,
                    loaded_home_path_verified=loaded_home_path,
                    fixture_verified=fixture,
                    expected_start=expected_start,
                )
            )
        except UI_ERRORS as error:
            st.error(str(error))
        else:
            st.session_state["auto_reset_kind"] = kind
            st.session_state.pop("auto_preview", None)
            st.rerun()

    active = worker.active
    _monitor = st.fragment(_render_monitor, run_every=0.6 if active else None)
    _monitor(active)
    if not active:
        _render_results()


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
    if snapshot["pausing"] and not snapshot["finished"]:
        st.caption(
            "Pause requested. The worker will wait at the next verified checkpoint."
        )
    if snapshot["stopping"] and not snapshot["finished"]:
        st.caption("Software stop requested. A trial in motion may finish first.")
    if snapshot["state"] == "FAULT":
        st.error(snapshot["log"][-1])
    with st.container(horizontal=True):
        can_pause = run.request.kind in ("simulation", "wet_trial", "repeated")
        st.button(
            "Pause",
            key="auto_pause",
            on_click=run.control,
            args=("pause",),
            disabled=not worker.active
            or not can_pause
            or snapshot["pausing"]
            or snapshot["stopping"],
        )
        st.button(
            "Resume",
            key="auto_resume",
            on_click=run.control,
            args=("resume",),
            disabled=not worker.active
            or not snapshot["pausing"]
            or snapshot["stopping"],
        )
        st.button(
            "Software stop",
            key="auto_stop",
            on_click=run.control,
            args=("stop",),
            disabled=not worker.active or snapshot["stopping"],
        )
    st.subheader("Activity log")
    st.code("\n".join(snapshot["log"]), language="text", height=180)
    if was_active and (rows := repository.trials(run.run_id)):
        st.dataframe(
            pd.DataFrame(rows),
            column_config=number_columns(TRIAL_FORMATS),
            hide_index=True,
            alt="Recorded trials in the current run",
        )


def _render_results() -> None:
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
    records = storage.load_records(run["session_id"])
    valid_points = {
        record["commanded_microsteps"] for record in records if record["included"]
    }
    if len(valid_points) < 2:
        if trial_rows:
            st.info(
                "Calibration curves require valid measurements at two distinct movement sizes."
            )
        return
    try:
        model = fit_volume_model(records)
    except ValueError as error:
        st.info(str(error))
        return
    density = water_density_g_ml(run["water_temperature_c"]) * 1000
    fit = model_to_dict(model)
    st.subheader("Calibration curves")
    st.text(
        f"Mass (mg) = {model.slope * density:.8g} × microsteps {model.intercept * density:+.1f}"
    )
    st.text(f"Volume (mL) = {model.slope:.8g} × microsteps {model.intercept:+.4f}")
    st.plotly_chart(
        calibration_figure(records, model, "mass"),
        alt="Mass versus microsteps with mean and standard deviation",
    )
    st.plotly_chart(
        calibration_figure(records, model, "volume"),
        alt="Water volume versus microsteps with mean and standard deviation",
    )
    st.plotly_chart(
        residuals_figure(records, model), alt="Volume residuals by commanded microsteps"
    )
    st.plotly_chart(
        repeatability_figure(records),
        alt="Volume repeatability by commanded microsteps",
    )
    st.dataframe(
        grouped_summary(records),
        column_config=number_columns(
            {
                "commanded_microsteps": "%d",
                "mean_mass_mg": "%.1f",
                "standard_deviation_mass_mg": "%.1f",
                "mean_volume_ml": "%.4f",
                "standard_deviation_volume_ml": "%.4f",
            }
        ),
        hide_index=True,
        alt="Mean, standard deviation and repetition count at each movement",
    )
    fit.update(
        run_id=run_id,
        station_version=run["station_version"],
        leakage_validated=run["leakage_validated"],
        approval_status="unapproved",
        mass_slope_mg_per_microstep=model.slope * density,
        mass_intercept_mg=model.intercept * density,
    )
    st.download_button(
        "Download provisional coefficients",
        json.dumps(fit, indent=2, allow_nan=False),
        file_name=f"{run_id}_provisional_model.json",
        mime="application/json",
        on_click="ignore",
    )
    if st.button("Save provisional model to session", key="auto_save_model"):
        try:
            storage.save_model(
                run["session_id"],
                [record["measurement_id"] for record in records if record["included"]],
            )
        except UI_ERRORS as error:
            st.error(str(error))
        else:
            st.success("Model saved. Its review and export are available in History.")
