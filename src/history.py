from __future__ import annotations

import json
import sqlite3
from dataclasses import fields
from typing import Any

import pandas as pd
import streamlit as st
from plotly import graph_objects as go

from src import storage
from src.analysis import CalibrationModel, fit_volume_model, grouped_summary
from src.calibration import CalibrationSession
from src.plots import calibration_figure, repeatability_figure, residuals_figure
from src.ui_format import MOVEMENT_FORMATS, number_columns


def session_label(session: CalibrationSession) -> str:
    created = session.created_at.replace("T", " ")[:19]
    mode = (
        "experimental, leakage unresolved"
        if session.leakage_validated is False
        else session.mode
    )
    return f"{session.name} · {mode} · {session.status} · {created} UTC"


def record_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame.from_records(records).rename(
        columns={
            "session_id": "Session ID",
            "measurement_id": "Measurement ID",
            "timestamp": "Timestamp",
            "initial_timestamp": "Initial timestamp",
            "final_timestamp": "Final timestamp",
            "calibration_point": "Calibration point",
            "repetition": "Repetition",
            "commanded_movement": "Commanded movement",
            "movement_unit": "Movement unit",
            "commanded_full_steps": "Commanded full steps (nominal)",
            "commanded_microsteps": "Commanded microsteps (nominal)",
            "nominal_motor_revolutions": "Motor revolutions (nominal)",
            "nominal_linear_displacement_mm": "Linear displacement (mm, nominal)",
            "motor_full_steps_per_rotation": "Motor full steps per rotation",
            "motor_microsteps_per_full_step": "Motor microsteps per full step",
            "motor_rotation_distance_mm": "Motor rotation distance (mm)",
            "initial_mass_g": "Initial mass (g)",
            "final_mass_g": "Final mass (g)",
            "net_water_mass_mg": "Net water mass (mg)",
            "water_temperature_c": "Water temperature (°C)",
            "water_density_g_ml": "Water density (g/mL)",
            "calculated_volume_ml": "Calculated volume (mL)",
            "calculated_volume_ul": "Calculated volume (µL)",
            "stable": "Stable",
            "simulated": "Simulated",
            "included": "Included",
            "exclusion_reason": "Exclusion reason",
            "measurement_status": "Measurement status",
            "initial_stable_readings_g": "Initial stable readings (g)",
            "final_stable_readings_g": "Final stable readings (g)",
            "notes": "Notes",
        }
    )


def measurement_point_label(record: dict[str, Any]) -> str:
    unit = record["movement_unit"]
    movement = record["commanded_movement"]
    label = record["calibration_point"]
    if unit in MOVEMENT_FORMATS and label == f"{movement:g} {unit}":
        return f"{MOVEMENT_FORMATS[unit] % movement} {unit}"
    return label


def render_measurement_table(records: list[dict[str, Any]], *, alt: str) -> None:
    frame = record_dataframe(records)
    frame["Calibration point"] = [measurement_point_label(record) for record in records]
    for column in ("Initial stable readings (g)", "Final stable readings (g)"):
        frame[column] = frame[column].map(
            lambda readings: [f"{mass:.4f}" for mass in readings]
        )
    # This column mixes units, so its display precision must be set per row.
    display = frame.style
    for unit, display_format in MOVEMENT_FORMATS.items():
        rows = frame.index[frame["Movement unit"] == unit]
        display.format(display_format, subset=(rows, ["Commanded movement"]))
    st.dataframe(
        display,
        column_config=number_columns(
            {
                "Linear displacement (mm, nominal)": "%.3f",
                "Motor rotation distance (mm)": "%.3f",
                "Commanded full steps (nominal)": "%g",
                "Commanded microsteps (nominal)": "%g",
                "Initial mass (g)": "%.4f",
                "Final mass (g)": "%.4f",
                "Net water mass (mg)": "%.1f",
                "Water temperature (°C)": "%.1f",
                "Calculated volume (mL)": "%.4f",
                "Calculated volume (µL)": "%.1f",
            }
        ),
        hide_index=True,
        alt=alt,
    )


def download_json(label: str, value: dict[str, Any], filename: str, key: str) -> None:
    st.download_button(
        label,
        json.dumps(value, indent=2, allow_nan=False).encode("utf-8"),
        file_name=filename,
        mime="application/json",
        key=key,
        on_click="ignore",
    )


def download_csvs(
    session_id: str, records: list[dict[str, Any]], *, prefix: str
) -> None:
    raw_col, grouped_col = st.columns(2)
    raw_col.download_button(
        "Download raw measurement CSV",
        data=record_dataframe(records).to_csv(index=False).encode("utf-8"),
        file_name=f"{session_id}_measurements.csv",
        mime="text/csv",
        key=f"{prefix}_raw_csv",
        on_click="ignore",
    )
    if any(record["included"] for record in records):
        grouped_col.download_button(
            "Download grouped summary CSV",
            data=grouped_summary(records).to_csv(index=False).encode("utf-8"),
            file_name=f"{session_id}_summary.csv",
            mime="text/csv",
            key=f"{prefix}_grouped_csv",
            on_click="ignore",
        )


def _review_controls(session: CalibrationSession, model: dict[str, Any]) -> None:
    if session.leakage_validated is False:
        st.info(
            "Leakage was unresolved for this session. Its models remain experimental."
        )
        return
    if (
        session.status != "completed"
        or session.mode != "real"
        or session.balance_profile == "legacy_unverified"
        or model["approval_status"] != "unapproved"
    ):
        return
    needs_validation = model["validation_status"] == "pending"
    with st.form(f"review_{model['model_id']}"):
        if needs_validation:
            st.caption(
                "Record validation after evaluating this version against experimental data."
            )
        reviewer = st.text_input("Reviewer")
        label = (
            "Record experimental validation"
            if needs_validation
            else "Approve as production model"
        )
        if st.form_submit_button(label):
            try:
                storage.review_model(
                    model["model_id"], reviewer, approve=not needs_validation
                )
            except (OSError, sqlite3.Error, ValueError) as error:
                st.error(str(error))
            else:
                st.rerun()


def _historical_graphs(
    records: list[dict[str, Any]],
    saved_model: dict[str, Any] | None,
) -> None:
    if saved_model is None:
        try:
            model = fit_volume_model(records)
        except ValueError as error:
            st.info(str(error))
            return
    else:
        source_ids = set(saved_model["source_measurement_ids"])
        if not source_ids:
            st.info("The imported model has no recorded source measurement IDs.")
            return
        records = [
            dict(record, included=True)
            for record in records
            if record["measurement_id"] in source_ids
        ]
        model = CalibrationModel(
            **{
                field.name: saved_model[field.name]
                for field in fields(CalibrationModel)
            }
        )

    plots = (
        (
            "Volume calibration",
            calibration_figure(records, model, "volume"),
            "Historical volumes and fitted calibration across nominal microsteps",
        ),
        (
            "Mass calibration",
            calibration_figure(records, model, "mass"),
            "Historical dispensed water masses across nominal microsteps",
        ),
        (
            "Residuals",
            residuals_figure(records, model),
            "Historical measured volume minus fitted volume across nominal microsteps",
        ),
        (
            "Repeatability",
            repeatability_figure(records),
            "Historical replicate volume distributions for each nominal movement",
        ),
    )
    columns = st.columns(2)
    for index, (label, figure, alt) in enumerate(plots):
        with columns[index % 2]:
            st.plotly_chart(figure, alt=alt, key=f"history_plot_{index}")
            model_ref = saved_model["model_id"] if saved_model else "current"
            name = label.lower().replace(" ", "_")
            st.download_button(
                f"Download {label.lower()} plot",
                figure.to_html,
                file_name=f"{model.session_id}_{model_ref}_{name}.html",
                mime="text/html",
                key=f"history_graph_download_{index}",
                on_click="ignore",
            )


def _compare_sessions(
    reference: CalibrationSession, sessions: list[CalibrationSession]
) -> None:
    st.subheader("Compare calibration curves")
    options = {
        session.session_id: session for session in sessions if session != reference
    }
    compare_id = st.selectbox(
        "Compare with session",
        list(options),
        index=None,
        key="compare_history_session",
        format_func=lambda session_id: session_label(options[session_id]),
    )
    if compare_id is None:
        return
    comparison = options[compare_id]
    if (
        reference.mode != comparison.mode
        or reference.balance_profile == "legacy_unverified"
        or comparison.balance_profile == "legacy_unverified"
        or storage.hardware_configuration(reference)
        != storage.hardware_configuration(comparison)
        or reference.leakage_validated != comparison.leakage_validated
        or storage.automation_context(reference.session_id)
        != storage.automation_context(comparison.session_id)
    ):
        st.warning(
            "These sessions have different or unverified hardware or measurement sources."
        )
        return

    figure = go.Figure()
    coefficients = []
    summaries = []
    for session, color in zip(
        (reference, comparison), ("#2563eb", "#ad4515"), strict=True
    ):
        records = storage.load_records(session.session_id)
        try:
            model = fit_volume_model(records)
        except ValueError as error:
            st.info(f"{session.name}. {error}")
            return
        label = session_label(session)
        summary = grouped_summary(records)
        summaries.append(summary.assign(session=label))
        coefficients.append(
            {
                "Session": label,
                "Water temperature (°C)": session.water_temperature_c,
                "Slope (mL/microstep)": model.slope,
                "Intercept (mL)": model.intercept,
                "R²": model.r_squared,
                "RMSE (mL)": model.rmse,
            }
        )
        bounds = [model.minimum_microsteps, model.maximum_microsteps]
        figure.add_scatter(
            x=bounds,
            y=[model.slope * x + model.intercept for x in bounds],
            mode="lines",
            name=label,
            line={"color": color},
            legendgroup=session.session_id,
        )
        figure.add_scatter(
            x=summary["commanded_microsteps"],
            y=summary["mean_volume_ml"],
            mode="markers",
            marker={"color": color},
            name=f"{label} mean ± SD",
            legendgroup=session.session_id,
            showlegend=False,
            error_y={"array": summary["standard_deviation_volume_ml"], "visible": True},
        )
    st.caption(
        "Fits use the currently included measurements in each session. Points show mean ± SD."
    )
    figure.update_layout(
        xaxis_title="Nominal commanded microsteps",
        yaxis_title="Calculated water volume (mL)",
        legend={"orientation": "h"},
    )
    figure.update_xaxes(tickformat=".6~f", hoverformat=".6~f")
    figure.update_yaxes(tickformat=".4f", hoverformat=".4f")
    st.plotly_chart(
        figure, alt="Comparison of volume calibration fits and replicate dispersion"
    )
    st.download_button(
        "Download comparison plot",
        figure.to_html,
        file_name=f"{reference.session_id}_{comparison.session_id}_comparison.html",
        mime="text/html",
        key="download_comparison_plot",
        on_click="ignore",
    )
    st.dataframe(
        pd.DataFrame(coefficients),
        column_config=number_columns(
            {
                "Water temperature (°C)": "%.1f",
                "Intercept (mL)": "%.4f",
                "RMSE (mL)": "%.4f",
            }
        ),
        hide_index=True,
        alt="Regression coefficients by session",
    )
    repeatability = pd.concat(summaries, ignore_index=True).rename(
        columns={
            "session": "Session",
            "commanded_microsteps": "Nominal microsteps",
            "measurement_count": "Repetitions",
            "mean_volume_ml": "Mean volume (mL)",
            "standard_deviation_volume_ml": "Volume SD (mL)",
        }
    )
    st.dataframe(
        repeatability[
            [
                "Session",
                "Nominal microsteps",
                "Repetitions",
                "Mean volume (mL)",
                "Volume SD (mL)",
            ]
        ],
        column_config=number_columns(
            {
                "Nominal microsteps": "%g",
                "Mean volume (mL)": "%.4f",
                "Volume SD (mL)": "%.4f",
            }
        ),
        hide_index=True,
        alt="Repetition count and volume standard deviation by movement and session",
    )


def render_history(sessions: list[CalibrationSession]) -> None:
    st.header("History", anchor=False, divider="violet")
    if not sessions:
        st.info("No calibration sessions yet.")
        return
    with st.expander("Database backup"):
        st.download_button(
            "Download SQLite backup",
            storage.backup_database,
            file_name="calibration_backup.db",
            mime="application/vnd.sqlite3",
            key="download_database_backup",
            on_click="ignore",
        )
    by_id = {session.session_id: session for session in sessions}
    approved = storage.approved_model()
    if approved is None:
        st.caption("No production model approved.")
    else:
        approved_session = by_id.get(approved["session_id"]) or storage.load_session(
            approved["session_id"]
        )
        st.success(
            f"Approved production model {approved['model_id'][:8]} · "
            f"{approved_session.name} · Syringe {approved_session.syringe_id} · "
            f"Approved by {approved['approved_by']}"
        )
        download_json(
            "Download approved model JSON",
            approved,
            f"{approved['model_id']}_approved.json",
            "download_approved_model",
        )

    selected_id = st.selectbox(
        "Session",
        list(by_id),
        key="history_session",
        format_func=lambda session_id: session_label(by_id[session_id]),
    )
    session = by_id[selected_id]
    config = storage.hardware_configuration(session)
    st.caption(
        f"Syringe {session.syringe_id} · Operator {session.operator or 'unrecorded'} · "
        f"{session.water_temperature_c:.1f} °C · {config['balance']} · "
        f"{session.full_steps_per_rotation} full steps/revolution · "
        f"{session.microsteps} microsteps/full step · {session.rotation_distance_mm:.3f} mm/revolution"
    )
    if session.notes:
        st.text(session.notes)
    records = storage.load_records(selected_id)
    if records:
        render_measurement_table(
            records,
            alt="Historical calibration measurements, including exclusions and their reasons",
        )
        with st.expander("Download measurements"):
            download_csvs(selected_id, records, prefix="history")
    else:
        st.info("This session has no recorded measurements.")
    models = {model["model_id"]: model for model in storage.list_models(selected_id)}
    selected_model_id = st.selectbox(
        "Curve to display",
        [None, *models],
        key=f"history_model_{selected_id}",
        format_func=lambda model_id: (
            f"{models[model_id]['created_at']} · {model_id[:8]} · "
            f"{models[model_id]['validation_status']} / {models[model_id]['approval_status']}"
            if model_id
            else "Current included measurements"
        ),
    )
    model = models.get(selected_model_id)
    if model is not None:
        r_squared = model["r_squared"]
        r_squared_label = f"{r_squared:.6g}" if r_squared is not None else "unavailable"
        st.caption(
            f"Slope {model['slope']:.8g} mL/microstep · Intercept {model['intercept']:.4f} mL · "
            f"R² {r_squared_label} · RMSE {model['rmse']:.4f} mL"
        )
        download_json(
            "Download saved model JSON",
            model,
            f"{selected_model_id}_model.json",
            "download_historical_model",
        )
        _review_controls(session, model)
    if records or model is not None:
        _historical_graphs(records, model)
    _compare_sessions(session, sessions)
