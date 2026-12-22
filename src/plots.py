from __future__ import annotations

from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go

from src.analysis import CalibrationModel, grouped_summary, included_frame

CalibrationMetric = Literal["mass", "volume"]


def calibration_figure(
    records: list[dict[str, Any]],
    model: CalibrationModel,
    metric: CalibrationMetric,
    *,
    mm_per_microstep: float | None = None,
) -> go.Figure:
    grouped = grouped_summary(records)
    included = included_frame(records)

    if metric == "mass":
        y_column = "net_water_mass_mg"
        mean_column = "mean_mass_mg"
        deviation_column = "standard_deviation_mass_mg"
        y_title = "Measured water mass (mg)"
        y_format = ".1f"
        alt = "Measured dispensed water mass by commanded syringe microsteps"
    else:
        y_column = "calculated_volume_ml"
        mean_column = "mean_volume_ml"
        deviation_column = "standard_deviation_volume_ml"
        y_title = "Calculated water volume (mL)"
        y_format = ".4f"
        alt = "Calculated dispensed water volume by commanded syringe microsteps"

    x_values = included["commanded_microsteps"].astype(float).to_numpy()
    y_values = included[y_column].astype(float).to_numpy()
    if metric == "mass":
        slope, intercept = np.polyfit(x_values, y_values, 1)
    else:
        slope, intercept = model.slope, model.intercept
    line_x = np.linspace(float(x_values.min()), float(x_values.max()), 100)
    scale = mm_per_microstep or 1.0
    x_label = (
        "Plunger displacement (mm)" if mm_per_microstep else "Commanded microsteps"
    )

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=x_values * scale,
            y=y_values,
            mode="markers",
            name="Individual measurements",
            marker={"size": 8, "opacity": 0.65},
            text=included["repetition"].astype(str),
            hovertemplate=(
                f"{x_label}: %{{x:.6~f}}<br>"
                f"{y_title}: %{{y:{y_format}}}<br>"
                "Repetition: %{text}<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=grouped["commanded_microsteps"] * scale,
            y=grouped[mean_column],
            mode="markers",
            name="Mean ± SD",
            marker={"size": 12, "symbol": "diamond"},
            customdata=grouped[deviation_column],
            hovertemplate=(
                f"{x_label}: %{{x:.6~f}}<br>"
                f"Mean: %{{y:{y_format}}}<br>SD: %{{customdata:{y_format}}}<extra></extra>"
            ),
            error_y={
                "type": "data",
                "array": grouped[deviation_column],
                "visible": True,
            },
        )
    )
    figure.add_trace(
        go.Scatter(
            x=line_x * scale,
            y=slope * line_x + intercept,
            mode="lines",
            name="Linear fit",
            line={"dash": "dash"},
            hovertemplate=(
                f"{x_label}: %{{x:.6~f}}<br>"
                f"Fitted {y_title.lower()}: %{{y:{y_format}}}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        xaxis_title=x_label,
        yaxis_title=y_title,
        hovermode="closest",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        margin={"t": 40, "b": 50},
    )
    figure.update_xaxes(rangemode="tozero", tickformat=".6~f")
    figure.update_yaxes(rangemode="tozero", tickformat=y_format)
    figure.layout.meta = {"alt": alt, "model_r_squared": model.r_squared}
    return figure


def residuals_figure(
    records: list[dict[str, Any]], model: CalibrationModel
) -> go.Figure:
    included = included_frame(records)
    x_values = included["commanded_microsteps"].astype(float)
    actual = included["calculated_volume_ml"].astype(float)
    predicted = model.slope * x_values + model.intercept
    residuals = actual - predicted

    figure = go.Figure(
        go.Scatter(
            x=x_values,
            y=residuals,
            mode="markers",
            name="Residual",
            hovertemplate=(
                "Commanded microsteps: %{x:.6~f}<br>"
                "Residual volume: %{y:.4f} mL<extra></extra>"
            ),
        )
    )
    figure.add_hline(y=0, line_dash="dash", line_color="gray")
    figure.update_layout(
        xaxis_title="Commanded motor microsteps (nominal)",
        yaxis_title="Residual volume (mL)",
        margin={"t": 20, "b": 50},
    )
    figure.update_xaxes(tickformat=".6~f")
    figure.update_yaxes(tickformat=".4f")
    return figure


def repeatability_figure(records: list[dict[str, Any]]) -> go.Figure:
    included = included_frame(records)
    figure = go.Figure()
    ticks = {}
    for point, group in included.groupby("commanded_microsteps", sort=True):
        category = str(point)
        label = f"{point:.6f}".rstrip("0").rstrip(".")
        ticks[category] = label
        figure.add_trace(
            go.Box(
                x=[category] * len(group),
                y=group["calculated_volume_ml"].astype(float),
                name=f"{label} microsteps",
                boxpoints="all",
                jitter=0.25,
                pointpos=0,
                showlegend=False,
            )
        )
    figure.update_layout(
        xaxis_title="Commanded motor microsteps (nominal)",
        yaxis_title="Calculated water volume (mL)",
        margin={"t": 20, "b": 50},
    )
    figure.update_xaxes(tickvals=list(ticks), ticktext=list(ticks.values()))
    figure.update_yaxes(tickformat=".4f", hoverformat=".4f")
    return figure
