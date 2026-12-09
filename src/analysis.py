from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from statistics import correlation, linear_regression
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CalibrationModel:
    session_id: str
    slope: float
    intercept: float
    r_squared: float
    rmse: float
    valid_measurements: int
    excluded_measurements: int
    minimum_microsteps: float
    maximum_microsteps: float
    minimum_volume_ml: float
    maximum_volume_ml: float
    calibration_temperature_c: float
    hardware_configuration: dict[str, object]
    fit_timestamp: str
    simulated: bool
    provisional: bool = True
    x_unit: str = "commanded microsteps"
    y_unit: str = "calculated water volume (mL)"


@dataclass(frozen=True)
class DescriptiveStatistics:
    valid_measurements: int
    excluded_measurements: int
    mean_mass_mg: float
    standard_deviation_mass_mg: float
    coefficient_of_variation_mass_percent: float | None
    mean_volume_ml: float
    standard_deviation_volume_ml: float
    coefficient_of_variation_volume_percent: float | None


def _records_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        raise ValueError("There are no calibration measurements to analyze.")
    frame = pd.DataFrame.from_records(records)
    if "simulated" not in frame or frame["simulated"].nunique(dropna=False) != 1:
        raise ValueError("Real and simulated measurements cannot be analyzed together.")
    if "session_id" in frame and frame["session_id"].nunique(dropna=False) != 1:
        raise ValueError("Analyze one calibration session at a time.")
    return frame


def included_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    frame = _records_frame(records)
    if "included" not in frame:
        raise ValueError("Measurement data is missing inclusion status.")
    return frame.loc[frame["included"].astype(bool)].copy()


def descriptive_statistics(records: list[dict[str, Any]]) -> DescriptiveStatistics:
    frame = _records_frame(records)
    included = frame.loc[frame["included"].astype(bool)]
    if included.empty:
        raise ValueError("There are no included measurements to summarize.")

    mass = included["net_water_mass_mg"].astype(float)
    volume = included["calculated_volume_ml"].astype(float)
    mean_mass = float(mass.mean())
    mean_volume = float(volume.mean())
    mass_std = float(mass.std(ddof=1)) if len(mass) > 1 else 0.0
    volume_std = float(volume.std(ddof=1)) if len(volume) > 1 else 0.0

    return DescriptiveStatistics(
        valid_measurements=len(included),
        excluded_measurements=len(frame) - len(included),
        mean_mass_mg=mean_mass,
        standard_deviation_mass_mg=mass_std,
        coefficient_of_variation_mass_percent=(
            mass_std / abs(mean_mass) * 100 if mean_mass != 0 else None
        ),
        mean_volume_ml=mean_volume,
        standard_deviation_volume_ml=volume_std,
        coefficient_of_variation_volume_percent=(
            volume_std / abs(mean_volume) * 100 if mean_volume != 0 else None
        ),
    )


def grouped_summary(records: list[dict[str, Any]]) -> pd.DataFrame:
    included = included_frame(records)
    if included.empty:
        raise ValueError("There are no included measurements to group.")

    grouped = (
        included.groupby("commanded_microsteps", as_index=False)
        .agg(
            measurement_count=("measurement_id", "count"),
            mean_mass_mg=("net_water_mass_mg", "mean"),
            standard_deviation_mass_mg=("net_water_mass_mg", "std"),
            mean_volume_ml=("calculated_volume_ml", "mean"),
            standard_deviation_volume_ml=("calculated_volume_ml", "std"),
        )
        .sort_values("commanded_microsteps")
    )
    deviation_columns = [
        "standard_deviation_mass_mg",
        "standard_deviation_volume_ml",
    ]
    grouped[deviation_columns] = grouped[deviation_columns].fillna(0.0)
    return grouped


def fit_volume_model(records: list[dict[str, Any]]) -> CalibrationModel:
    frame = included_frame(records)
    if frame.empty:
        raise ValueError("There are no included measurements to fit.")

    x = frame["commanded_microsteps"].astype(float).to_numpy()
    y = frame["calculated_volume_ml"].astype(float).to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Calibration data contains non-finite values.")
    if np.unique(x).size < 2:
        raise ValueError("At least two distinct movement points are required.")
    if np.unique(y).size < 2:
        raise ValueError("Calculated volume must vary across measurements to fit a calibration.")

    fit = linear_regression(x.tolist(), y.tolist())
    predicted = fit.slope * x + fit.intercept
    rmse = float(np.sqrt(np.mean(np.square(y - predicted))))
    included = frame
    full_frame = _records_frame(records)
    if included["water_temperature_c"].nunique() != 1:
        raise ValueError("A calibration model requires one water temperature.")
    configuration_columns = [
        "motor_full_steps_per_rotation",
        "motor_microsteps_per_full_step",
        "motor_rotation_distance_mm",
    ]
    if any(included[column].nunique() != 1 for column in configuration_columns):
        raise ValueError("A calibration model requires one motor configuration.")

    return CalibrationModel(
        session_id=str(included["session_id"].iloc[0]),
        slope=float(fit.slope),
        intercept=float(fit.intercept),
        r_squared=min(correlation(x.tolist(), y.tolist()) ** 2, 1.0),
        rmse=rmse,
        valid_measurements=len(included),
        excluded_measurements=int((~full_frame["included"].astype(bool)).sum()),
        minimum_microsteps=float(x.min()),
        maximum_microsteps=float(x.max()),
        minimum_volume_ml=float(y.min()),
        maximum_volume_ml=float(y.max()),
        calibration_temperature_c=float(included["water_temperature_c"].iloc[0]),
        hardware_configuration={
            "full_steps_per_rotation": int(
                included["motor_full_steps_per_rotation"].iloc[0]
            ),
            "microsteps_per_full_step": int(
                included["motor_microsteps_per_full_step"].iloc[0]
            ),
            "rotation_distance_mm": float(
                included["motor_rotation_distance_mm"].iloc[0]
            ),
        },
        fit_timestamp=datetime.now(UTC).isoformat(),
        simulated=bool(included["simulated"].iloc[0]),
    )


def predict_microsteps(model: CalibrationModel, desired_volume_ml: float) -> float:
    if not math.isfinite(desired_volume_ml) or desired_volume_ml <= 0:
        raise ValueError("Desired volume must be a positive finite number.")
    if model.slope == 0:
        raise ValueError("The calibration slope is zero; volume cannot be predicted.")

    microsteps = (desired_volume_ml - model.intercept) / model.slope
    if not model.minimum_microsteps <= microsteps <= model.maximum_microsteps:
        raise ValueError(
            "Requested volume is outside the measured calibration range "
            f"({model.minimum_microsteps:g} to {model.maximum_microsteps:g} "
            "commanded microsteps)."
        )
    return microsteps


def model_to_dict(model: CalibrationModel) -> dict[str, object]:
    result = asdict(model)
    result["equation"] = f"volume_mL = {model.slope!r} * nominal_microsteps {model.intercept:+}"
    result["validation_status"] = (
        "simulation only - not an experimental calibration"
        if model.simulated
        else "provisional - experimental validation required"
    )
    return result
