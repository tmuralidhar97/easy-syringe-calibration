from datetime import UTC, datetime

import pytest

from src.analysis import (
    descriptive_statistics,
    fit_volume_model,
    grouped_summary,
    predict_microsteps,
)
from src.balance import MassMeasurement
from src.calibration import create_measurement_record, create_session, record_to_dict


def make_records():
    session = create_session(name="analysis")
    records = []
    for movement, delta in ((100, 0.05), (200, 0.10), (300, 0.15)):
        record = create_measurement_record(
            session,
            movement=movement,
            movement_unit="microsteps",
            repetition=1,
            initial=MassMeasurement(30.0, datetime.now(UTC), True, False),
            final=MassMeasurement(30.0 + delta, datetime.now(UTC), True, False),
        )
        records.append(record_to_dict(record))
    return records


def test_fit_volume_model_and_predict_within_measured_range():
    records = make_records()
    model = fit_volume_model(records)

    assert model.valid_measurements == 3
    assert model.intercept == pytest.approx(0, abs=1e-8)
    assert model.r_squared == pytest.approx(1)
    assert model.rmse == pytest.approx(0, abs=1e-8)
    assert model.calibration_temperature_c == 20.0
    assert model.hardware_configuration == {
        "full_steps_per_rotation": 200,
        "microsteps_per_full_step": 16,
        "rotation_distance_mm": 1.0,
    }
    assert predict_microsteps(model, model.slope * 200) == pytest.approx(200)


def test_prediction_rejects_values_outside_measured_range():
    model = fit_volume_model(make_records())

    with pytest.raises(ValueError, match="outside the measured calibration range"):
        predict_microsteps(model, 1.0)


def test_fit_requires_two_distinct_movement_points():
    records = make_records()[:1] * 2

    with pytest.raises(ValueError, match="two distinct movement points"):
        fit_volume_model(records)


def test_analysis_rejects_mixed_real_and_simulated_data():
    records = make_records()
    simulated = dict(records[0], measurement_id="simulated-record", simulated=True)

    with pytest.raises(ValueError, match="cannot be analyzed together"):
        descriptive_statistics(records + [simulated])


def test_grouped_summary_and_statistics_report_counts_and_dispersion():
    records = make_records()
    records[0]["included"] = False
    summary = descriptive_statistics(records)
    grouped = grouped_summary(records)

    assert summary.valid_measurements == 2
    assert summary.excluded_measurements == 1
    assert len(grouped) == 2
    assert grouped["measurement_count"].tolist() == [1, 1]
