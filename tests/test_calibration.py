from datetime import UTC, datetime

import pytest

from src.balance import MassMeasurement
from src.calibration import (
    create_measurement_record,
    create_session,
    movement_equivalents,
)


def measurement(mass_g: float, *, stable: bool = True, simulated: bool = False):
    return MassMeasurement(
        mass_g=mass_g,
        timestamp=datetime.now(UTC),
        stable=stable,
        simulated=simulated,
    )


def test_movement_units_convert_to_nominal_microsteps():
    equivalent = movement_equivalents(
        1.0,
        "mm",
        full_steps_per_rotation=200,
        microsteps=16,
        rotation_distance_mm=1.0,
    )

    assert equivalent.full_steps == pytest.approx(200)
    assert equivalent.microsteps == pytest.approx(3200)
    assert equivalent.revolutions == pytest.approx(1)
    assert equivalent.nominal_displacement_mm == pytest.approx(1)


def test_build_measurement_record_calculates_positive_water_mass_and_volume():
    session = create_session(name="test")
    record = create_measurement_record(
        session,
        movement=1.0,
        movement_unit="mm",
        repetition=1,
        initial=measurement(20.0),
        final=measurement(20.1),
    )

    assert record.net_water_mass_mg == pytest.approx(100)
    assert record.calculated_volume_ml == pytest.approx(0.10018, abs=0.0001)
    assert record.stable is True
    assert record.simulated is False


@pytest.mark.parametrize(
    ("initial_mass", "final_mass"),
    [(20.0, 20.0), (20.1, 20.0)],
)
def test_reject_non_positive_net_water_mass(initial_mass, final_mass):
    session = create_session(name="test")

    with pytest.raises(ValueError, match="net dispensed water mass must be positive"):
        create_measurement_record(
            session,
            movement=1.0,
            movement_unit="mm",
            repetition=1,
            initial=measurement(initial_mass),
            final=measurement(final_mass),
        )


def test_reject_unstable_initial_or_final_measurement():
    session = create_session(name="test")

    with pytest.raises(ValueError, match="Both initial and final"):
        create_measurement_record(
            session,
            movement=1.0,
            movement_unit="mm",
            repetition=1,
            initial=measurement(20.0, stable=False),
            final=measurement(20.1),
        )
