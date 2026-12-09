import pytest

from src.volume import (
    mass_to_volume_ml,
    mass_to_volume_ul,
    water_density_g_ml,
)


def test_water_density_at_20_c():
    assert water_density_g_ml(20) == pytest.approx(0.9982, abs=0.0001)


def test_mass_to_volume_ml():
    assert mass_to_volume_ml(2.0, 20) == pytest.approx(2.0036, abs=0.0001)


def test_mass_to_volume_ul():
    assert mass_to_volume_ul(2.0, 20) == pytest.approx(2003.6, abs=0.1)


def test_zero_mass():
    assert mass_to_volume_ml(0, 20) == 0


def test_negative_mass():
    with pytest.raises(ValueError):
        mass_to_volume_ml(-1, 20)


@pytest.mark.parametrize("temperature", [-4, 41])
def test_invalid_temperature(temperature):
    with pytest.raises(ValueError):
        water_density_g_ml(temperature)


def test_temperature_dependency():
    assert water_density_g_ml(4) > water_density_g_ml(20)
