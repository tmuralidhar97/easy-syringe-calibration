import math


def water_density_g_ml(temperature_c: float) -> float:
    """Estimate pure-water density in g/mL."""

    if not math.isfinite(temperature_c):
        raise ValueError("Temperature must be finite.")

    if not 0 <= temperature_c <= 40:
        raise ValueError("Water temperature must be between 0 and 40°C.")

    t = temperature_c

    return 1 - ((t + 288.9414) / (508929.2 * (t + 68.12963))) * (t - 3.9863) ** 2


def mass_to_volume_ml(
    mass_g: float,
    temperature_c: float = 20.0,
) -> float:
    """Convert measured water mass to volume in mL."""

    if not math.isfinite(mass_g) or mass_g < 0:
        raise ValueError("Mass must be finite and non-negative.")

    density = water_density_g_ml(temperature_c)

    return mass_g / density


def mass_to_volume_ul(
    mass_g: float,
    temperature_c: float = 20.0,
) -> float:
    """Convert measured water mass to volume in µL."""

    return mass_to_volume_ml(mass_g, temperature_c) * 1000
