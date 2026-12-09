from __future__ import annotations

from dataclasses import dataclass

from src.calibration import movement_equivalents
from src.config import SYRINGE
from src.stations import Stations


@dataclass(frozen=True)
class SyringeStroke:
    microsteps: int
    full_steps: float
    displacement: float
    aspiration_target: float
    dispense_target: float


def stroke_for(config: Stations, microsteps: int) -> SyringeStroke:
    if type(microsteps) is not int or microsteps <= 0:
        raise ValueError("Commands must be positive whole microsteps.")
    movement = movement_equivalents(microsteps, "microsteps")
    target = config.syringe_reference - movement.nominal_displacement_mm
    if (
        not config.syringe_minimum
        <= target
        < config.syringe_reference
        <= config.syringe_maximum
    ):
        raise ValueError(f"{microsteps} microsteps exceeds validated syringe travel.")
    return SyringeStroke(
        microsteps,
        movement.full_steps,
        movement.nominal_displacement_mm,
        config.controller_reference - movement.nominal_displacement_mm,
        config.controller_reference,
    )


def motor_settings_match(settings: dict) -> bool:
    try:
        return (
            float(settings["rotation_distance"]) == SYRINGE.rotation_distance_mm
            and int(settings["microsteps"]) == SYRINGE.microsteps
            and int(settings.get("full_steps_per_rotation", 200))
            == SYRINGE.full_steps_per_rotation
            and not settings.get("gear_ratio")
        )
    except (KeyError, ValueError, TypeError):
        return False
