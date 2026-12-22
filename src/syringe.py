from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from src.calibration import CalibrationSession, movement_equivalents
from src.config import SYRINGE
from src.stations import Stations


@dataclass(frozen=True)
class MotorConfiguration:
    full_steps_per_rotation: int
    microsteps: int
    rotation_distance_mm: float

    @classmethod
    def from_klipper(cls, settings: dict) -> MotorConfiguration:
        if not settings:
            raise ValueError(
                "Klipper is missing [manual_stepper syringe]. Check its configuration."
            )
        if isinstance(settings, dict) and settings.get("gear_ratio") not in (
            None,
            "",
            [],
        ):
            raise ValueError(
                "The syringe has a gear ratio. Only direct-drive conversions are supported."
            )
        try:
            full_steps, microsteps = (
                float(settings[key]) if not isinstance(settings[key], bool) else 0.0
                for key in ("full_steps_per_rotation", "microsteps")
            )
            rotation = settings["rotation_distance"]
            if isinstance(rotation, bool):
                raise TypeError
            rotation = float(rotation)
            if (
                not full_steps.is_integer()
                or not microsteps.is_integer()
                or min(full_steps, microsteps, rotation) <= 0
                or not isfinite(rotation)
            ):
                raise ValueError
        except (
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
            AttributeError,
        ) as error:
            raise ValueError(
                "Klipper returned missing or invalid syringe motor parameters. Check full steps, microsteps and rotation distance."
            ) from error
        return cls(int(full_steps), int(microsteps), rotation)

    @classmethod
    def from_session(cls, session: CalibrationSession) -> MotorConfiguration:
        return cls(
            session.full_steps_per_rotation,
            session.microsteps,
            session.rotation_distance_mm,
        )

    @property
    def microsteps_per_revolution(self) -> int:
        return self.full_steps_per_rotation * self.microsteps

    @property
    def displacement_per_microstep(self) -> float:
        return self.rotation_distance_mm / self.microsteps_per_revolution

    def require_session_match(self, session: CalibrationSession) -> None:
        if self != self.from_session(session):
            raise ValueError(
                "Klipper's syringe motor configuration differs from this session. Restore the original settings or create a new session."
            )


P1_MOTOR_CONFIGURATION = MotorConfiguration(
    SYRINGE.full_steps_per_rotation,
    SYRINGE.microsteps,
    SYRINGE.rotation_distance_mm,
)


@dataclass(frozen=True)
class SyringeStroke:
    microsteps: int
    full_steps: float
    displacement: float
    aspiration_target: float
    dispense_target: float


def steps_for_displacement(displacement: float, motor: MotorConfiguration) -> int:
    steps = displacement / motor.displacement_per_microstep
    if not isfinite(steps) or round(steps) <= 0:
        raise ValueError("Enter a displacement of at least one commanded microstep.")
    return round(steps)


def stroke_for(
    config: Stations,
    microsteps: int,
    *,
    motor: MotorConfiguration = P1_MOTOR_CONFIGURATION,
) -> SyringeStroke:
    if type(microsteps) is not int or microsteps <= 0:
        raise ValueError("Commands must be positive whole microsteps.")
    movement = movement_equivalents(
        microsteps,
        "microsteps",
        full_steps_per_rotation=motor.full_steps_per_rotation,
        microsteps=motor.microsteps,
        rotation_distance_mm=motor.rotation_distance_mm,
    )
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
