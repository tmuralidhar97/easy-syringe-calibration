from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from src.balance import MassMeasurement
from src.config import SYRINGE
from src.volume import mass_to_volume_ml, water_density_g_ml

MovementUnit = Literal["mm", "motor revolutions", "full steps", "microsteps"]
BalanceMode = Literal["real", "simulation"]


@dataclass(frozen=True)
class CalibrationSession:
    session_id: str
    name: str
    operator: str
    notes: str
    mode: BalanceMode
    created_at: str
    water_temperature_c: float
    repetitions_per_point: int
    required_stable_readings: int
    stability_tolerance_mg: float
    measurement_timeout_s: float
    full_steps_per_rotation: int
    microsteps: int
    rotation_distance_mm: float
    syringe_id: str = "P1"
    status: Literal["open", "completed", "archived"] = "open"
    completed_at: str | None = None
    archived_at: str | None = None
    balance_profile: str = "kern_adb_200_4_com6"
    leakage_validated: bool | None = None


@dataclass(frozen=True)
class MovementEquivalents:
    movement: float
    unit: MovementUnit
    full_steps: float
    microsteps: float
    revolutions: float
    nominal_displacement_mm: float


@dataclass(frozen=True)
class CalibrationRecord:
    session_id: str
    measurement_id: str
    timestamp: str
    initial_timestamp: str
    final_timestamp: str
    calibration_point: str
    repetition: int
    commanded_movement: float
    movement_unit: str
    commanded_full_steps: float
    commanded_microsteps: float
    nominal_motor_revolutions: float
    nominal_linear_displacement_mm: float
    motor_full_steps_per_rotation: int
    motor_microsteps_per_full_step: int
    motor_rotation_distance_mm: float
    initial_mass_g: float
    final_mass_g: float
    net_water_mass_mg: float
    water_temperature_c: float
    water_density_g_ml: float
    calculated_volume_ml: float
    calculated_volume_ul: float
    stable: bool
    simulated: bool
    included: bool
    exclusion_reason: str
    notes: str
    initial_stable_readings_g: tuple[float, ...] = ()
    final_stable_readings_g: tuple[float, ...] = ()


def create_session(
    *,
    name: str,
    operator: str = "",
    notes: str = "",
    mode: BalanceMode = "real",
    water_temperature_c: float = 20.0,
    repetitions_per_point: int = 5,
    required_stable_readings: int = 5,
    stability_tolerance_mg: float = 0.5,
    measurement_timeout_s: float = 30.0,
    full_steps_per_rotation: int = SYRINGE.full_steps_per_rotation,
    microsteps: int = SYRINGE.microsteps,
    rotation_distance_mm: float = SYRINGE.rotation_distance_mm,
    syringe_id: str = "P1",
    leakage_validated: bool | None = None,
) -> CalibrationSession:
    if not name.strip():
        raise ValueError("Calibration session name cannot be empty.")
    if mode not in ("real", "simulation"):
        raise ValueError("Balance mode must be real or simulation.")
    if not syringe_id.strip():
        raise ValueError("Enter a syringe identifier.")
    water_density_g_ml(water_temperature_c)
    if repetitions_per_point < 1:
        raise ValueError("At least one repetition per calibration point is required.")
    if required_stable_readings < 2:
        raise ValueError("At least two stable balance readings are required.")
    if not math.isfinite(stability_tolerance_mg) or stability_tolerance_mg <= 0:
        raise ValueError("Stability tolerance must be a positive finite number.")
    if not math.isfinite(measurement_timeout_s) or measurement_timeout_s <= 0:
        raise ValueError("Measurement timeout must be a positive finite number.")
    if full_steps_per_rotation <= 0 or microsteps <= 0:
        raise ValueError("Motor step parameters must be positive integers.")
    if not math.isfinite(rotation_distance_mm) or rotation_distance_mm <= 0:
        raise ValueError("Rotation distance must be a positive finite number.")

    return CalibrationSession(
        session_id=uuid4().hex,
        name=name.strip(),
        operator=operator.strip(),
        notes=notes.strip(),
        mode=mode,
        created_at=datetime.now(UTC).isoformat(),
        water_temperature_c=float(water_temperature_c),
        repetitions_per_point=int(repetitions_per_point),
        required_stable_readings=int(required_stable_readings),
        stability_tolerance_mg=float(stability_tolerance_mg),
        measurement_timeout_s=float(measurement_timeout_s),
        full_steps_per_rotation=int(full_steps_per_rotation),
        microsteps=int(microsteps),
        rotation_distance_mm=float(rotation_distance_mm),
        syringe_id=syringe_id.strip(),
        balance_profile="simulation" if mode == "simulation" else "kern_adb_200_4_com6",
        leakage_validated=leakage_validated,
    )


def movement_equivalents(
    movement: float,
    unit: MovementUnit,
    *,
    full_steps_per_rotation: int = SYRINGE.full_steps_per_rotation,
    microsteps: int = SYRINGE.microsteps,
    rotation_distance_mm: float = SYRINGE.rotation_distance_mm,
) -> MovementEquivalents:
    if not math.isfinite(movement) or movement <= 0:
        raise ValueError("Commanded movement must be a positive finite number.")
    if full_steps_per_rotation <= 0 or microsteps <= 0:
        raise ValueError("Motor step parameters must be positive integers.")
    if not math.isfinite(rotation_distance_mm) or rotation_distance_mm <= 0:
        raise ValueError("Rotation distance must be a positive finite number.")
    if unit not in ("mm", "motor revolutions", "full steps", "microsteps"):
        raise ValueError(f"Unsupported movement unit: {unit!r}.")

    steps_per_rotation = full_steps_per_rotation * microsteps
    if unit == "mm":
        displacement_mm = movement
        revolutions = displacement_mm / rotation_distance_mm
        commanded_microsteps = revolutions * steps_per_rotation
    elif unit == "motor revolutions":
        revolutions = movement
        displacement_mm = revolutions * rotation_distance_mm
        commanded_microsteps = revolutions * steps_per_rotation
    elif unit == "full steps":
        commanded_microsteps = movement * microsteps
        revolutions = commanded_microsteps / steps_per_rotation
        displacement_mm = revolutions * rotation_distance_mm
    else:
        commanded_microsteps = movement
        revolutions = commanded_microsteps / steps_per_rotation
        displacement_mm = revolutions * rotation_distance_mm

    return MovementEquivalents(
        movement=movement,
        unit=unit,
        full_steps=commanded_microsteps / microsteps,
        microsteps=commanded_microsteps,
        revolutions=revolutions,
        nominal_displacement_mm=displacement_mm,
    )


def create_measurement_record(
    session: CalibrationSession,
    *,
    movement: float,
    movement_unit: MovementUnit,
    repetition: int,
    initial: MassMeasurement,
    final: MassMeasurement,
    notes: str = "",
) -> CalibrationRecord:
    if repetition < 1:
        raise ValueError("Repetition number must be at least one.")
    expected_simulated = session.mode == "simulation"
    if initial.simulated != expected_simulated or final.simulated != expected_simulated:
        raise ValueError("Measurement source does not match the session balance mode.")
    if not initial.stable or not final.stable:
        raise ValueError("Both initial and final measurements must be stable.")

    equivalents = movement_equivalents(
        movement,
        movement_unit,
        full_steps_per_rotation=session.full_steps_per_rotation,
        microsteps=session.microsteps,
        rotation_distance_mm=session.rotation_distance_mm,
    )
    net_mass_g = final.mass_g - initial.mass_g
    if not math.isfinite(net_mass_g) or net_mass_g <= 0:
        raise ValueError(
            "Final container mass must exceed initial mass; net dispensed water "
            "mass must be positive."
        )

    density = water_density_g_ml(session.water_temperature_c)
    volume_ml = mass_to_volume_ml(net_mass_g, session.water_temperature_c)
    return CalibrationRecord(
        session_id=session.session_id,
        measurement_id=uuid4().hex,
        timestamp=final.timestamp.isoformat(),
        initial_timestamp=initial.timestamp.isoformat(),
        final_timestamp=final.timestamp.isoformat(),
        calibration_point=f"{movement:g} {movement_unit}",
        repetition=repetition,
        commanded_movement=movement,
        movement_unit=movement_unit,
        commanded_full_steps=equivalents.full_steps,
        commanded_microsteps=equivalents.microsteps,
        nominal_motor_revolutions=equivalents.revolutions,
        nominal_linear_displacement_mm=equivalents.nominal_displacement_mm,
        motor_full_steps_per_rotation=session.full_steps_per_rotation,
        motor_microsteps_per_full_step=session.microsteps,
        motor_rotation_distance_mm=session.rotation_distance_mm,
        initial_mass_g=initial.mass_g,
        final_mass_g=final.mass_g,
        net_water_mass_mg=net_mass_g * 1000,
        water_temperature_c=session.water_temperature_c,
        water_density_g_ml=density,
        calculated_volume_ml=volume_ml,
        calculated_volume_ul=volume_ml * 1000,
        stable=True,
        simulated=expected_simulated,
        included=True,
        exclusion_reason="",
        notes=notes.strip(),
        initial_stable_readings_g=initial.stable_readings_g,
        final_stable_readings_g=final.stable_readings_g,
    )


def record_to_dict(record: CalibrationRecord) -> dict[str, object]:
    return asdict(record)


def simulation_demo_records() -> list[dict[str, object]]:
    session = CalibrationSession(
        session_id="d" * 32,
        name="SIMULATION DEMO — not experimental data",
        operator="",
        notes="Synthetic values for testing charts and analysis only.",
        mode="simulation",
        created_at="2026-01-01T00:00:00+00:00",
        water_temperature_c=20.0,
        repetitions_per_point=3,
        required_stable_readings=5,
        stability_tolerance_mg=0.5,
        measurement_timeout_s=30.0,
        full_steps_per_rotation=SYRINGE.full_steps_per_rotation,
        microsteps=SYRINGE.microsteps,
        rotation_distance_mm=SYRINGE.rotation_distance_mm,
    )
    records: list[dict[str, object]] = []
    for movement in (400, 800, 1200, 1600):
        for repetition in range(1, 4):
            timestamp = datetime.now(UTC)
            initial = MassMeasurement(
                mass_g=30.0,
                timestamp=timestamp,
                stable=True,
                simulated=True,
            )
            net_mass_g = movement * 0.00005 + (repetition - 2) * 0.00001
            final = MassMeasurement(
                mass_g=initial.mass_g + net_mass_g,
                timestamp=timestamp,
                stable=True,
                simulated=True,
            )
            record = create_measurement_record(
                session,
                movement=movement,
                movement_unit="microsteps",
                repetition=repetition,
                initial=initial,
                final=final,
                notes="SIMULATION DEMO ONLY",
            )
            records.append(record_to_dict(record))
    return records
