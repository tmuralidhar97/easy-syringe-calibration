from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import isfinite
from typing import Any

XYZ = tuple[float, float, float]
P1_DISPENSING_REFERENCE = 48.0
PREPARATION_DEFAULTS = {"preparation_speed": 4.0, "preparation_acceleration": 4.0}
SETTING_LABELS = {
    "xy_speed": "XY speed (mm/s)",
    "z_speed": "Z speed (mm/s)",
    "aspiration_speed": "Aspiration speed (mm/s)",
    "dispensing_speed": "Dispensing speed (mm/s)",
    "aspiration_acceleration": "Aspiration acceleration (mm/s²)",
    "dispensing_acceleration": "Dispensing acceleration (mm/s²)",
    "preparation_speed": "Preparation speed (mm/s)",
    "preparation_acceleration": "Preparation acceleration (mm/s²)",
    "aspiration_settle": "Aspiration settling (s)",
    "dispensing_settle": "Dispensing settling (s)",
    "syringe_reference": "Physical dispensing reference (mm)",
    "controller_reference": "Klipper coordinate at dispensing reference (mm)",
    "syringe_minimum": "Minimum loaded syringe position (mm)",
    "syringe_maximum": "Maximum loaded syringe position (mm)",
    "max_load_g": "Maximum gross container load (g)",
    "max_water_g_per_mm": "Verified upper bound for water per mm of stroke (g/mm)",
}


@dataclass(frozen=True)
class SyringePreparation:
    controller_reference: float
    syringe_reference: float
    syringe_minimum: float
    syringe_maximum: float
    preparation_speed: float
    preparation_acceleration: float

    def validate(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                raise ValueError(f"{SETTING_LABELS[field.name]} is required.")
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(
                    f"{SETTING_LABELS[field.name]} must be a finite number."
                )
        if not self.syringe_minimum < self.syringe_maximum:
            raise ValueError(
                "The minimum loaded syringe position must be below the maximum."
            )
        if not self.syringe_minimum <= self.syringe_reference <= self.syringe_maximum:
            raise ValueError(
                "The physical dispensing reference must be inside the loaded limits."
            )
        if self.preparation_speed <= 0 or self.preparation_acceleration <= 0:
            raise ValueError("Preparation speed and acceleration must be positive.")


PREPARATION_FIELDS = tuple(field.name for field in fields(SyringePreparation))


@dataclass(frozen=True)
class Station:
    x: float
    y: float
    approach_z: float
    work_z: float

    @property
    def approach(self) -> XYZ:
        return self.x, self.y, self.approach_z

    @property
    def work(self) -> XYZ:
        return self.x, self.y, self.work_z


@dataclass(frozen=True)
class XYZRoute:
    source: Station
    balance: Station
    minimum: XYZ
    maximum: XYZ
    travel_z: float
    upward_z_sign: int
    xy_speed: float
    z_speed: float
    geometry_notes: str

    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            **{
                **{
                    field.name: (
                        data.get(field.name, PREPARATION_DEFAULTS[field.name])
                        if field.name in PREPARATION_DEFAULTS
                        else data[field.name]
                    )
                    for field in fields(cls)
                },
                "source": Station(**data["source"]),
                "balance": Station(**data["balance"]),
                "minimum": tuple(data["minimum"]),
                "maximum": tuple(data["maximum"]),
            }
        )

    def check_xyz(self, position: XYZ) -> None:
        if len(position) != 3 or not all(
            isfinite(value) and low <= value <= high
            for value, low, high in zip(
                position, self.minimum, self.maximum, strict=True
            )
        ):
            raise ValueError(f"XYZ is outside the validated envelope: {position}.")

    def validate(self) -> None:
        StationDraft(asdict(self)).validate(xyz_only=True)


@dataclass(frozen=True)
class Stations(XYZRoute):
    syringe_reference: float
    controller_reference: float
    syringe_minimum: float
    syringe_maximum: float
    aspiration_speed: float
    dispensing_speed: float
    aspiration_acceleration: float
    dispensing_acceleration: float
    aspiration_settle: float
    dispensing_settle: float
    max_load_g: float
    max_water_g_per_mm: float
    preparation_speed: float = PREPARATION_DEFAULTS["preparation_speed"]
    preparation_acceleration: float = PREPARATION_DEFAULTS["preparation_acceleration"]

    def validate(self) -> None:
        StationDraft(asdict(self)).validate()


@dataclass(frozen=True)
class StationDraft:
    data: dict[str, Any]

    @property
    def post_homing_xyz(self) -> XYZ | None:
        value = self.data.get("post_homing_xyz")
        if value is None:
            return None
        if (
            not isinstance(value, (tuple, list))
            or len(value) != 3
            or any(
                type(axis) not in (int, float) or not isfinite(axis) for axis in value
            )
        ):
            raise ValueError("Capture a valid post-homing XYZ position.")
        return value[0], value[1], value[2]

    def validation_errors(self, *, xyz_only: bool = False) -> list[str]:
        errors: list[str] = []
        try:
            home = self.post_homing_xyz
        except ValueError as error:
            errors.append(str(error))
            home = None

        def number(value: Any, label: str) -> float | None:
            if value is None:
                errors.append(f"{label} is required.")
            elif type(value) not in (int, float) or not isfinite(value):
                errors.append(f"{label} must be a finite number.")
            else:
                return value
            return None

        limits = {}
        for bound in ("minimum", "maximum"):
            values = self.data.get(bound, (None, None, None))
            if not isinstance(values, (tuple, list)) or len(values) != 3:
                errors.append(f"Enter X, Y and Z {bound} travel limits.")
                values = (None, None, None)
            limits[bound] = values
        bounds: dict[str, tuple[float | None, float | None]] = {}
        for index, axis in enumerate("XYZ"):
            low, high = (
                number(limits[bound][index], f"{axis} {bound}")
                for bound in ("minimum", "maximum")
            )
            if (
                low is not None
                and high is not None
                and (low > high or (axis != "Y" and low == high))
            ):
                errors.append(
                    f"{axis} minimum must be {'at or ' if axis == 'Y' else ''}below {axis} maximum."
                )
            bounds[axis] = low, high

        def coordinate(value: Any, axis: str, label: str) -> float | None:
            checked = number(value, label)
            low, high = bounds[axis]
            if checked is not None and (
                (low is not None and checked < low)
                or (high is not None and checked > high)
            ):
                errors.append(f"{label} must be within the {axis} travel limits.")
            return checked

        travel = coordinate(self.data.get("travel_z"), "Z", "Safe travel Z")
        direction = self.data.get("upward_z_sign")
        if type(direction) is not int or direction not in (-1, 1):
            errors.append("Select the Z direction away from the containers.")
            direction = None
        if (
            home is not None
            and travel is not None
            and direction is not None
            and direction * (home[2] - travel) < 0
        ):
            errors.append(
                "The post-homing position must be at safe travel Z or farther away from the containers."
            )
        station_positions = []
        for key, name, action in (
            ("source", "Water source", "aspiration"),
            ("balance", "Weighing station", "dispensing"),
        ):
            station = self.data.get(key, {})
            station_positions.append(
                tuple(
                    coordinate(station.get(axis.lower()), axis, f"{name} {axis}")
                    for axis in "XY"
                )
            )
            approach = coordinate(station.get("approach_z"), "Z", f"{name} approach Z")
            work = coordinate(station.get("work_z"), "Z", f"{name} {action} Z")
            if direction is not None and approach is not None:
                if work is not None and direction * approach <= direction * work:
                    errors.append(f"{name} approach Z must clear its {action} Z.")
                if travel is not None and direction * travel < direction * approach:
                    errors.append(
                        f"Safe travel Z must clear {name.lower()} approach Z."
                    )
        if (
            None not in station_positions[0]
            and station_positions[0] == station_positions[1]
        ):
            errors.append(
                "The water source and balance must have distinct XY coordinates."
            )

        notes = self.data.get("geometry_notes")
        if not xyz_only and (not isinstance(notes, str) or not notes.strip()):
            errors.append(
                "Document the verified toolhead envelope and syringe tip clearances."
            )

        settings = {}
        labels = (
            {field: SETTING_LABELS[field] for field in ("xy_speed", "z_speed")}
            if xyz_only
            else SETTING_LABELS
        )
        for field, label in labels.items():
            value = number(self.data.get(field, PREPARATION_DEFAULTS.get(field)), label)
            settings[field] = value
            if value is None:
                continue
            if field.endswith("_settle") and value < 0:
                errors.append(f"{label} must be nonnegative.")
            elif (
                not field.endswith("_settle")
                and field
                not in (
                    "syringe_reference",
                    "controller_reference",
                    "syringe_minimum",
                    "syringe_maximum",
                )
                and value <= 0
            ):
                errors.append(f"{label} must be positive.")
        if xyz_only:
            return errors
        low, reference, high = (
            settings[key]
            for key in ("syringe_minimum", "syringe_reference", "syringe_maximum")
        )
        if low is not None and reference is not None and low >= reference:
            errors.append(
                "Minimum syringe position must be below the physical syringe reference."
            )
        if high is not None and reference is not None and high < reference:
            errors.append(
                "Maximum syringe position must be at or above the physical syringe reference."
            )
        if low is not None and high is not None and low >= high:
            errors.append(
                "Minimum syringe position must be below the maximum syringe position."
            )
        return errors

    def validate(self, *, xyz_only: bool = False) -> None:
        if issues := self.validation_errors(xyz_only=xyz_only):
            raise ValueError("\n".join(issues))

    def for_xyz(self) -> XYZRoute:
        self.validate(xyz_only=True)
        notes = self.data.get("geometry_notes")
        return XYZRoute.from_dict(
            {**self.data, "geometry_notes": notes if isinstance(notes, str) else ""}
        )

    def for_motion(self) -> Stations:
        self.validate()
        return Stations.from_dict(self.data)

    def for_syringe_preparation(self) -> SyringePreparation:
        config = SyringePreparation(
            **{
                name: self.data.get(name, PREPARATION_DEFAULTS.get(name))
                for name in PREPARATION_FIELDS
            }
        )
        config.validate()
        return config


SIMULATION_STATIONS = Stations(
    source=Station(10, 10, 30, 20),
    balance=Station(50, 25, 30, 22),
    minimum=(0, 0, 0),
    maximum=(100, 100, 70),
    travel_z=40,
    upward_z_sign=1,
    syringe_reference=0,
    controller_reference=0,
    syringe_minimum=-10,
    syringe_maximum=0,
    xy_speed=30,
    z_speed=8,
    aspiration_speed=1,
    dispensing_speed=1,
    aspiration_acceleration=5,
    dispensing_acceleration=5,
    aspiration_settle=0.05,
    dispensing_settle=0.05,
    max_load_g=100,
    max_water_g_per_mm=0.25,
    geometry_notes="Virtual fixture only.",
)
