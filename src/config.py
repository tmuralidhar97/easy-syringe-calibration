from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class BalanceConfig:
    port: str = "COM6"
    baudrate: int = 9600
    timeout_s: float = 5.0


@dataclass(frozen=True)
class SyringeConfig:
    moonraker_url: str | None = None
    stepper_name: str = "syringe"
    full_steps_per_rotation: int = 200
    microsteps: int = 16
    rotation_distance_mm: float = 1.0

    # Physical travel limits must be measured.
    min_position_mm: float | None = None
    max_position_mm: float | None = None
    home_position_mm: float | None = None


@dataclass(frozen=True)
class CalibrationConfig:
    simulation: bool = True

    # Proposed initial experiment settings.
    water_temperature_c: float = 20.0
    repetitions: int = 5

    data_directory: Path = PROJECT_ROOT / "data"
    plots_directory: Path = PROJECT_ROOT / "plots"


BALANCE = BalanceConfig()
SYRINGE = SyringeConfig()
CALIBRATION = CalibrationConfig()
