import logging
import random
import re
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from errno import ENOENT
from statistics import mean

import serial

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MassMeasurement:
    mass_g: float
    timestamp: datetime
    stable: bool
    simulated: bool
    stable_readings_g: tuple[float, ...] = ()

    @property
    def mass_mg(self) -> float:
        return self.mass_g * 1000


class Balance(ABC):
    @property
    def is_connected(self) -> bool:
        return False

    @abstractmethod
    def connect(self) -> None:
        pass

    @abstractmethod
    def disconnect(self) -> None:
        pass

    @abstractmethod
    def read_mass(self) -> MassMeasurement:
        pass

    @abstractmethod
    def read_stable_mass(
        self,
        required_readings: int = 5,
        tolerance_mg: float = 0.5,
        timeout: float = 30.0,
    ) -> MassMeasurement:
        pass


class SimulatedBalance(Balance):
    def __init__(
        self,
        noise_g: float = 0.0002,
        seed: int | None = None,
    ):
        self._connected = False
        self._mass_g = 0.0
        self._noise_g = noise_g
        self._random = random.Random(seed)

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def set_mass(self, mass_g: float) -> None:
        self._mass_g = mass_g

    def read_mass(self) -> MassMeasurement:
        if not self._connected:
            raise ConnectionError("Balance is not connected.")

        measured_mass = self._mass_g + self._random.gauss(0, self._noise_g)

        return MassMeasurement(
            mass_g=round(measured_mass, 4),
            timestamp=datetime.now(UTC),
            stable=True,
            simulated=True,
        )

    def read_stable_mass(
        self,
        required_readings: int = 5,
        tolerance_mg: float = 0.5,
        timeout: float = 30.0,
    ) -> MassMeasurement:
        return self.read_mass()


class KernBalance(Balance):
    _pattern = re.compile(r"^S\s+([SD])\s+([+-]?\d+(?:\.\d+)?)\s+g$")

    def __init__(
        self,
        port: str = "COM6",
        baudrate: int = 9600,
        timeout: float = 5.0,
    ):
        self._port = port
        self._baudrate = baudrate
        self._timeout = timeout
        self._serial: serial.Serial | None = None

    def connect(self) -> None:
        if self._serial is not None and self._serial.is_open:
            return

        try:
            self._serial = serial.Serial(
                port=self._port,
                baudrate=self._baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=self._timeout,
                xonxoff=False,
                rtscts=False,
                dsrdtr=False,
            )
        except OSError as error:
            # PySerial on Windows embeds the system error in the exception text.
            if error.errno != ENOENT and "FileNotFoundError(2," not in str(error):
                raise
            raise ConnectionError(
                f"Balance port {self._port} was not found. Please connect the KERN balance "
                "to the computer running EasyAnalysis using the USB-to-RS232 adapter, "
                f"switch it on, and check that Windows Device Manager lists the adapter as {self._port}."
            ) from error

        try:
            self._serial.reset_input_buffer()
        except OSError:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    @property
    def is_connected(self) -> bool:
        return self._serial is not None and self._serial.is_open

    @staticmethod
    def parse_line(line: str) -> MassMeasurement:
        match = KernBalance._pattern.fullmatch(line.strip())

        if match is None:
            raise ValueError(f"Invalid KERN measurement: {line!r}")

        status, mass = match.groups()

        return MassMeasurement(
            mass_g=float(mass),
            timestamp=datetime.now(UTC),
            stable=status == "S",
            simulated=False,
        )

    def read_mass(self) -> MassMeasurement:
        if self._serial is None or not self._serial.is_open:
            raise ConnectionError("KERN balance is not connected.")

        raw_data = self._serial.readline()

        if not raw_data:
            raise TimeoutError("No data received from KERN balance.")

        if not raw_data.endswith(b"\n"):
            raise TimeoutError("Incomplete KERN measurement received.")

        line = raw_data.decode("ascii").strip()

        return self.parse_line(line)

    def read_stable_mass(
        self,
        required_readings: int = 5,
        tolerance_mg: float = 0.5,
        timeout: float = 30.0,
    ) -> MassMeasurement:

        if required_readings < 2:
            raise ValueError("At least two readings are required.")

        if tolerance_mg <= 0 or timeout <= 0:
            raise ValueError("Tolerance and timeout must be positive.")

        if self._serial is None or not self._serial.is_open:
            raise ConnectionError("KERN balance is not connected.")

        readings: deque[float] = deque(maxlen=required_readings)
        deadline = time.monotonic() + timeout

        self._serial.reset_input_buffer()

        original_timeout = self._serial.timeout

        try:
            while time.monotonic() < deadline:
                self._serial.timeout = min(
                    self._timeout,
                    max(0, deadline - time.monotonic()),
                )

                try:
                    measurement = self.read_mass()
                    logger.debug(
                        "KERN reading: %.4f g (stable=%s)",
                        measurement.mass_g,
                        measurement.stable,
                    )
                except (TimeoutError, ValueError):
                    readings.clear()
                    continue

                if time.monotonic() >= deadline:
                    break

                if not measurement.stable:
                    readings.clear()
                    continue

                readings.append(measurement.mass_g)

                if len(readings) < required_readings:
                    continue

                variation_mg = (max(readings) - min(readings)) * 1000

                if variation_mg <= tolerance_mg:
                    return MassMeasurement(
                        mass_g=mean(readings),
                        timestamp=datetime.now(UTC),
                        stable=True,
                        simulated=False,
                        stable_readings_g=tuple(readings),
                    )

            raise TimeoutError("Could not obtain a stable weight within the timeout.")

        finally:
            self._serial.timeout = original_timeout
