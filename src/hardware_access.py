"""Independent leases for printer motion and KERN serial access."""

from __future__ import annotations

import os
from pathlib import Path
from threading import RLock
from typing import Self

from src import storage
from src.balance import KernBalance, MassMeasurement
from src.config import BALANCE

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class BalanceInUse(ConnectionError):
    pass


class HardwareLease:
    def __init__(self, *, automation: bool = False) -> None:
        directory = Path(storage.DATA_DIRECTORY)
        directory.mkdir(parents=True, exist_ok=True)
        filename = "automation.lock" if automation else "hardware.lock"
        self._file = (directory / filename).open("a+b")
        try:
            self._file.seek(0)
            if os.name == "nt":
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self._file.close()
            if automation:
                raise ConnectionError(
                    "P1 motion control is already in use. Wait for the active operation to finish."
                ) from error
            raise BalanceInUse(
                "The KERN balance is already in use. Disconnect the manual balance before automated weighing."
            ) from error

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ManualKernBalance(KernBalance):
    def __init__(self, port: str = "COM6", baudrate: int = 9600, timeout: float = 5.0):
        super().__init__(port, baudrate, timeout)
        self._lock = RLock()
        self._lease: HardwareLease | None = None
        self.epoch = 0

    def connect(self) -> None:
        with self._lock:
            if self.is_connected:
                return
            self._lease = HardwareLease()
            try:
                super().connect()
                self.epoch += 1
            except BaseException:
                self.disconnect()
                raise

    def disconnect(self) -> None:
        with self._lock:
            try:
                super().disconnect()
            finally:
                if self._lease:
                    self._lease.close()
                    self._lease = None
                    self.epoch += 1

    def read_mass(self) -> MassMeasurement:
        with self._lock:
            return super().read_mass()

    def read_stable_mass(
        self,
        required_readings: int = 5,
        tolerance_mg: float = 0.5,
        timeout: float = 30.0,
    ) -> MassMeasurement:
        with self._lock:
            return super().read_stable_mass(required_readings, tolerance_mg, timeout)


manual_kern_balance = ManualKernBalance(
    BALANCE.port, BALANCE.baudrate, BALANCE.timeout_s
)
