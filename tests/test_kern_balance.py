from __future__ import annotations

from collections.abc import Iterable
from errno import ENOENT

import pytest
from serial import SerialException

from src.balance import KernBalance


class FakeSerial:
    def __init__(self, lines: Iterable[bytes], timeout: float = 1.0) -> None:
        self._lines = iter(lines)
        self.timeout = timeout
        self.is_open = True

    def reset_input_buffer(self) -> None:
        pass

    def readline(self) -> bytes:
        return next(self._lines, b"")

    def close(self) -> None:
        self.is_open = False


@pytest.mark.parametrize(
    "error",
    [
        SerialException(
            "could not open port 'COM6': FileNotFoundError(2, "
            "'The system cannot find the file specified.', None, 2)"
        ),
        FileNotFoundError(ENOENT, "No such file or directory"),
    ],
)
def test_missing_port_explains_how_to_connect_balance(monkeypatch, error):
    def open_missing_port(**options):
        raise error

    monkeypatch.setattr("src.balance.serial.Serial", open_missing_port)
    balance = KernBalance(port="COM6")
    with pytest.raises(ConnectionError, match="Please connect the KERN balance") as exc:
        balance.connect()
    assert "Device Manager lists the adapter as COM6" in str(exc.value)
    assert exc.value.__cause__ is error
    assert not balance.is_connected


def test_parse_stable_and_dynamic_readings():
    stable = KernBalance.parse_line("S S     50.0815   g")
    dynamic = KernBalance.parse_line("S D     50.0807   g")

    assert stable.mass_g == pytest.approx(50.0815)
    assert stable.stable is True
    assert dynamic.mass_g == pytest.approx(50.0807)
    assert dynamic.stable is False


def test_parse_negative_mass():
    measurement = KernBalance.parse_line("S S -0.1234 g")

    assert measurement.mass_g == pytest.approx(-0.1234)


@pytest.mark.parametrize(
    "line",
    ["", "50.0815 g", "S X 50.0815 g", "S S 50.0815 mg", "S S not-a-number g"],
)
def test_reject_invalid_serial_message(line: str):
    with pytest.raises(ValueError, match="Invalid KERN measurement"):
        KernBalance.parse_line(line)


def test_read_mass_rejects_incomplete_line():
    balance = KernBalance(timeout=0.01)
    balance._serial = FakeSerial([b"S S 50.0815 g"])

    with pytest.raises(TimeoutError, match="Incomplete"):
        balance.read_mass()


def test_read_stable_mass_waits_for_required_consecutive_readings():
    balance = KernBalance(timeout=0.01)
    balance._serial = FakeSerial(
        [
            b"S S 50.0000 g\r\n",
            b"S S 50.0010 g\r\n",
            b"S D 50.0010 g\r\n",
            b"S S 50.0100 g\r\n",
            b"S S 50.0101 g\r\n",
            b"S S 50.0100 g\r\n",
        ]
    )

    measurement = balance.read_stable_mass(
        required_readings=3,
        tolerance_mg=0.5,
        timeout=1.0,
    )

    assert measurement.mass_g == pytest.approx(50.0100333333)
    assert measurement.stable is True


def test_read_stable_mass_times_out_without_stable_readings():
    balance = KernBalance(timeout=0.002)
    balance._serial = FakeSerial([], timeout=0.002)

    with pytest.raises(TimeoutError, match="Could not obtain a stable weight"):
        balance.read_stable_mass(
            required_readings=2,
            tolerance_mg=0.5,
            timeout=0.01,
        )
