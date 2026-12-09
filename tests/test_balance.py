import pytest

from src.balance import SimulatedBalance


def test_read_mass_without_connection():
    balance = SimulatedBalance()

    with pytest.raises(ConnectionError):
        balance.read_mass()


def test_mass_measurement():
    balance = SimulatedBalance(noise_g=0)
    balance.connect()
    balance.set_mass(2.0)

    measurement = balance.read_mass()

    assert measurement.mass_g == 2.0
    assert measurement.mass_mg == 2000.0


def test_simulation_flag():
    balance = SimulatedBalance()
    balance.connect()

    measurement = balance.read_mass()

    assert measurement.simulated is True


def test_stability_flag():
    balance = SimulatedBalance()
    balance.connect()

    measurement = balance.read_mass()

    assert measurement.stable is True


def test_disconnect():
    balance = SimulatedBalance()
    balance.connect()
    balance.disconnect()

    with pytest.raises(ConnectionError):
        balance.read_mass()


def test_reproducible_measurements():
    balance1 = SimulatedBalance(seed=42)
    balance2 = SimulatedBalance(seed=42)

    balance1.connect()
    balance2.connect()

    balance1.set_mass(2.0)
    balance2.set_mass(2.0)

    assert balance1.read_mass().mass_g == (balance2.read_mass().mass_g)
