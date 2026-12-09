from src.balance import SimulatedBalance


def main():
    balance = SimulatedBalance(seed=42)
    balance.connect()

    try:
        balance.set_mass(2.0)

        for i in range(5):
            measurement = balance.read_mass()

            print(
                f"Measurement {i + 1}: "
                f"{measurement.mass_g:.4f} g | "
                f"{measurement.mass_mg:.1f} mg | "
                f"Stable: {measurement.stable} | "
                f"Simulated: {measurement.simulated}"
            )
    finally:
        balance.disconnect()


if __name__ == "__main__":
    main()
