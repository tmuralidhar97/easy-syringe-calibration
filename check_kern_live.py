import time

from src.balance import KernBalance


def main():
    balance = KernBalance(
        port="COM6",
        baudrate=9600,
        timeout=5.0,
    )

    try:
        balance.connect()
        print("Connected to KERN balance.")
        print("Reading live weight...")
        print("Press Ctrl+C to stop.\n")

        while True:
            measurement = balance.read_mass()

            status = "STABLE" if measurement.stable else "DYNAMIC"

            print(
                f"Weight: {measurement.mass_g:10.4f} g | "
                f"{measurement.mass_mg:10.1f} mg | "
                f"{status}"
            )

    except KeyboardInterrupt:
        print("\nMeasurement stopped.")

    except Exception as error:
        print(f"Error: {error}")

    finally:
        balance.disconnect()
        print("Balance disconnected.")


if __name__ == "__main__":
    main()
