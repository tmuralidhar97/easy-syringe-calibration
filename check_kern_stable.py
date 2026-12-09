from src.balance import KernBalance


def main():
    balance = KernBalance(port="COM6", baudrate=9600)

    try:
        balance.connect()
        print("Connected to KERN balance.")

        while True:
            input("\nPress Enter to measure stable weight...")

            print("Waiting for stable weight...")

            measurement = balance.read_stable_mass(
                required_readings=5,
                tolerance_mg=0.5,
                timeout=30.0,
            )

            print("------------------------------")
            print(f"Mass (g):  {measurement.mass_g:.5f}")
            print(f"Mass (mg): {measurement.mass_mg:.2f}")
            print(f"Stable:    {measurement.stable}")
            print("------------------------------")

    except KeyboardInterrupt:
        print("\nMeasurement stopped.")

    except Exception as error:
        print(f"Error: {error}")

    finally:
        balance.disconnect()
        print("Balance disconnected.")


if __name__ == "__main__":
    main()
