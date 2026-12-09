from tinkerforge.ip_connection import IPConnection
from tinkerforge.bricklet_rs232_v2 import BrickletRS232V2

HOST = "192.168.8.185"
PORT = 4223
UID = "25hv"


def main():
    ipcon = IPConnection()
    rs232 = BrickletRS232V2(UID, ipcon)

    try:
        print("Connecting to Raspberry Pi...")
        ipcon.connect(HOST, PORT)

        print("Connection successful!")

        identity = rs232.get_identity()
        config = rs232.get_configuration()

        print("\n--- Device Information ---")
        print(f"UID: {identity.uid}")
        print(f"Connected UID: {identity.connected_uid}")
        print(f"Position: {identity.position}")
        print(f"Firmware: {identity.firmware_version}")

        print("\n--- RS232 Configuration ---")
        print(f"Baud rate: {config.baudrate}")
        print(f"Parity: {config.parity}")
        print(f"Stop bits: {config.stopbits}")
        print(f"Word length: {config.wordlength}")
        print(f"Flow control: {config.flowcontrol}")

    finally:
        if ipcon.get_connection_state() != IPConnection.CONNECTION_STATE_DISCONNECTED:
            ipcon.disconnect()
            print("\nDisconnected.")


if __name__ == "__main__":
    main()
