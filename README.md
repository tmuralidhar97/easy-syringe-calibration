# EasyAnalysis — P1 Syringe Calibration

A Streamlit application for manual and automated gravimetric calibration of the
P1 stepper-driven syringe. It records stable balance readings, calculates water
volume, fits calibration curves and exports trial data and coefficients.
**Automated** moves P1 to the saved stations. **Calibration runs** uses the
connected P1 and the station settings validated in Station setup.

## Syringe homing

Under **Machine** in **Station setup**, select **Home Syringe**. The app checks
Klipper status. Disconnect the syringe plunger, verify the full carriage path
is clear, then select **Start homing**. The app
calls the installed `HOME_SYRINGE` macro with no arguments. The macro seeks the
upper switch, sets the mechanical switch coordinate to 0, and retracts to 1.0 mm.
The app checks that Klipper reports `homed = 1`, `position = 1.0`, and switch
`OPEN`. The motion lock blocks other app movements during homing, and an
interrupted attempt requires inspection and recovery in Station setup.

With the Hamilton syringe attached, verify its safe stroke limits and physical
dispensing reference against the Klipper coordinate. A revision needs the
loaded syringe validation before live calibration strokes can start. Enter
the remaining trial settings under **Syringe and balance** and select
**Validate full calibration** before running trials.

In **Syringe preparation**, enter the measured loaded travel limits, physical
and Klipper dispensing references, preparation speed, and acceleration. The
proposed P1 Klipper reference and preparation settings are **48.0 mm**,
**4.0 mm/s**, and **4.0 mm/s²**. Verify the complete loaded path from the 1.0 mm
retract point, then select **Validate syringe preparation**. You can do this
while parked after homing. After reconnecting the plunger, use **Move to
Dispensing Reference**. Calibration starts and ends at that coordinate and
requires full calibration validation. Keep syringe movement in the app while
using commanded-position tracking. If position becomes uncertain, home again.

For **Calibration runs**, independently confirm the dispensing reference for the
current setup. **Home syringe at start** also requires a verified full homing
path with the syringe attached, a dispensing reference that corresponds to the
1.0 mm retracted position, and a validated stroke that stays above switch
coordinate 0. With this option off, the run uses the independently verified
Klipper dispensing coordinate.

## Move to a station

Use **Home all** in **Station setup** to home XYZ. When Klipper reports
relative XYZ mode, the app sends `G90` before the configured `G28` routine.
Homing still requires zero XYZ offsets and a 100% speed override.

Save the station coordinates, travel limits, clearance height and speeds in
**Station setup**. In **Automated**, click **Collect** or
**Weighing** to move the toolhead to that station. Start from any homed
position within Klipper's travel limits and check that the path is clear.
The app raises the toolhead to the saved clearance height if needed, travels
across at that height or higher, and descends at the selected station. These
buttons move XYZ only.

## Setup on Windows

From PowerShell in the project directory:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run the app with the environment's interpreter
directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Otherwise, after activating the environment:

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.
