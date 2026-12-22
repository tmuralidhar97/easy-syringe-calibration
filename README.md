# EasyAnalysis — P1 Syringe Calibration

A Streamlit application for manual and automated gravimetric calibration of the
P1 stepper-driven syringe. It records stable balance readings, calculates water
volume, fits calibration curves and exports trial data and coefficients.
The app has four tabs.

- **Calibration** runs a Single Trial or Repeated Calibration. Enter plunger
  displacement in millimetres. The app reads the Klipper motor configuration
  and converts each displacement to whole microsteps. Check machine readiness,
  water supply and the pre-run checklist before starting.
- **Manual Control** provides machine and station movements, commissioning
  tests, recovery, and manual balance readings.
- **Results & History** shows the volume calibration curve, equation, fit
  error, repeatability and recorded measurements. Fits are saved as provisional
  when at least two displacement settings are available. Model validation
  requires a separate completed real accuracy test with matching hardware
  and results within the specified tolerance. CSV and JSON exports are available.
- **Settings** contains the printer and balance connections, station geometry,
  loaded syringe limits, preparation settings, and motor diagnostics.

## Syringe homing

Under **Machine controls** in **Calibration** or **Machine** in **Manual
Control**, select **Home Syringe** and then **Start homing** once the syringe
plunger is disconnected and the carriage path is clear. The app
calls the installed `HOME_SYRINGE` macro with no arguments. The macro seeks the
upper switch, sets the mechanical switch coordinate to 0, and retracts to 1.0 mm.
The app checks that Klipper reports `homed = 1`, `position = 1.0`, and switch
`OPEN`. The motion lock blocks other app movements during homing, and an
interrupted attempt requires inspection and recovery in Manual Control.

With the Hamilton syringe attached, verify its safe stroke limits and physical
dispensing reference against the Klipper coordinate. A revision needs the
loaded syringe validation before live calibration strokes can start. In Settings,
enter the remaining trial settings under **Syringe and balance** and select
**Validate full calibration** before running trials.

In **Syringe preparation**, enter the measured loaded travel limits, physical
and Klipper dispensing references, preparation speed, and acceleration. The
proposed P1 Klipper reference and preparation settings are **48.0 mm**,
**4.0 mm/s**, and **4.0 mm/s²**. Verify the complete loaded path from the 1.0 mm
retract point, then select **Validate syringe preparation**. You can do this
while parked after homing. After reconnecting the plunger, use **Prepare
Syringe** in Calibration or **Move to Dispensing Reference** in Manual Control.
Calibration starts and ends at that coordinate and
requires full calibration validation. Keep syringe movement in the app while
using commanded-position tracking. If position becomes uncertain, home again.

## Move to a station

Use **Home XYZ** in Calibration or **Home all** in Manual Control. When Klipper
reports relative XYZ mode, the app sends `G90` before the configured `G28` routine.
Homing still requires zero XYZ offsets and a 100% speed override.

Save the station coordinates, travel limits, clearance height and speeds in
**Settings**. In **Manual Control**, click **Collect** or
**Weighing** to move the toolhead to that station. Start from any homed
position within Klipper's travel limits and check that the path is clear.
The app raises the toolhead to the saved clearance height if needed, travels
across at that height or higher, and descends at the selected station. These
buttons move XYZ only.

## Manual syringe strokes

In **Manual Control**, home and prepare the syringe, then go to **Collect**.
In **Syringe control**, enter the plunger displacement in millimetres and click
**Aspirate**. For a 1 mm stroke at a dispensing reference of 48.0 mm, the
commanded position becomes 47.0 mm. Go to **Weighing** and click **Dispense**
to return to 48.0 mm using the tracked aspiration. In **Settings**, aspiration
and dispensing speed and acceleration each start at 1 for a new setup.
Existing saved settings keep their values.

For live calibration, finish the existing commissioning checks, prepare the
syringe, then select **Single Trial** or **Repeated Calibration**. Repeated
calibration accepts comma-separated displacements and a repetition count per
point. Each trial weighs the container before and after the stroke and saves
the measured mass and calculated volume. If a hardware operation fails, inspect
and recover it from **Manual Control** before moving again.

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
