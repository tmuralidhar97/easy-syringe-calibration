# EasyAnalysis — P1 Syringe Calibration

A Streamlit application for manual and automated gravimetric calibration of the
P1 stepper-driven syringe. It records stable balance readings, calculates water
volume, fits calibration curves and exports trial data and coefficients.
**Automated** uses the connected P1 and the station settings validated in Station setup.

## Syringe homing

After installing and testing the plunger limit switch, configure its pin under
`[manual_stepper syringe]` in Klipper and commission a `HOME_SYRINGE` macro.
The macro receives `REFERENCE` in millimetres. It must home only the syringe,
using the measured direction, travel limit, speed and acceleration for this
fixture. Use a switch-seeking move that raises an error if the switch is missed.
At completion it must hold the motor at the triggered switch and assign the
trigger position the supplied `REFERENCE` coordinate. Verify the switch
polarity, bounded motion and macro operation on P1 before enabling it in the app.

After updating Klipper, revalidate the full calibration in **Station setup**.
Start at the validated travel height. In **Automated**, select **Home syringe
at start** on a dry stroke or water calibration run. The app checks the switch
before and after homing and starts the run only after the reference is verified.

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
