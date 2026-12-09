# EasyAnalysis — P1 Syringe Calibration

A Streamlit application for manual and automated gravimetric calibration of the
P1 stepper-driven syringe. It records stable balance readings, calculates water
volume, fits calibration curves and exports trial data and coefficients.
**Automated** opens in simulation mode.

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
