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

## Hardware

The verified balance is a KERN ADB 200-4 connected directly to the computer
through its RS232 connection, a DIGITUS female-to-female RS232 null-modem cable,
and a USB-to-RS232 adapter. The verified Windows connection uses COM6 and
9600 baud, 8 data bits, no parity, 1 stop bit, and no flow control. Balance
communication settings were verified as C4-3 and C5-2.

Create a **Real hardware** session and connect. The app uses COM6 at 9600 baud.
Use **Read weight** for one incoming reading or **Read stable weight** to wait
for the configured sequence of stable messages. The app expects the observed
KERN serial format, for example `S S     50.0815   g` (stable) and
`S D     50.0807   g` (dynamic).

Close miniterm or any other serial terminal before connecting from the app;
only one process can own a serial port at a time. If the port or serial format
differs, check the balance and adapter settings before collecting calibration
data.

## Manual calibration workflow

1. Create a session with the syringe identifier, operator, measured water
   temperature, and verified Klipper motor configuration. Select real hardware
   or simulation mode.
2. Set the commanded movement, movement unit, and repetition number.
3. Record the initial stable mass of the receiving container.
4. Operate the P1 syringe manually through Klipper using the laboratory's
   verified safe procedure.
5. Record the final stable container mass and review the net mass and calculated
   water volume before saving.
6. Repeat for each repetition and movement point.

Each measurement requires fresh initial and final readings. A duplicate
movement/repetition, unstable reading, or non-positive net water mass is rejected.
Each confirmed trial is saved immediately. Open sessions can be resumed from the
sidebar. Excluding a measurement requires a reason and retains the original
record. Mark a session as completed when its records are ready for review, or
archive it to retain a read-only record. A completed session's measurements are
read-only. A real session is eligible for production approval only when its
leakage status and model meet the review rules below.

Motor step counts, revolutions, and linear displacement are nominal equivalents
computed from the session's Klipper configuration (200 full steps per rotation,
16 microsteps per full step, and 1 mm rotation distance by default). They are not
independent measurements of actual motor movement.

## Data, analysis, and exports

The application stores sessions, confirmed stable measurements, and model
versions in `data/calibration.db` using Python's built-in SQLite driver. Each KERN
measurement includes the initial and final stable reading windows. Balance
checks and other live readings stay in memory.

On first initialization, the app imports legacy `data/<session-id>/session.json`,
`measurements.csv`, and `calibration_model.json` files if present. Legacy files
are retained. The old format did not record the exact input rows of a saved fit
or the verified serial settings, so imported models are marked legacy and are
ineligible for production approval.

The analysis tab reports descriptive statistics and, with at least two distinct
movement points, an unconstrained linear regression:

`calculated volume (mL) = slope × commanded microsteps + intercept`

Volume predictions are advisory and available for real measurements within the
measured microstep range. **Save provisional model to session** creates a new
version with its source measurement IDs. After completing a real session, select
a saved version in **History**, enter a reviewer name, and record experimental
validation once it has been performed. Production approval is a separate
action. Approving a new version supersedes the current approval and keeps both
versions in history.

The optional simulation demo is synthetic, clearly labeled, not saved, and not
included in session exports. Simulated and real measurements are never combined
in a fit.

**History** shows past sessions and model versions with their measurement
records, graphs, and approval status. It overlays curves from sessions with the
same identified syringe, hardware configuration, and measurement source in
nominal microsteps and mL. The comparison includes regression coefficients,
repetition counts, volume standard deviations, and water temperatures.

Download raw and grouped-summary CSV, model JSON, and standalone interactive
Plotly HTML from the app. **Download SQLite backup** in **History** creates a
consistent standalone copy of the active database. To restore a backup, stop
the app, retain a separate copy of the existing database, and place the backup at
`data/calibration.db` before restarting. The data directory and SQLite database
files are ignored by Git.

## P1 machine control

Open **Station setup → Machine** and select **Refresh status**
to refresh the read-only status. **Details** shows coordinates for
homed axes at rest. Check the entire homing path from the current toolhead
height, confirm clearance and exclusive control, then click the homing button.
XYZ homing can run while the calibration revision remains a draft.

- **Home all** calls P1's existing `G28` override. The reviewed route homes Y,
  parks at Y359, homes X, parks at X350, then probes Z at X10 Y193 and lowers Z
  by 5 mm. Verify clearance from the starting height through all of those
  moves with the water container, balance and syringe installed.
- **Home X** and **Home Y** use the single-axis branches. Review each route
  explicitly. The other axes must be homed and Z must be at the reviewed
  clearance height. P1's `G28 Z` homes all three axes, so **Home Z** is disabled.
  Syringe homing still requires switch and reference commissioning.
- The app checks the station revision, Moonraker connection and Klipper
  configuration for each request. Keep other printer controls idle. The app holds its
  exclusive motion lease throughout homing and checks the reported homed axes
  after Klipper finishes. After a timeout, inspect the machine and record
  recovery before sending another motion request. [Klipper homing override](https://www.klipper3d.org/Config_Reference.html#homing_override) · [Moonraker printer API](https://moonraker.readthedocs.io/en/stable/external_api/printer/)

On P1, Klipper v0.12 reports a cleared bed mesh as an empty profile name and
`mesh_matrix: [[]]`. Coordinate capture accepts that empty state and reports
the exact blocker if a mesh is active or a required motion command is overridden.
Capture still requires homed axes, a stationary toolhead and the verified
coordinate frame. [Klipper v0.12 bed mesh status](https://github.com/Klipper3d/klipper/blob/v0.12.0/klippy/extras/bed_mesh.py#L215)

## Automated calibration and commissioning

To check the saved route with the toolhead alone, enter the measured XYZ
envelope, safe travel height, direction, speeds and clearance notes in
**Station setup** and select **Validate XYZ route**. This verifies
XYZ motion independently of syringe and balance settings. In **Automated**,
switch off simulation and select **XYZ route test**. Confirm
clearance and select **Run XYZ route**. The worker visits both work heights,
retracts vertically before crossing at travel Z and ends at travel Z. Use
**Preview XYZ route** to inspect the path.

To start from where P1 parks after homing, use **Set home start** in **XYZ route
test**. Verify the straight path to above the water source at the current height
and select **Save home start**. A run can start from that captured point or from
inside the verified station envelope. The entry does not change the station
envelope.

1. In **Automated**, use **Simulation mode** to preview a virtual
   fixture and run the complete workflow without a printer or balance. Enter a
   comma-separated list of whole microsteps and repetitions. The simulator
   models dispensed water and balance noise. Its data stay in a simulation session.
2. In **Station setup**, enter the P1 Moonraker origin and request
   timeout. Use **Refresh status** and **Capture XYZ** to inspect
   Klipper and capture stationary, homed coordinates. These controls are
   read-only. Move or home the P1 separately using its established procedure
   before capturing positions. An optional Moonraker API key is entered per
   browser session and omitted from SQLite and exports.
3. Use **Save draft** to keep a draft while hardware values are
   still unknown. Drafts retain blank fields and can be reopened after restarting
   the app. Saving a draft works offline.
   Enter measured XYZ limits and both station heights, the vertical direction
   away from the containers, the safe travel Z, syringe reference and limits,
   speeds, accelerations and settling times. Document the complete assembly's
   clearance across the validated travel plane and the two station columns.
   The gross load limit must account for the container, available fill volume
   and the rating printed on the installed balance. Enter a conservatively
   verified upper bound in g/mm for the maximum water withdrawn per stroke.
   For a fixed-Y route, set both Y bounds to the measured Y coordinate.
   **Validate full calibration** requires complete settings and operator
   verification. It records the operator's physical inspection and
   a fingerprint of Klipper's configuration. A saved edit or invalidation creates
   an unvalidated revision and clears the previous commissioning evidence for
   future runs. A detected firmware configuration change also blocks live work.
4. With the P1 under exclusive local supervision, switch off simulation and
   select a station movement test. Preview the next segment, confirm the
   fixture and independently verified syringe reference, and authorize that
   movement. Execute and inspect one segment at a time until the work height at
   each station has been reached. Confirm each reached station in **Recorded
   runs**. Bring the carriage back to safe travel Z and run and confirm a dry
   syringe stroke out and back, at least as large as the intended wet strokes.
5. Run **Collect to dispense** from safe travel Z with the container on an untared
   balance and enough water above the source's minimum valid immersion level.
   Enter one verified stroke and authorize the supervised transfer. The app
   checks the route on start and uses the saved source and weighing coordinates.
   **Preview movement** is available for read-only inspection. Confirm the
   observed outcome from its record and record the leakage status at collection.
6. **Repeated calibration** requires confirmed commissioning for the current
   revision and a single wet trial at least as large as the requested strokes.
   Every repetition reads the current gross load and reserves a conservative
   amount of source water. Keep liquid levels, fixture geometry and equipment
   within the validated limits during the run. The same worker executes both
   modes. P1 homing, station movement tests and dry syringe tests work while
   the manual KERN connection is open. Before a wet trial or repeated
   calibration, disconnect the manual balance and close any other serial
   tools so the worker can take over COM6 while operating P1.

The P1 conversion uses 200 full steps per revolution, 16 microsteps per full
step and 1 mm rotation distance. The syringe reference must be physically
verified for each live operation. Where the installed firmware exposes syringe
position, the app checks it against the reference and the commanded targets.
Otherwise the operator must independently establish that the real plunger and
Klipper's coordinate agree, then keep exclusive control. A firmware restart,
motor disable or slip can invalidate this agreement. The app leaves the P1's
homing configuration in place.

The motion worker checks current firmware state, homing, position and limits,
retracts vertically, translates in XY at travel Z, then lowers vertically.
The installed Klipper configuration must allow native G1, M400 and
MANUAL_STEPPER commands with an untransformed absolute coordinate frame and
100% feedrate. Movement scripts wait on M400 and the worker verifies stationary
status and expected position before proceeding. Klipper reports controller
positions and estimated motion. Physical clearance, stepper slip and actual
liquid levels require operator verification. [Moonraker printer API](https://moonraker.readthedocs.io/en/stable/external_api/printer/) · [Klipper command reference](https://www.klipper3d.org/G-Codes.html)

**Pause** and **Software stop** take effect at verified travel checkpoints.
An in-progress wet trial may finish before the stop. Use the physical
emergency stop when immediate intervention is required. A failed operation
ends the run and retains its last phase, readings and error. The worker sends
each movement once. Following a live fault or interrupted run, inspect the
machine and record recovery in **Recorded runs**. Recovery invalidates station
commissioning for the next run. Start a new run after revalidation.

SQLite schema version 2 adds station revisions, run settings, trial phases,
interrupted-trial records and session leakage status. The app migrates existing
SQLite files in place. Successful trials also appear in the existing
measurements, analysis and history views. A run with two distinct valid
movement sizes gets mass and volume regressions, standard deviation error
bars, repeatability and volume residuals. Export trial CSVs and provisional
coefficients from **Recorded runs**, or save the fit to the session for review
in **History**. Transfer duration covers the start of aspiration through the
end of dispensing.

Leakage-unresolved sessions remain experimental even after subsequent repairs.
Their data and provisional models can be exported. Production approval and
approved-model export are blocked for those sessions. Older manual sessions
retain their existing review history and have an unrecorded leakage status.
Simulation and real runs use separate sessions, and history comparisons check
station revisions and equipment settings.

## Tests

Run the automated unit tests without opening a physical serial port:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests use simulation, mock Moonraker HTTP responses, mocked serial data and
temporary SQLite files. The standalone hardware-check scripts remain available
for manual diagnostics.

## Limitations and safety

- The P1's physical syringe reference, station coordinates and travel limits
  require on-site commissioning. The application starts with blank live geometry.
- Raspberry Pi and Tinkerforge integration are deferred.
- The volume model is provisional and valid only over the measured movement
  range and recorded conditions.
- Water density uses the existing pure-water estimate over 0–40 °C; other
  liquids and corrections for evaporation, buoyancy, or container effects are
  not modeled.
- The manual KERN connection belongs to the running app. If you refresh the
  page, the balance remains available in **Manual**. Use **Disconnect**
  there before starting automated weighing or giving COM6 to another tool.
