from __future__ import annotations

import logging
import sqlite3
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from math import isfinite
from random import Random
from threading import Condition, Lock, Thread
from time import monotonic, sleep
from typing import Protocol

from src import automation_storage as repository
from src import storage
from src.balance import Balance, KernBalance, MassMeasurement, SimulatedBalance
from src.calibration import CalibrationSession, create_measurement_record
from src.config import BALANCE
from src.hardware_access import HardwareLease
from src.machine_control import homing_interlock, syringe_motion_attempt
from src.moonraker import (
    MachineStatus,
    Moonraker,
    MoonrakerError,
    MotionBusy,
    UncertainMotion,
    invalidate_syringe_position,
    known_syringe_position,
    record_syringe_position,
    verify_configuration,
    verify_syringe_position,
    verify_xyz_configuration,
)
from src.safety import Move, plan_station, retract, same_position, validate_move
from src.stations import SIMULATION_STATIONS, XYZ, Stations, XYZRoute
from src.syringe import (
    P1_MOTOR_CONFIGURATION,
    MotorConfiguration,
    SyringeStroke,
    steps_for_displacement,
    stroke_for,
)
from src.volume import mass_to_volume_ml

logger = logging.getLogger(__name__)
STATION_TESTS = ("water_move", "balance_move")
LIVE_WEIGHING_RUNS = ("wet_trial", "repeated")
LIVE_SYRINGE_RUNS = ("dry_syringe", *LIVE_WEIGHING_RUNS)


class State(StrEnum):
    IDLE = "IDLE"
    PREFLIGHT = "PREFLIGHT"
    MEASURE_INITIAL_MASS = "MEASURE_INITIAL_MASS"
    MOVE_TO_SOURCE = "MOVE_TO_SOURCE"
    ASPIRATE = "ASPIRATE"
    ASPIRATION_SETTLE = "ASPIRATION_SETTLE"
    RETRACT_FROM_SOURCE = "RETRACT_FROM_SOURCE"
    MOVE_TO_BALANCE = "MOVE_TO_BALANCE"
    DISPENSE = "DISPENSE"
    RETRACT_FROM_BALANCE = "RETRACT_FROM_BALANCE"
    DISPENSING_SETTLE = "DISPENSING_SETTLE"
    MEASURE_FINAL_MASS = "MEASURE_FINAL_MASS"
    CALCULATE_RESULT = "CALCULATE_RESULT"
    SAVE_MEASUREMENT = "SAVE_MEASUREMENT"
    NEXT_REPETITION = "NEXT_REPETITION"
    MOVEMENT_TEST = "MOVEMENT_TEST"
    COMPLETED = "COMPLETED"
    PAUSED = "PAUSED"
    CANCELLED = "CANCELLED"
    FAULT = "FAULT"


@dataclass(frozen=True)
class Request:
    session: CalibrationSession
    kind: str
    steps: tuple[int, ...]
    available_water_g: float
    version: repository.StationVersion | None = None
    authorized: bool = False
    reference_verified: bool = False
    fixture_verified: bool = False
    expected_start: XYZ | None = None
    simulation_fixture: Stations = SIMULATION_STATIONS
    api_key: str = field(default="", repr=False)

    @property
    def stations(self) -> Stations:
        return (
            self.version.validated_stations()
            if self.version
            else self.simulation_fixture
        )

    def validate(self) -> tuple[SyringeStroke, ...]:
        if self.kind not in (
            "simulation",
            *STATION_TESTS,
            "dry_syringe",
            "wet_trial",
            "repeated",
        ):
            raise ValueError("Unknown commissioning stage.")
        if self.kind == "simulation":
            if self.version is not None or self.session.mode != "simulation":
                raise ValueError(
                    "Simulation uses the virtual fixture and simulated balance."
                )
        elif not (
            self.version
            and self.version.firmware_key
            and self.authorized
            and self.fixture_verified
            and self.reference_verified
            and self.session.operator
            and self.session.mode == "real"
            and self.session.leakage_validated is not None
            and self.expected_start is not None
        ):
            raise ValueError(
                "Live work requires validated stations, supervision, verified reference and fixture checks."
            )
        self.stations.validate()
        if self.kind in LIVE_SYRINGE_RUNS and (
            not self.version or not self.version.loaded_syringe_validated
        ):
            raise ValueError(
                "Validate the loaded syringe stroke and dispensing reference in Settings."
            )
        motor = MotorConfiguration.from_session(self.session)
        if self.kind != "simulation" and motor != P1_MOTOR_CONFIGURATION:
            raise ValueError("This worker requires the configured P1 motor conversion.")
        if self.kind in STATION_TESTS:
            return ()
        if not self.steps or len(self.steps) != len(set(self.steps)):
            raise ValueError("Enter distinct calibration movement sizes.")
        if self.kind in ("wet_trial", "dry_syringe") and (
            len(self.steps) != 1 or self.session.repetitions_per_point != 1
        ):
            raise ValueError(
                "This commissioning stage uses one stroke and one repetition."
            )
        strokes = tuple(
            stroke_for(self.stations, steps, motor=motor) for steps in self.steps
        )
        if self.kind != "dry_syringe":
            required = sum(stroke.displacement for stroke in strokes) * (
                self.session.repetitions_per_point * self.stations.max_water_g_per_mm
            )
            if (
                not isfinite(self.available_water_g)
                or self.available_water_g < required
            ):
                raise ValueError(
                    f"At least {required:.4g} g of usable source water is required."
                )
        return strokes


class Motion(Protocol):
    def verify(self, *, reference: bool = False) -> XYZ: ...
    def move(self, move: Move) -> None: ...
    def syringe(self, stroke: SyringeStroke, *, aspiration: bool) -> None: ...


class SimulatedMotion:
    def __init__(self, config: Stations, balance: SimulatedBalance):
        self.config = config
        self.balance = balance
        self.position = (config.source.x, config.source.y, config.travel_z)
        self.plunger = config.controller_reference
        self.mass_g = 20.0
        self.balance.set_mass(self.mass_g)
        self.random = Random(23)

    def verify(self, *, reference: bool = False) -> XYZ:
        if reference and self.plunger != self.config.controller_reference:
            raise RuntimeError("Simulated syringe is away from its reference.")
        return self.position

    def move(self, move: Move) -> None:
        validate_move(self.config, move)
        if move.start != self.position:
            raise RuntimeError("Simulated toolhead position changed.")
        self.position = move.target

    def syringe(self, stroke: SyringeStroke, *, aspiration: bool) -> None:
        expected = (
            self.config.controller_reference if aspiration else stroke.aspiration_target
        )
        if self.plunger != expected:
            raise RuntimeError("Simulated plunger position changed.")
        self.plunger = (
            stroke.aspiration_target if aspiration else stroke.dispense_target
        )
        if not aspiration:
            self.mass_g += (
                stroke.displacement
                * self.config.max_water_g_per_mm
                * self.random.uniform(0.65, 0.75)
            )
            self.balance.set_mass(self.mass_g)


class LiveXYZMotion:
    def __init__(self, client: Moonraker, config: XYZRoute, firmware_key: str):
        self.client = client
        self.config = config
        self.firmware_key = firmware_key
        self.process_id: int | None = None
        self.eventtime = float("-inf")
        self.position: XYZ | None = None

    def _verify_configuration(self, status: MachineStatus) -> None:
        verify_xyz_configuration(self.config, status)

    def _verified_status(self) -> MachineStatus:
        status = self.client.status()
        self._verify_configuration(status)
        if status.firmware_key != self.firmware_key:
            raise MoonrakerError(
                "Firmware/configuration changed. Revalidate the station revision."
            )
        if (
            self.process_id is not None and self.process_id != status.process_id
        ) or status.eventtime <= self.eventtime:
            raise MoonrakerError(
                "Klipper restarted or reported stale state. The reference is invalid."
            )
        if self.position is not None and not same_position(self.position, status.xyz):
            raise MoonrakerError(
                "Toolhead position changed outside the validated movement sequence."
            )
        self.position = status.xyz
        self.process_id = status.process_id
        self.eventtime = status.eventtime
        return status

    def verify(self, *, reference: bool = False) -> XYZ:
        return self._verified_status().xyz

    def move(self, move: Move) -> None:
        if not same_position(self.verify(), move.start):
            raise MoonrakerError(
                "The live toolhead is outside the planned movement start."
            )
        self.client.move_xyz(self.config, move)
        self.position = move.target
        self._after_motion()

    def _after_motion(self) -> None:
        deadline = monotonic() + self.client.timeout_s
        try:
            while True:
                try:
                    self.verify()
                    return
                except MotionBusy:
                    # Klipper's idle status can trail M400. Poll read-only status.
                    if monotonic() >= deadline:
                        raise
                    sleep(0.1)
        except (ValueError, MoonrakerError) as error:
            raise UncertainMotion(
                f"Could not verify completed movement: {error}"
            ) from error


class LiveMotion(LiveXYZMotion):
    config: Stations

    def __init__(
        self,
        client: Moonraker,
        version: repository.StationVersion,
        *,
        require_prepared: bool = False,
        dry_syringe: bool = False,
    ):
        config = version.validated_stations()
        assert version.firmware_key is not None
        super().__init__(client, config, version.firmware_key)
        self.plunger = config.controller_reference
        self.telemetry = False
        self.motor_was_enabled = False
        self.loaded_syringe_validated = version.loaded_syringe_validated
        self.connection = version.connection
        self.require_prepared = require_prepared
        self.dry_syringe = dry_syringe
        self.verifying_stroke = False
        self.tracked_run: bool | None = None
        self.syringe_status: MachineStatus | None = None

    def _verify_configuration(self, status: MachineStatus) -> None:
        verify_configuration(self.config, status)

    def verify(self, *, reference: bool = False) -> XYZ:
        status = self._verified_status()
        if reference:
            position = known_syringe_position(self.connection, status)
            if self.require_prepared and position != self.config.controller_reference:
                raise MoonrakerError(
                    "Move the homed syringe to its dispensing reference before starting calibration."
                )
            if self.tracked_run is None:
                self.tracked_run = position is not None
        if (
            self.require_prepared
            and not self.verifying_stroke
            and (known_syringe_position(self.connection, status) != self.plunger)
        ):
            raise MoonrakerError(
                "The commanded syringe position is uncertain. Home and prepare the syringe."
            )
        if self.tracked_run and (
            status.syringe_enabled is not True
            or not status.syringe_home_state
            or status.syringe_home_state[0] != 1
        ):
            raise MoonrakerError(
                "Syringe homing or motor state was lost during calibration."
            )
        if self.telemetry and status.syringe_position is None:
            raise MoonrakerError("Syringe position telemetry disappeared.")
        if self.motor_was_enabled and status.syringe_enabled is False:
            raise MoonrakerError(
                "Syringe motor was disabled. The physical reference must be inspected."
            )
        verify_syringe_position(status, self.plunger)
        if reference and self.plunger != self.config.controller_reference:
            raise MoonrakerError(
                "Syringe is away from its independently verified reference."
            )
        self.telemetry = status.syringe_position is not None
        self.motor_was_enabled |= status.syringe_enabled is True
        self.syringe_status = status
        return status.xyz

    def verify_syringe_start(self, stroke: SyringeStroke, *, aspiration: bool) -> None:
        if not self.loaded_syringe_validated:
            raise ValueError(
                "Validate the loaded syringe stroke and dispensing reference before movement."
            )
        position = self.verify()
        assert self.syringe_status is not None
        tracked = known_syringe_position(
            self.connection, self.syringe_status, aspirated_only=not aspiration
        )
        if tracked != self.plunger:
            raise MoonrakerError(
                "A verified syringe position is required for this stroke."
            )
        station = self.config.source if aspiration else self.config.balance
        if self.dry_syringe:
            if canonical_position(self.config, position)[2] != self.config.travel_z:
                raise MoonrakerError(
                    "Dry syringe strokes require the validated travel height."
                )
        elif not same_position(position, station.work):
            raise MoonrakerError(
                "Move to the verified collection point before aspirating."
                if aspiration
                else "Move to the verified weighing point before dispensing."
            )
        if self.plunger != (
            self.config.controller_reference if aspiration else stroke.aspiration_target
        ):
            raise MoonrakerError(
                "Syringe start position does not match the planned stroke."
            )

    def syringe(self, stroke: SyringeStroke, *, aspiration: bool) -> None:
        self.verify_syringe_start(stroke, aspiration=aspiration)
        target = stroke.aspiration_target if aspiration else stroke.dispense_target
        self.client.move_syringe(self.config, target, aspiration=aspiration)
        self.plunger = target
        # A synchronized stroke should leave the motor holding if Klipper exposes enable status.
        self.motor_was_enabled = True
        self.verifying_stroke = True
        try:
            self._after_motion()
        finally:
            self.verifying_stroke = False
        assert self.syringe_status is not None
        record_syringe_position(
            self.connection, self.syringe_status, target, aspirated=aspiration
        )
        if known_syringe_position(self.connection, self.syringe_status) != target:
            raise UncertainMotion(
                "Could not confirm the commanded syringe position after the stroke."
            )


def manual_syringe_stroke(
    version: repository.StationVersion, displacement: float, *, aspiration: bool
) -> MachineStatus:
    with HardwareLease(automation=True), Moonraker(version.connection) as client:
        if version != repository.current_stations():
            raise ValueError(
                "The station settings changed. Refresh before moving the syringe."
            )
        block, attempt = homing_interlock()
        if block or attempt:
            raise ValueError(
                block or "Recover the outstanding syringe motion before proceeding."
            )
        motion = LiveMotion(client, version, require_prepared=True)
        if not version.loaded_syringe_validated:
            raise ValueError("Validate the loaded syringe limits in Settings.")
        status = motion._verified_status()
        motor = MotorConfiguration.from_klipper(status.syringe_settings)
        position = known_syringe_position(
            version.connection, status, aspirated_only=not aspiration
        )
        if aspiration and position != motion.config.controller_reference:
            raise MoonrakerError(
                "Prepare the homed syringe at its dispensing reference before aspirating."
            )
        if position is None:
            raise MoonrakerError(
                "Dispensing requires a verified aspiration with position tracking intact."
            )
        if not aspiration:
            displacement = motion.config.controller_reference - position
        stroke = stroke_for(
            motion.config, steps_for_displacement(displacement, motor), motor=motor
        )
        motion.plunger = position
        motion.verify_syringe_start(stroke, aspiration=aspiration)
        with syringe_motion_attempt(
            version, status, "aspiration" if aspiration else "dispensing"
        ):
            motion.syringe(stroke, aspiration=aspiration)
        assert motion.syringe_status is not None
        return motion.syringe_status


def canonical_position(config: XYZRoute, position: XYZ) -> XYZ:
    for station in (config.source, config.balance):
        for point in (
            station.work,
            station.approach,
            (station.x, station.y, config.travel_z),
        ):
            if same_position(position, point):
                return point
    travel = (*position[:2], config.travel_z)
    return travel if same_position(position, travel) else position


def preview(config: XYZRoute, start: XYZ) -> dict[str, tuple[Move, ...]]:
    start = canonical_position(config, start)
    return {
        "Move to water source": plan_station(config, start, config.source),
        "Retract from water source": retract(config, config.source.work),
        "Move to balance": plan_station(
            config,
            (config.source.x, config.source.y, config.travel_z),
            config.balance,
        ),
        "Retract from balance": retract(config, config.balance.work),
    }


def station_test_plan(config: Stations, start: XYZ, kind: str) -> tuple[Move, ...]:
    station = config.source if kind == "water_move" else config.balance
    start = canonical_position(config, start)
    return (
        retract(config, start)
        if start == station.work
        else plan_station(config, start, station)
    )


@contextmanager
def _hardware(request: Request):
    with ExitStack() as stack:
        balance: Balance | None = None
        if request.kind == "simulation":
            simulator = SimulatedBalance(seed=23)
            balance = simulator
            motion: Motion = SimulatedMotion(request.stations, simulator)
        else:
            assert request.version is not None
            client = stack.enter_context(
                Moonraker(request.version.connection, request.api_key)
            )
            motion = LiveMotion(
                client,
                request.version,
                require_prepared=request.kind in LIVE_SYRINGE_RUNS,
                dry_syringe=request.kind == "dry_syringe",
            )
            if request.kind in LIVE_WEIGHING_RUNS:
                balance = KernBalance(
                    port=BALANCE.port,
                    baudrate=BALANCE.baudrate,
                    timeout=BALANCE.timeout_s,
                )
        if balance:
            stack.callback(balance.disconnect)
            balance.connect()
        yield motion, balance


class Cancelled(Exception):
    pass


class Run:
    def __init__(
        self, run_id: str, request: Request, strokes: tuple[SyringeStroke, ...]
    ):
        self.run_id = run_id
        self.request = request
        self.strokes = strokes
        self.condition = Condition()
        self.state = State.IDLE
        self.log: deque[str] = deque(maxlen=200)
        self.trial = self.repetition = self.completed = 0
        self.total = len(strokes) * request.session.repetitions_per_point
        if request.kind == "dry_syringe":
            self.total = 1
        self.latest_mass_g: float | None = None
        self.pausing = self.stopping = False
        self.finished = False
        self.balance_connected = False
        self.printer_ready = False
        self.thread: Thread

    def snapshot(self) -> dict:
        with self.condition:
            return {
                "state": self.state,
                "trial": self.trial,
                "repetition": self.repetition,
                "completed": self.completed,
                "total": self.total,
                "log": list(self.log),
                "mass": self.latest_mass_g,
                "pausing": self.pausing,
                "stopping": self.stopping,
                "finished": self.finished,
                "balance_connected": self.balance_connected,
                "printer_ready": self.printer_ready,
            }

    def control(self, action: str) -> None:
        with self.condition:
            if self.finished:
                return
            if action == "stop":
                self.stopping = True
            elif action == "pause":
                self.pausing = True
            elif action == "resume":
                self.pausing = False
            self.condition.notify_all()

    def transition(
        self, state: State, *, save: bool = False, message: str = "", **fields
    ) -> None:
        if save:
            repository.update_trial(self.run_id, self.trial, state, **fields)
        with self.condition:
            self.state = state
            self.log.append(f"{state} {message}".strip())

    def checkpoint(self, motion: Motion) -> None:
        config = self.request.stations
        while True:
            position = canonical_position(config, motion.verify(reference=True))
            config.check_xyz(position)
            if self.request.kind == "dry_syringe" and position[2] != config.travel_z:
                raise ValueError(
                    "Dry syringe tests must start at the validated travel height."
                )
            retract(config, position)
            with self.condition:
                if self.stopping:
                    raise Cancelled("Software stop at a verified travel checkpoint.")
                if not self.pausing:
                    return
                if self.state != State.PAUSED:
                    self.transition(State.PAUSED)
                self.condition.wait(timeout=1)

    @staticmethod
    def _settle(motion: Motion, duration: float) -> None:
        deadline = monotonic() + duration
        while (remaining := deadline - monotonic()) > 0:
            sleep(min(remaining, 1))
            motion.verify()

    def _read(self, balance: Balance) -> MassMeasurement:
        session = self.request.session
        reading = balance.read_stable_mass(
            required_readings=session.required_stable_readings,
            tolerance_mg=session.stability_tolerance_mg,
            timeout=session.measurement_timeout_s,
        )
        if not reading.stable or not isfinite(reading.mass_g) or reading.mass_g < 0:
            raise ValueError(
                "Expected a finite stable gross mass with the balance untared."
            )
        if reading.simulated != (self.request.kind == "simulation"):
            raise ValueError("Balance source does not match the run mode.")
        with self.condition:
            self.latest_mass_g = reading.mass_g
        return reading

    @staticmethod
    def _moves(motion: Motion, moves: tuple[Move, ...]) -> None:
        for move in moves:
            motion.move(move)

    def _trial(
        self, motion: Motion, balance: Balance, stroke: SyringeStroke, remaining: float
    ) -> float:
        config = self.request.stations
        session = self.request.session
        reserve = stroke.displacement * config.max_water_g_per_mm
        self.transition(State.MEASURE_INITIAL_MASS, save=True)
        initial = self._read(balance)
        self.transition(State.PREFLIGHT, save=True, initial=initial.mass_g)
        margin = session.stability_tolerance_mg / 1000
        if remaining < reserve:
            raise ValueError("Insufficient usable source water for this stroke.")
        if initial.mass_g + reserve + margin > config.max_load_g:
            raise ValueError(
                "Insufficient remaining gross weighing-container capacity for this stroke."
            )
        self.checkpoint(motion)
        start = motion.verify(reference=True)
        paths = preview(config, start)
        self.transition(State.MOVE_TO_SOURCE, save=True)
        self._moves(motion, paths["Move to water source"])
        self.transition(State.ASPIRATE, save=True)
        transfer_start = monotonic()
        motion.syringe(stroke, aspiration=True)
        self.transition(State.ASPIRATION_SETTLE, save=True)
        self._settle(motion, config.aspiration_settle)
        self.transition(State.RETRACT_FROM_SOURCE, save=True)
        self._moves(motion, paths["Retract from water source"])
        self.transition(State.MOVE_TO_BALANCE, save=True)
        self._moves(motion, paths["Move to balance"])
        self.transition(State.DISPENSE, save=True)
        motion.syringe(stroke, aspiration=False)
        self.transition(
            State.RETRACT_FROM_BALANCE, save=True, transfer=monotonic() - transfer_start
        )
        self._moves(motion, paths["Retract from balance"])
        self.transition(State.DISPENSING_SETTLE, save=True)
        self._settle(motion, config.dispensing_settle)
        self.transition(State.MEASURE_FINAL_MASS, save=True)
        motion.verify(reference=True)
        final = self._read(balance)
        net_g = final.mass_g - initial.mass_g
        self.transition(
            State.CALCULATE_RESULT,
            save=True,
            final=final.mass_g,
            net_mass_mg=net_g * 1000,
            volume_ml=mass_to_volume_ml(net_g, session.water_temperature_c)
            if net_g > 0
            else None,
        )
        if final.mass_g > config.max_load_g or net_g > reserve + margin:
            raise ValueError(
                "Observed load exceeded the validated gross or per-stroke limit."
            )
        record = create_measurement_record(
            session,
            movement=stroke.microsteps,
            movement_unit="microsteps",
            repetition=self.repetition,
            initial=initial,
            final=final,
            notes=f"Automated run {self.run_id}",
        )
        self.transition(State.SAVE_MEASUREMENT, save=True, record=record)
        with self.condition:
            self.completed += 1
        self.transition(State.NEXT_REPETITION)
        return max(0.0, remaining - reserve)

    def _work(self, motion: Motion, balance: Balance | None) -> None:
        config = self.request.stations
        start = motion.verify(reference=True)
        if self.request.expected_start is not None and not same_position(
            start, self.request.expected_start
        ):
            raise ValueError(
                "The live start position changed after preview. Inspect and plan again."
            )
        with self.condition:
            self.printer_ready = True
            self.balance_connected = balance is not None
        if self.request.kind in STATION_TESTS:
            steps = station_test_plan(config, start, self.request.kind)
            if not steps:
                raise ValueError(
                    "No station movement is available from the current position."
                )
            with self.condition:
                if self.stopping:
                    raise Cancelled("Stopped before the movement test.")
            step = steps[0]
            self.transition(
                State.MOVEMENT_TEST, message=f"{step.start} to {step.target}"
            )
            motion.move(step)
            station = (
                config.source if self.request.kind == "water_move" else config.balance
            )
            if step.target != station.work:
                # Single-segment records contribute evidence only upon reaching work height.
                self.transition(
                    State.MOVEMENT_TEST,
                    message="Segment complete; continue the staged moves.",
                )
                return
            repository.mark_station_reached(self.run_id)
            return
        if self.request.kind == "dry_syringe":
            self.checkpoint(motion)
            self.transition(
                State.MOVEMENT_TEST, message="Dry syringe stroke out and back."
            )
            motion.syringe(self.strokes[0], aspiration=True)
            motion.syringe(self.strokes[0], aspiration=False)
            with self.condition:
                self.completed = 1
            return
        assert balance is not None
        remaining = self.request.available_water_g
        for stroke in self.strokes:
            for repetition in range(1, self.request.session.repetitions_per_point + 1):
                self.checkpoint(motion)
                with self.condition:
                    self.trial += 1
                    self.repetition = repetition
                repository.begin_trial(self.run_id, self.trial, repetition, stroke)
                remaining = self._trial(motion, balance, stroke, remaining)
        with self.condition:
            if self.stopping:
                raise Cancelled(
                    "Software stop after the final trial cleared the balance."
                )

    def execute(self) -> None:
        status, message = State.COMPLETED, None
        self.transition(State.PREFLIGHT)
        try:
            with _hardware(self.request) as (motion, balance):
                self._work(motion, balance)
        except Cancelled as error:
            status, message = State.CANCELLED, str(error)
        except Exception as error:
            logger.exception("Calibration run %s failed", self.run_id)
            status, message = State.FAULT, str(error)
        try:
            repository.finish_run(self.run_id, status.lower(), message)
        except Exception:
            logger.exception("Could not finalize run %s", self.run_id)
            status, message = (
                State.FAULT,
                "Database finalization failed. Inspect and recover the unfinished run.",
            )
        finally:
            if status == State.COMPLETED and len(self.strokes) >= 2:
                try:
                    storage.save_model(self.request.session.session_id)
                except (OSError, sqlite3.Error, ValueError) as error:
                    message = f"Measurements saved. No provisional fit saved. {error}"
            if status != State.COMPLETED and self.request.version:
                invalidate_syringe_position(self.request.version.connection)
            self.transition(status, message=message or "")
            with self.condition:
                self.finished = True
                self.balance_connected = self.printer_ready = False


class Worker:
    def __init__(self) -> None:
        self._lock = Lock()
        self.current: Run | None = None

    @property
    def active(self) -> bool:
        return self.current is not None and self.current.thread.is_alive()

    def start(self, request: Request) -> Run:
        strokes = request.validate()
        with self._lock, ExitStack() as leases:
            if self.active:
                raise ValueError("A calibration worker is already running.")
            leases.enter_context(HardwareLease(automation=True))
            if request.kind in LIVE_WEIGHING_RUNS:
                leases.enter_context(HardwareLease())
            steps = tuple(stroke.microsteps for stroke in strokes)
            run_id = repository.create_run(
                request.session,
                request.kind,
                request.version,
                {
                    "steps": steps,
                    "available_water_g": request.available_water_g,
                    "stations": asdict(request.stations),
                    "start_xyz": request.expected_start,
                },
                max(steps, default=0),
            )
            run = Run(run_id, request, strokes)
            self.current = run
            worker_leases = leases.pop_all()

            def execute():
                with worker_leases:
                    run.execute()

            run.thread = Thread(target=execute, name="calibration-worker", daemon=True)
            try:
                run.thread.start()
            except Exception:
                worker_leases.close()
                repository.finish_run(run_id, "fault", "Worker could not start.")
                raise
            return run

    def recover(self, run_id: str, operator: str) -> None:
        with self._lock:
            if self.active:
                raise ValueError("Wait for the worker to stop before recovery.")
            with HardwareLease(automation=True):
                repository.recover_run(run_id, operator)


worker = Worker()
