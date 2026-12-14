from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from math import dist, isclose, isfinite
from threading import Lock
from time import monotonic, sleep
from typing import Self
from urllib.parse import urlsplit

import httpx

from src.safety import Move, same_position, validate_move
from src.stations import XYZ, Stations, SyringePreparation, XYZRoute
from src.syringe import P1_MOTOR_CONFIGURATION, MotorConfiguration

STEPPER = "manual_stepper syringe"
SYRINGE_HOME_MACRO = "HOME_SYRINGE"
SYRINGE_HOME_OBJECT = f"gcode_macro {SYRINGE_HOME_MACRO}"
SYRINGE_HOME_POSITION = 1.0
# 47 revolutions at 0.5 rev/s takes 94 s before acceleration and retraction.
SYRINGE_HOMING_READ_TIMEOUT_S = 180
SYRINGE_HOMING_MODE = "syringe"
SYRINGE_PREPARATION_MODE = "syringe preparation"
HOMING_COMMANDS = {"XYZ": "G28", "X": "G28 X", "Y": "G28 Y"}
HOMING_READ_TIMEOUT_S = {"XYZ": 720, "X": 120, "Y": 120}

# The effective [homing_override] read from P1 parks Y at 359, X at 350, and
# probes Z from X10 Y193. Any change to that script requires a new review.
P1_OVERRIDE_SHA256 = "2b7b5f5cdd33407b57cec4e07ecf87b3443fe6d8e9137380514dd1a9966b49c6"
MOTION_OVERRIDES = {"gcode_macro g1", "gcode_macro m400", "gcode_macro manual_stepper"}
HOMING_OVERRIDES = {
    f"gcode_macro {command}" for command in ("g0", "g4", "g28", "g90", "g91")
}
TRANSFORMS = {"skew_correction", "bed_tilt", "z_thermal_adjust"}


class MoonrakerError(RuntimeError):
    pass


class UncertainMotion(MoonrakerError):
    pass


class MotionBusy(MoonrakerError):
    pass


@dataclass(frozen=True)
class Connection:
    url: str
    timeout_s: float = 10

    def validate(self) -> None:
        parsed = urlsplit(self.url)
        port = parsed.port
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("", "/")
            or port == 0
            or any(character.isspace() for character in self.url)
        ):
            raise ValueError(
                "Enter a Moonraker HTTP(S) origin, such as http://printer:7125."
            )
        if not isfinite(self.timeout_s) or not 1 <= self.timeout_s <= 300:
            raise ValueError("Moonraker timeout must be between 1 and 300 seconds.")


@dataclass(frozen=True)
class MachineStatus:
    state: str
    message: str
    homed_axes: str
    xyz: XYZ
    live_xyz: XYZ
    gcode_xyz: XYZ
    min_xyz: XYZ
    max_xyz: XYZ
    idle: bool
    absolute: bool
    speed_factor: float
    syringe_position: float | None
    syringe_enabled: bool | None
    firmware_key: str
    process_id: int
    eventtime: float
    syringe_settings: dict
    printer_settings: dict
    activity: str = "Unknown"
    capture_blockers: tuple[str, ...] = ()
    homing_profile: str | None = None
    syringe_home_state: tuple[int, float] | None = None
    syringe_home_object: str = SYRINGE_HOME_OBJECT
    homing_origin: XYZ = (0, 0, 0)
    g90_overridden: bool = False

    def verify_capture_frame(self) -> None:
        if self.capture_blockers:
            raise MoonrakerError(
                "Klipper coordinate transform or command override: "
                + "; ".join(self.capture_blockers)
            )

    def verify_stationary(self) -> None:
        self.verify_capture_frame()
        if self.state != "ready":
            raise MoonrakerError(f"Klipper {self.state}: {self.message}")
        if not set("xyz").issubset(self.homed_axes):
            raise MoonrakerError("Klipper must report X, Y and Z homed.")
        if not self.idle or not same_position(self.xyz, self.live_xyz):
            raise MotionBusy(
                "Klipper must report a stationary toolhead outside an active job."
            )
        self.verify_gcode_frame()

    def verify_gcode_frame(self, *, require_absolute: bool = True) -> None:
        issues = []
        if require_absolute and not self.absolute:
            issues.append(
                "Klipper is in relative XYZ mode. Set absolute mode with G90."
            )
        if self.homing_origin != (0, 0, 0):
            issues.append(
                f"Klipper reports a nonzero XYZ homing origin of {self.homing_origin} mm."
            )
        if not same_position(self.xyz, self.gcode_xyz):
            issues.append(
                f"G-code XYZ {self.gcode_xyz} mm differs from toolhead XYZ {self.xyz} mm."
            )
        if self.speed_factor != 1:
            issues.append(
                f"Klipper reports a speed override of {self.speed_factor * 100}%. "
                "Restore 100% with M220 S100."
            )
        if issues:
            raise MoonrakerError(" ".join(issues))


def _syringe_home_state(values: object) -> tuple[int, float] | None:
    if not isinstance(values, dict):
        return None
    homed, position = values.get("homed"), values.get("position")
    if (
        type(homed) is not int
        or homed not in (0, 1)
        or type(position) not in (int, float)
        or not isfinite(position)
    ):
        return None
    return homed, float(position)


@dataclass(frozen=True)
class SyringePosition:
    commanded: float
    process_id: int
    firmware_key: str
    eventtime: float
    reported: bool
    home_object: str

    def matches_observation(
        self,
        enabled: bool | None,
        home_state: tuple[int, float] | None,
        reported_position: float | None,
    ) -> bool:
        return (
            enabled is True
            and home_state == (1, SYRINGE_HOME_POSITION)
            and (
                (reported_position is None and not self.reported)
                or (
                    reported_position is not None
                    and isclose(
                        reported_position, self.commanded, abs_tol=0.0001, rel_tol=0
                    )
                )
            )
        )


@dataclass(frozen=True)
class MachineReadout:
    live_xyz: XYZ
    homed_axes: str
    stationary: bool
    syringe_position: float | None


_syringe_positions: dict[str, SyringePosition] = {}
_syringe_position_lock = Lock()


def invalidate_syringe_position(connection: Connection) -> None:
    with _syringe_position_lock:
        _syringe_positions.pop(connection.url.rstrip("/"), None)


def syringe_tracking_active(connection: Connection) -> bool:
    with _syringe_position_lock:
        return connection.url.rstrip("/") in _syringe_positions


def record_syringe_position(
    connection: Connection, status: MachineStatus, commanded: float
) -> None:
    verify_syringe_position(status, commanded)
    if status.syringe_enabled is True and status.syringe_home_state == (
        1,
        SYRINGE_HOME_POSITION,
    ):
        with _syringe_position_lock:
            _syringe_positions[connection.url.rstrip("/")] = SyringePosition(
                commanded,
                status.process_id,
                status.firmware_key,
                status.eventtime,
                status.syringe_position is not None,
                status.syringe_home_object,
            )


def known_syringe_position(
    connection: Connection, status: MachineStatus
) -> float | None:
    key = connection.url.rstrip("/")
    with _syringe_position_lock:
        tracked = _syringe_positions.get(key)
        if tracked is None:
            return None
        if (
            status.process_id == tracked.process_id
            and status.eventtime < tracked.eventtime
        ):
            return None
        if (
            status.state != "ready"
            or status.process_id != tracked.process_id
            or status.firmware_key != tracked.firmware_key
            or not tracked.matches_observation(
                status.syringe_enabled,
                status.syringe_home_state,
                status.syringe_position,
            )
        ):
            _syringe_positions.pop(key, None)
            return None
        return tracked.commanded


def _xyz(values) -> XYZ:
    x, y, z = (float(value) for value in values[:3])
    if not all(map(isfinite, (x, y, z))):
        raise ValueError("Invalid XYZ response.")
    return x, y, z


def _toolhead_idle(status: dict, toolhead: dict, motion: dict) -> bool:
    return (
        isclose(motion["live_velocity"], 0.0, abs_tol=1e-9)
        and toolhead["estimated_print_time"] >= toolhead["print_time"]
        and status["idle_timeout"]["state"] in ("Idle", "Ready")
        and status.get("print_stats", {}).get("state") not in ("printing", "paused")
        and status.get("virtual_sdcard", {}).get("is_active") is not True
    )


def _reported_syringe_position(status: dict) -> float | None:
    position = status.get(STEPPER, {}).get("position")
    if position is None:
        return None
    position = float(position)
    if not isfinite(position):
        raise ValueError("Invalid syringe position.")
    return position


def _capture_blockers(
    status: dict, sections: dict, bed_mesh_expected: bool
) -> tuple[str, ...]:
    blockers = [
        f"[{section}] is configured" for section in sorted(sections.keys() & TRANSFORMS)
    ]
    blockers.extend(
        f"[{section}] overrides {section.split()[-1].upper()}"
        for section in sorted(sections.keys() & MOTION_OVERRIDES)
    )
    if bed_mesh_expected:
        mesh = status.get("bed_mesh", {})
        profile = mesh.get("profile_name")
        # Klipper v0.12 reports [[]] when its mesh is cleared. Named profiles
        # and matrices containing samples still block toolhead motion.
        matrix = mesh.get("mesh_matrix")
        if profile:
            blockers.append(f"[bed_mesh] reports active profile {profile!r}")
        elif matrix not in ([], [[]]):
            detail = (
                "an active unnamed mesh"
                if isinstance(matrix, list)
                and all(isinstance(row, list) and row for row in matrix)
                else "an unrecognized mesh matrix"
            )
            blockers.append(f"[bed_mesh] reports {detail}")
    return tuple(blockers)


def _homing_profile(sections: dict, settings: dict) -> str | None:
    override = sections.get("homing_override", {})
    if sections.keys() & (HOMING_OVERRIDES | {"safe_z_home"}):
        return None
    if set(override) != {"axes", "gcode"} or override["axes"] != "xyz":
        return None
    script = "\n".join(
        line.strip() for line in override["gcode"].splitlines() if line.strip()
    )
    if hashlib.sha256(script.encode()).hexdigest() != P1_OVERRIDE_SHA256:
        return None
    if not all(
        settings.get(f"stepper_{axis}", {}).get("homing_positive_dir") is True
        for axis in "xyz"
    ):
        return None
    if settings["stepper_z"].get("endstop_pin") != "probe:z_virtual_endstop":
        return None
    return "P1 top homing"


def verify_homing_start(
    status: MachineStatus, axes: str, partial_clearance_z: float | None = None
) -> None:
    # Full homing delegates to Klipper's configured G28. Partial homing needs the P1 profile.
    if axes not in HOMING_COMMANDS or (axes != "XYZ" and status.homing_profile is None):
        raise MoonrakerError("This homing command has no reviewed Klipper route.")
    if status.state != "ready":
        raise MoonrakerError(f"Klipper {status.state}: {status.message}")
    if not status.idle:
        raise MotionBusy("Klipper must be idle and outside an active or paused job.")
    status.verify_capture_frame()
    status.verify_gcode_frame(require_absolute=False)
    if not status.absolute and status.g90_overridden:
        raise MoonrakerError(
            "Klipper is in relative XYZ mode and G90 is overridden. Review the G90 macro before automatic homing."
        )
    if axes != "XYZ" and (
        not (set("xyz") - {axes.lower()}).issubset(status.homed_axes)
        or partial_clearance_z is None
        or not isfinite(partial_clearance_z)
        or not status.min_xyz[2] <= partial_clearance_z <= status.max_xyz[2]
        or not same_position(status.xyz, status.live_xyz)
        or not isclose(status.xyz[2], partial_clearance_z, abs_tol=0.0001, rel_tol=0)
    ):
        raise MoonrakerError(
            "Single-axis homing requires the other axes homed and Z at the reviewed clearance height."
        )


class Moonraker:
    def __init__(
        self,
        connection: Connection,
        api_key: str = "",
        *,
        transport: httpx.BaseTransport | None = None,
    ):
        connection.validate()
        self.connection = connection
        self._http = httpx.Client(
            base_url=connection.url,
            timeout=connection.timeout_s,
            trust_env=False,
            transport=transport,
            headers={"X-Api-Key": api_key} if api_key else {},
        )
        self.timeout_s = connection.timeout_s

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self._http.close()

    def _request(self, method: str, path: str, **kwargs):
        try:
            response = self._http.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()["result"]
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as error:
            raise MoonrakerError(
                f"Moonraker request failed at {path}: {type(error).__name__}."
            ) from error

    def _read_object(self, path: str) -> dict:
        result = self._request("GET", path)
        if not isinstance(result, dict):
            raise MoonrakerError(f"Unexpected Moonraker response at {path}.")
        return result

    def connectivity(self) -> dict:
        return self._read_object("/server/info")

    def readiness(self) -> dict:
        return self._read_object("/printer/info")

    def syringe_motor_configuration(self) -> MotorConfiguration:
        try:
            info = self.readiness()
            if info.get("state") != "ready":
                raise MoonrakerError(
                    f"Klipper is {info.get('state', 'unavailable')}. Check the printer and refresh configuration."
                )
            result = self._read_object("/printer/objects/query?configfile=settings")
        except MoonrakerError as error:
            if isinstance(error.__cause__, httpx.TimeoutException):
                raise MoonrakerError(
                    "Moonraker timed out. Check the printer connection or increase Request timeout in Station setup."
                ) from error.__cause__
            if isinstance(error.__cause__, httpx.TransportError):
                raise MoonrakerError(
                    "Moonraker is unreachable. Check the printer and the URL in Station setup."
                ) from error.__cause__
            raise
        try:
            settings = result["status"]["configfile"]["settings"]
            motor = settings.get(STEPPER, {})
        except (KeyError, TypeError, AttributeError) as error:
            raise MoonrakerError(
                "Moonraker did not return Klipper's effective configuration."
            ) from error
        return MotorConfiguration.from_klipper(motor)

    def status(self) -> MachineStatus:
        result = self.machine_status()
        result.verify_capture_frame()
        return result

    def live_readout(self, *, observe_syringe: bool) -> MachineReadout | None:
        key = self.connection.url.rstrip("/")
        with _syringe_position_lock:
            tracked = _syringe_positions.get(key) if observe_syringe else None
        objects = {
            "webhooks": ["state"],
            "toolhead": ["homed_axes"],
            "motion_report": ["live_position"],
        }
        if tracked is not None:
            objects["toolhead"] += ["position", "print_time", "estimated_print_time"]
            objects["motion_report"].append("live_velocity")
            objects.update(
                {
                    "idle_timeout": ["state"],
                    "print_stats": ["state"],
                    "virtual_sdcard": ["is_active"],
                    "stepper_enable": ["steppers"],
                    STEPPER: ["position"],
                    tracked.home_object: ["homed", "position"],
                }
            )
        try:
            result = self._request(
                "POST", "/printer/objects/query", json={"objects": objects}
            )
            status = result["status"]
            ready = status["webhooks"]["state"] == "ready"
            toolhead = status["toolhead"]
            motion = status["motion_report"]
            homed_axes = toolhead["homed_axes"]
            if not isinstance(homed_axes, str):
                raise TypeError("Invalid homed axes response.")
            live_xyz = _xyz(motion["live_position"])
            stationary = False
            position = None
            if tracked is not None:
                eventtime = float(result["eventtime"])
                if not isfinite(eventtime):
                    raise ValueError("Invalid Klipper event time.")
                stationary = _toolhead_idle(status, toolhead, motion) and same_position(
                    live_xyz, _xyz(toolhead["position"])
                )
                valid = ready and tracked.matches_observation(
                    status.get("stepper_enable", {}).get("steppers", {}).get(STEPPER),
                    _syringe_home_state(status.get(tracked.home_object)),
                    _reported_syringe_position(status),
                )
                with _syringe_position_lock:
                    if _syringe_positions.get(key) is tracked:
                        if valid and eventtime >= tracked.eventtime:
                            position = tracked.commanded
                        else:
                            _syringe_positions.pop(key, None)
            return (
                MachineReadout(live_xyz, homed_axes, stationary, position)
                if ready
                else None
            )
        except (
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            MoonrakerError,
        ) as error:
            with _syringe_position_lock:
                if tracked is not None and _syringe_positions.get(key) is tracked:
                    _syringe_positions.pop(key, None)
            raise MoonrakerError(
                "Klipper did not report usable live position data."
            ) from error

    def machine_status(self) -> MachineStatus:
        info = self.readiness()
        if info.get("state") != "ready":
            invalidate_syringe_position(self.connection)
            raise MoonrakerError(
                f"Klipper {info.get('state')}: {info.get('state_message', '')}"
            )
        available = self._read_object("/printer/objects/list").get("objects")
        if not isinstance(available, list):
            raise MoonrakerError("Klipper did not return its list of status objects.")
        objects = {
            "webhooks": ["state", "state_message"],
            "toolhead": [
                "position",
                "homed_axes",
                "axis_minimum",
                "axis_maximum",
                "print_time",
                "estimated_print_time",
            ],
            "motion_report": ["live_position", "live_velocity"],
            "gcode_move": [
                "gcode_position",
                "absolute_coordinates",
                "speed_factor",
                "homing_origin",
            ],
            "idle_timeout": ["state"],
            "configfile": ["config", "settings"],
        }
        for optional in (
            STEPPER,
            "stepper_enable",
            "print_stats",
            "bed_mesh",
            "virtual_sdcard",
        ):
            if optional in available:
                objects[optional] = None
        home_object = next(
            (
                name
                for name in available
                if isinstance(name, str) and name.lower() == SYRINGE_HOME_OBJECT.lower()
            ),
            None,
        )
        if home_object is not None:
            objects[home_object] = None
        result = self._request(
            "POST", "/printer/objects/query", json={"objects": objects}
        )
        try:
            status = result["status"]
            toolhead = status["toolhead"]
            motion = status["motion_report"]
            gcode = status["gcode_move"]
            config = status["configfile"]
            eventtime = float(result["eventtime"])
            if not isfinite(eventtime):
                raise ValueError("Invalid Klipper event time.")
            sections = {
                section.lower(): options
                for section, options in config["config"].items()
            }
            job_state = status.get("print_stats", {}).get("state")
            idle = _toolhead_idle(status, toolhead, motion)
            identity = {
                key: info[key]
                for key in ("hostname", "software_version", "config_file")
            }
            identity["config"] = config["config"]
            identity["settings"] = config["settings"]
            fingerprint = hashlib.sha256(
                json.dumps(identity, sort_keys=True).encode()
            ).hexdigest()
            machine = MachineStatus(
                state=status["webhooks"]["state"],
                message=status["webhooks"]["state_message"],
                homed_axes=toolhead["homed_axes"],
                xyz=_xyz(toolhead["position"]),
                live_xyz=_xyz(motion["live_position"]),
                gcode_xyz=_xyz(gcode["gcode_position"]),
                min_xyz=_xyz(toolhead["axis_minimum"]),
                max_xyz=_xyz(toolhead["axis_maximum"]),
                idle=idle,
                absolute=gcode["absolute_coordinates"] is True,
                speed_factor=float(gcode["speed_factor"]),
                syringe_position=_reported_syringe_position(status),
                syringe_enabled=status.get("stepper_enable", {})
                .get("steppers", {})
                .get(STEPPER),
                firmware_key=fingerprint,
                process_id=int(info["process_id"]),
                eventtime=eventtime,
                syringe_settings=config["settings"].get(STEPPER, {}),
                printer_settings=config["settings"]["printer"],
                activity=f"Job {job_state}"
                if job_state in ("printing", "paused")
                else ("Idle" if idle else "Moving or busy"),
                capture_blockers=_capture_blockers(
                    status, sections, "bed_mesh" in available or "bed_mesh" in sections
                ),
                homing_profile=_homing_profile(sections, config["settings"]),
                syringe_home_state=(
                    _syringe_home_state(status.get(home_object))
                    if home_object is not None
                    and sections.get(STEPPER, {}).get("endstop_pin")
                    else None
                ),
                syringe_home_object=home_object or SYRINGE_HOME_OBJECT,
                homing_origin=_xyz(gcode["homing_origin"]),
                g90_overridden="gcode_macro g90" in sections,
            )
            known_syringe_position(self.connection, machine)
            return machine
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise MoonrakerError(
                "Klipper status lacks compatible position or configuration data."
            ) from error

    def _move_and_wait(self, command: str, **request_options) -> None:
        try:
            result = self._request(
                "POST",
                "/printer/gcode/script",
                json={"script": f"{command}\nM400"},
                **request_options,
            )
            if result != "ok":
                raise MoonrakerError("Klipper did not confirm the motion script.")
        except MoonrakerError as error:
            raise UncertainMotion(
                "Movement may have executed. Inspect the machine before recovery."
            ) from error

    def home_axes(
        self,
        axes: str,
        before: MachineStatus,
        *,
        partial_clearance_z: float | None = None,
        on_verify: Callable[[], None] | None = None,
    ) -> MachineStatus:
        verify_homing_start(before, axes, partial_clearance_z)
        # P1's inductive Z procedure can traverse up to 345 mm at 1 mm/s.
        timeout = httpx.Timeout(
            self.timeout_s, read=max(self.timeout_s, HOMING_READ_TIMEOUT_S[axes])
        )
        command = HOMING_COMMANDS[axes]
        if not before.absolute:
            command = f"G90\n{command}"
        self._move_and_wait(command, timeout=timeout)
        if on_verify:
            on_verify()
        deadline = monotonic() + self.timeout_s
        expected_axes = set(before.homed_axes) | set(axes.lower())
        try:
            while True:
                status = self.machine_status()
                if (
                    status.state != "ready"
                    or status.firmware_key != before.firmware_key
                    or status.process_id != before.process_id
                    or status.eventtime <= before.eventtime
                ):
                    raise MoonrakerError(
                        "Klipper state changed or its homing status is stale."
                    )
                status.verify_capture_frame()
                if status.idle and same_position(status.xyz, status.live_xyz):
                    if not expected_axes.issubset(status.homed_axes):
                        raise MoonrakerError(
                            "Klipper did not report all expected axes homed."
                        )
                    return status
                if monotonic() >= deadline:
                    raise MotionBusy("Klipper did not become idle after homing.")
                sleep(0.1)
        except MoonrakerError as error:
            raise UncertainMotion(
                f"Could not verify completed homing. Inspect the machine. {error}"
            ) from error

    def move_xyz(self, config: XYZRoute, move: Move) -> None:
        validate_move(config, move)
        if move.start == move.target:
            return
        axes = "XY" if move.start[:2] != move.target[:2] else "Z"
        coordinates = " ".join(
            f"{axis}{value:.9f}"
            for axis, value in zip("XYZ", move.target, strict=True)
            if axis in axes
        )
        travel_time = dist(move.start, move.target) / move.speed
        if not isfinite(travel_time):
            raise MoonrakerError(
                "The estimated XYZ movement duration exceeds the supported range."
            )
        timeout = httpx.Timeout(self.timeout_s, read=travel_time + self.timeout_s)
        self._move_and_wait(f"G1 {coordinates} F{move.speed * 60:.9f}", timeout=timeout)

    def home_syringe(
        self, before: MachineStatus, *, on_verify: Callable[[], None] | None = None
    ) -> MachineStatus:
        invalidate_syringe_position(self.connection)
        verify_syringe_homing_setup(before)
        switch = self._syringe_endstop()
        if switch == "triggered":
            raise MoonrakerError(
                "Syringe limit switch is already triggered. Inspect it."
            )
        if switch != "open":
            raise MoonrakerError("Moonraker did not report the syringe limit switch.")
        timeout = httpx.Timeout(
            self.timeout_s, read=max(self.timeout_s, SYRINGE_HOMING_READ_TIMEOUT_S)
        )
        self._move_and_wait(SYRINGE_HOME_MACRO, timeout=timeout)
        if on_verify:
            on_verify()
        deadline = monotonic() + self.timeout_s
        try:
            while True:
                after = self.machine_status()
                if (
                    after.state != "ready"
                    or after.process_id != before.process_id
                    or after.firmware_key != before.firmware_key
                    or after.eventtime <= before.eventtime
                ):
                    raise MoonrakerError(
                        "Klipper changed state, restarted or reported stale state after homing."
                    )
                after.verify_capture_frame()
                if after.idle and same_position(after.xyz, after.live_xyz):
                    break
                if monotonic() >= deadline:
                    raise MotionBusy(
                        "Klipper did not become idle after syringe homing."
                    )
                sleep(0.1)
            if self._syringe_endstop() != "open":
                raise MoonrakerError(
                    "Syringe limit switch did not report open after homing."
                )
            if after.syringe_home_state != (1, SYRINGE_HOME_POSITION):
                raise MoonrakerError(
                    "HOME_SYRINGE did not confirm homed = 1 at position 1.0."
                )
            verify_syringe_position(after, SYRINGE_HOME_POSITION)
            record_syringe_position(self.connection, after, SYRINGE_HOME_POSITION)
            return after
        except MoonrakerError as error:
            raise UncertainMotion(
                f"Could not verify syringe homing. {error}"
            ) from error

    def _syringe_endstop(self) -> str | None:
        endstops = self._read_object("/printer/query_endstops/status")
        state = endstops.get(STEPPER, endstops.get("syringe"))
        return state.strip().casefold() if isinstance(state, str) else None

    def prepare_syringe(
        self, before: MachineStatus, config: Stations | SyringePreparation
    ) -> MachineStatus:
        start = verify_syringe_preparation(self.connection, config, before)
        if self._syringe_endstop() != "open":
            invalidate_syringe_position(self.connection)
            raise MoonrakerError(
                "The syringe endstop must report OPEN before preparation."
            )
        target = config.controller_reference
        if target == start:
            return before
        travel_time = abs(target - start) / config.preparation_speed
        ramp_time = config.preparation_speed / config.preparation_acceleration
        if not isfinite(travel_time + ramp_time):
            raise ValueError(
                "The preparation speed and acceleration produce an invalid move duration."
            )
        timeout = httpx.Timeout(
            self.timeout_s, read=self.timeout_s + travel_time + ramp_time
        )
        self._command_syringe(
            target,
            config.preparation_speed,
            config.preparation_acceleration,
            timeout=timeout,
        )
        try:
            deadline = monotonic() + self.timeout_s
            while True:
                after = self.machine_status()
                if (
                    after.state != "ready"
                    or after.process_id != before.process_id
                    or after.firmware_key != before.firmware_key
                    or after.eventtime <= before.eventtime
                    or not same_position(after.xyz, before.xyz)
                ):
                    raise MoonrakerError(
                        "Klipper or the toolhead changed during preparation."
                    )
                after.verify_capture_frame()
                if after.idle and same_position(after.xyz, after.live_xyz):
                    break
                if monotonic() >= deadline:
                    raise MotionBusy("Klipper did not become idle after preparation.")
                sleep(0.1)
            if (
                after.syringe_enabled is not True
                or after.syringe_home_state != (1, SYRINGE_HOME_POSITION)
                or (
                    before.syringe_position is not None
                    and after.syringe_position is None
                )
                or self._syringe_endstop() != "open"
            ):
                raise MoonrakerError(
                    "Syringe homing, motor state, position telemetry or endstop could not be verified."
                )
            record_syringe_position(self.connection, after, target)
            return after
        except MoonrakerError as error:
            raise UncertainMotion(
                f"Could not verify syringe preparation. {error}"
            ) from error

    def _command_syringe(
        self, target: float, speed: float, accel: float, **options
    ) -> None:
        invalidate_syringe_position(self.connection)
        self._move_and_wait(
            f"MANUAL_STEPPER STEPPER=syringe MOVE={target:.9f} SPEED={speed:.9f} ACCEL={accel:.9f} SYNC=1",
            **options,
        )

    def move_syringe(
        self, config: Stations, target: float, *, aspiration: bool
    ) -> None:
        physical = config.syringe_reference + target - config.controller_reference
        if not isfinite(target) or not (
            config.syringe_minimum - 1e-10 <= physical <= config.syringe_maximum + 1e-10
        ):
            raise ValueError(
                "Absolute syringe target falls outside the validated travel range."
            )
        if aspiration != (target < config.controller_reference) or (
            not aspiration and target != config.controller_reference
        ):
            raise ValueError(
                "Syringe target conflicts with the expected stroke direction."
            )
        speed = config.aspiration_speed if aspiration else config.dispensing_speed
        accel = (
            config.aspiration_acceleration
            if aspiration
            else config.dispensing_acceleration
        )
        self._command_syringe(target, speed, accel)


def verify_xyz_configuration(
    config: XYZRoute,
    status: MachineStatus,
    *,
    require_position_in_envelope: bool = True,
) -> None:
    config.validate()
    status.verify_stationary()
    if require_position_in_envelope:
        config.check_xyz(status.xyz)
    if not all(
        firmware_min <= low <= high <= firmware_max
        for firmware_min, low, high, firmware_max in zip(
            status.min_xyz,
            config.minimum,
            config.maximum,
            status.max_xyz,
            strict=True,
        )
    ):
        raise MoonrakerError("Validated XYZ envelope exceeds current Klipper limits.")
    try:
        max_xy = float(status.printer_settings["max_velocity"])
        max_z = float(status.printer_settings["max_z_velocity"])
    except (KeyError, TypeError, ValueError) as error:
        raise MoonrakerError(
            "Klipper did not report compatible XYZ speed limits."
        ) from error
    if not (
        isfinite(max_xy)
        and isfinite(max_z)
        and config.xy_speed <= max_xy
        and config.z_speed <= max_z
    ):
        raise MoonrakerError("Configured XYZ speeds exceed Klipper limits.")


def verify_configuration(config: Stations, status: MachineStatus) -> MotorConfiguration:
    verify_xyz_configuration(config, status)
    return verify_syringe_configuration(config, status)


def verify_syringe_configuration(
    config: Stations | SyringePreparation, status: MachineStatus
) -> MotorConfiguration:
    try:
        motor = MotorConfiguration.from_klipper(status.syringe_settings)
    except ValueError as error:
        raise MoonrakerError(str(error)) from error
    if motor != P1_MOTOR_CONFIGURATION:
        raise MoonrakerError(
            "Klipper syringe settings differ from the calibrated motor configuration."
        )
    for field, bound, is_lower in (
        ("position_min", config.syringe_minimum, True),
        ("position_max", config.syringe_maximum, False),
    ):
        firmware_bound = status.syringe_settings.get(field)
        controller_bound = (
            config.controller_reference + bound - config.syringe_reference
        )
        if firmware_bound is not None and (
            (controller_bound < float(firmware_bound))
            if is_lower
            else (controller_bound > float(firmware_bound))
        ):
            raise MoonrakerError(
                "Validated syringe envelope exceeds current Klipper limits."
            )
    return motor


def verify_syringe_homing_setup(status: MachineStatus) -> None:
    status.verify_capture_frame()
    if (
        status.state != "ready"
        or not status.idle
        or not same_position(status.xyz, status.live_xyz)
    ):
        raise MotionBusy("Klipper must be ready and idle before syringe homing.")
    if status.syringe_home_state is None:
        raise MoonrakerError(
            "Configure the syringe limit switch and the P1 HOME_SYRINGE macro "
            "with homed and position variables in Klipper first."
        )


def verify_preparation_limits(config: Stations | SyringePreparation) -> None:
    config.validate()
    lower = (
        config.controller_reference + config.syringe_minimum - config.syringe_reference
    )
    upper = (
        config.controller_reference + config.syringe_maximum - config.syringe_reference
    )
    if (
        not all(map(isfinite, (lower, upper)))
        or lower <= 0
        or not lower <= SYRINGE_HOME_POSITION <= upper
    ):
        raise ValueError(
            "The validated loaded limits must include the 1.0 mm retract position and stay above the switch at 0."
        )


def verify_syringe_preparation(
    connection: Connection, config: Stations | SyringePreparation, status: MachineStatus
) -> float:
    verify_syringe_homing_setup(status)
    verify_syringe_configuration(config, status)
    verify_preparation_limits(config)
    position = known_syringe_position(connection, status)
    if position is None:
        raise MoonrakerError(
            "Syringe position is uncertain. Home the syringe before preparing it."
        )
    physical = config.syringe_reference + position - config.controller_reference
    if not config.syringe_minimum <= physical <= config.syringe_maximum:
        raise MoonrakerError(
            "The current syringe position falls outside the validated loaded limits."
        )
    return position


def verify_loaded_homing_reference(config: Stations) -> None:
    if config.controller_reference != SYRINGE_HOME_POSITION:
        raise MoonrakerError(
            "The P1 macro finishes at controller position 1.0. "
            "Automatic homing requires an independently validated dispensing reference at that position."
        )
    controller_minimum = (
        config.controller_reference + config.syringe_minimum - config.syringe_reference
    )
    if not controller_minimum >= P1_MOTOR_CONFIGURATION.displacement_per_microstep:
        raise MoonrakerError(
            "The validated syringe envelope must stay above switch position 0. "
            "Revalidate physical clearance before using automatic homing."
        )


def verify_syringe_position(status: MachineStatus, expected: float) -> None:
    if status.syringe_position is not None and not isclose(
        status.syringe_position,
        expected,
        abs_tol=0.0001,
        rel_tol=0,
    ):
        raise MoonrakerError(
            "Reported syringe position disagrees with the verified reference or target."
        )
