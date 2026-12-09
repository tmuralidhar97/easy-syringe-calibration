from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite

from src.stations import XYZ, Station, XYZRoute

POSITION_TOLERANCE_MM = 0.0001


def same_position(first: XYZ, second: XYZ) -> bool:
    return all(
        isclose(a, b, abs_tol=POSITION_TOLERANCE_MM, rel_tol=0)
        for a, b in zip(first, second, strict=True)
    )


@dataclass(frozen=True)
class Move:
    start: XYZ
    target: XYZ
    speed: float


def validate_move(config: XYZRoute, move: Move) -> None:
    config.check_xyz(move.start)
    config.check_xyz(move.target)
    if not isfinite(move.speed) or move.speed <= 0:
        raise ValueError("Movement speed must be finite and positive.")
    x, y, z = move.start
    tx, ty, tz = move.target
    if (x, y) != (tx, ty):
        if (
            z != config.travel_z
            or tz != config.travel_z
            or move.speed > config.xy_speed
        ):
            raise ValueError(
                "Horizontal movement requires the validated travel height and speed."
            )
    elif z != tz:
        for station in (config.source, config.balance):
            if (
                (x, y) == (station.x, station.y)
                and {z, tz}
                in (
                    {station.work_z, station.approach_z},
                    {station.approach_z, config.travel_z},
                )
                and move.speed <= config.z_speed
            ):
                return
        raise ValueError(
            "Vertical movement requires a validated station segment and speed."
        )


def retract(config: XYZRoute, start: XYZ) -> tuple[Move, ...]:
    config.check_xyz(start)
    x, y, z = start
    if z == config.travel_z:
        return ()
    for station in (config.source, config.balance):
        if (x, y) == (station.x, station.y) and z in (
            station.work_z,
            station.approach_z,
        ):
            return _segments(config, start, station.approach, (x, y, config.travel_z))
    raise ValueError("Start at verified travel height or a captured station height.")


def _segments(config: XYZRoute, start: XYZ, *targets: XYZ) -> tuple[Move, ...]:
    moves = []
    for target in targets:
        if start != target:
            speed = config.xy_speed if start[:2] != target[:2] else config.z_speed
            move = Move(start, target, speed)
            validate_move(config, move)
            moves.append(move)
        start = target
    return tuple(moves)


def plan_station(config: XYZRoute, start: XYZ, station: Station) -> tuple[Move, ...]:
    config.validate()
    lift = retract(config, start)
    travel_start = lift[-1].target if lift else start
    return lift + _segments(
        config,
        travel_start,
        (station.x, station.y, config.travel_z),
        station.approach,
        station.work,
    )
