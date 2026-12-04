# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file finds handling at a place where the moving resource is not (T-0310).

A stationary and a non-stationary resource execute a process (e.g. loading an AGV
at the warehouse) only at the same place. The check follows each moving resource
through its Process Executions in time order: it starts at its position (e.g. from
the resource layout) and is at the destination after each drive. A handling at a
station where the resource is not means the data lack a process, e.g. the approach
drive. The check only reports; it adds no process.

Usage example:
    findings = handling_at_other_places(state_model)
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from ofact.twin.state_model.entities import NonStationaryResource

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.state_model.processes import ProcessExecution


def _position(resource: Any) -> Optional[tuple]:
    try:
        position = resource.get_position()
    except Exception:
        return None
    return tuple(position) if position is not None else None


def _executions_in_time_order(state_model: StateModel) -> list[ProcessExecution]:
    """The executed (ACTUAL) Process Executions, else the planned ones, by start time."""
    executions = state_model.get_process_executions_list()
    actual = [e for e in executions if e.event_type.name == "ACTUAL"]
    chosen = actual or executions
    return sorted(
        (e for e in chosen if e.executed_start_time is not None),
        key=lambda e: e.executed_start_time or datetime.min,
    )


def handling_at_other_places(state_model: StateModel) -> list[dict]:
    """Find handling with a moving resource that is at another place.

    Args:
        state_model: The State Model with Process Executions.

    Returns:
        One entry per finding: ``process``, ``resource``, ``station``,
        ``resource_position``, ``station_position``, ``start``. Empty when every
        handling takes place where the moving resource is or positions are missing.
    """
    places: dict[int, Optional[tuple]] = {}
    findings = []
    for execution in _executions_in_time_order(state_model):
        origin, destination = execution.origin, execution.destination
        if origin is None or destination is None:
            continue
        origin_moves = isinstance(origin, NonStationaryResource)
        destination_moves = isinstance(destination, NonStationaryResource)
        if origin_moves == destination_moves:
            main_resource = execution.main_resource
            if isinstance(main_resource, NonStationaryResource) and not origin_moves:
                # a drive: afterwards the moving resource is at the destination
                places[id(main_resource)] = _position(destination)
            continue
        resource, station = (
            (origin, destination) if origin_moves else (destination, origin)
        )
        place = places.setdefault(id(resource), _position(resource))
        station_position = _position(station)
        if place is None or station_position is None or place == station_position:
            continue
        findings.append(
            {
                "process": execution.process.name,
                "resource": resource.name,
                "station": station.name,
                "resource_position": place,
                "station_position": station_position,
                "start": execution.executed_start_time,
            }
        )
    return findings


def warning_text(findings: list[dict]) -> Optional[str]:
    """Summarise the findings in one message, None without findings."""
    if not findings:
        return None
    first = findings[0]
    return (
        f"{len(findings)} handling(s) at a place where the moving resource is not, "
        f"e.g. '{first['process']}': {first['resource']} at "
        f"{first['resource_position']}, {first['station']} at "
        f"{first['station_position']} — the data lack a process (e.g. the approach "
        "drive)."
    )
