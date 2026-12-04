# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the Planned Utilization service of the OrderAgent (ADR 0037).

The Planned Utilization of a resource is the share of the look-ahead window
``[now, now + horizon)`` covered by the union of its not finished plan-PEs in the
StateModel and its ``ResourceFailure`` entries (ADR 0036). The Planned Utilization of
a ValueAddedProcess is the minimum over the resources able to be its main resource.
``PlannedUtilization`` computes the resource values once per point in time and window;
the simulation run activates one instance that all OrderAgents share.

Usage example:
    PlannedUtilization(state_model).activate()
    value = PlannedUtilization.active().of_process(
        value_added_process, now=current_datetime, horizon=timedelta(hours=1)
    )
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, ClassVar, Iterable, Optional

# Imports Part 2: PIP Imports
import numpy as np

# Imports Part 3: Project Imports
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact.twin.state_model.time import (
    RESOURCE_FAILURE_BLOCKER,
    _clip_periods,
    _merge_periods,
)

_PERIOD_TYPE = [("Start", "datetime64[ns]"), ("End", "datetime64[ns]")]
# A process without capable resource cannot be executed: it is requested last
_NO_CAPABLE_RESOURCE = 1.0


def occupied_share(
    periods: np.ndarray, start: np.datetime64, end: np.datetime64
) -> float:
    """Return the share of ``[start, end)`` covered by the union of the periods.

    Args:
        periods: structured array with the fields "Start" and "End".
        start: window start.
        end: window end (after ``start``).

    Returns:
        A value in [0, 1]; overlapping periods count once.
    """
    if periods.size == 0 or end <= start:
        return 0.0
    clipped = _clip_periods(periods.copy(), start, end)
    clipped = clipped[clipped["End"] > clipped["Start"]]
    merged = _merge_periods(clipped)
    covered = (merged["End"] - merged["Start"]).sum()
    return float(covered / (end - start))


def planned_utilization(
    state_model: Any, start: datetime, end: datetime
) -> dict[Any, float]:
    """Return the Planned Utilization of every resource occupied in ``[start, end)``.

    Args:
        state_model: the StateModel (plan-PEs and AvailabilityPlans).
        start: window start (now).
        end: window end (now + horizon).

    Returns:
        Planned Utilization per resource; resources without planned or failure
        periods in the window are missing (value 0).
    """
    start64, end64 = np.datetime64(start, "ns"), np.datetime64(end, "ns")
    periods: dict[Any, list] = defaultdict(list)
    plans = state_model.get_process_executions_list(
        event_type=ProcessExecutionTypes.PLAN, start_time=start, end_time=end
    )
    for plan in plans:
        if plan.connected_process_execution is not None:
            continue  # executed: its actual ProcessExecution exists
        interval = (plan.executed_start_time, plan.executed_end_time)
        for resource in plan.get_resources():
            periods[resource].append(interval)
    utilization = {}
    for resource in set(periods) | set(_failing_resources(state_model)):
        own = np.array(periods.get(resource, []), dtype=_PERIOD_TYPE)
        failures = _failure_periods(resource)
        utilization[resource] = occupied_share(
            np.concatenate([own, failures]), start64, end64
        )
    return utilization


def capable_resources(state_model: Any, process: Any) -> list:
    """Return the resources able to be the main resource of the process."""
    entity_types = process.get_possible_main_resource_entity_types()
    return [
        resource
        for resource in state_model.get_all_resources()
        if any(
            resource.entity_type.check_entity_type_match(entity_type)
            for entity_type in entity_types
        )
    ]


def process_utilization(
    utilization: dict[Any, float], resources: Iterable[Any]
) -> float:
    """Return the minimum Planned Utilization over the capable resources."""
    values = [utilization.get(resource, 0.0) for resource in resources]
    return min(values) if values else _NO_CAPABLE_RESOURCE


class PlannedUtilization:
    """Planned Utilization of processes, computed once per window (ADR 0037).

    One instance per simulation run is shared by all OrderAgents (``activate``).
    """

    _active: ClassVar[Optional["PlannedUtilization"]] = None

    def __init__(self, state_model: Any) -> None:
        """Create the service.

        Args:
            state_model: the StateModel of the run.
        """
        self._state_model = state_model
        self._window: Optional[tuple[datetime, timedelta]] = None
        self._by_resource: dict[Any, float] = {}
        self._capable: dict[Any, list] = {}

    def activate(self) -> None:
        """Make this service the one the OrderAgents of this run use."""
        PlannedUtilization._active = self

    @classmethod
    def active(cls) -> "PlannedUtilization":
        """Return the active service.

        Raises:
            RuntimeError: if no service was activated.
        """
        if cls._active is None:
            raise RuntimeError("No PlannedUtilization activated (call activate())")
        return cls._active

    @classmethod
    def deactivate(cls) -> None:
        """Forget the active service (end of a simulation run or a test)."""
        cls._active = None

    def of_resource(self, resource: Any, now: datetime, horizon: timedelta) -> float:
        """Return the Planned Utilization of a resource in ``[now, now + horizon)``.

        Args:
            resource: the resource.
            now: window start.
            horizon: window length.

        Returns:
            A value in [0, 1]; 0 for a resource without planned or failure periods.
        """
        if self._window != (now, horizon):
            self._by_resource = planned_utilization(
                self._state_model, now, now + horizon
            )
            self._window = (now, horizon)
        return self._by_resource.get(resource, 0.0)

    def of_process(self, process: Any, now: datetime, horizon: timedelta) -> float:
        """Return the Planned Utilization of a ValueAddedProcess in ``[now, now + horizon)``.

        Args:
            process: the ValueAddedProcess; None (unknown) counts as not executable.
            now: window start.
            horizon: window length.

        Returns:
            The minimum Planned Utilization over the capable resources.
        """
        if process is None:
            return _NO_CAPABLE_RESOURCE
        if self._window != (now, horizon):
            self._by_resource = planned_utilization(
                self._state_model, now, now + horizon
            )
            self._window = (now, horizon)
        if process not in self._capable:
            self._capable[process] = capable_resources(self._state_model, process)
        return process_utilization(self._by_resource, self._capable[process])


def _failing_resources(state_model: Any) -> list:
    """Resources whose AvailabilityPlan holds failure entries."""
    return [
        resource
        for resource in state_model.get_all_resources()
        if _failure_periods(resource).size
    ]


def _failure_periods(resource: Any) -> np.ndarray:
    """The ``ResourceFailure`` entries of the resource as (Start, End) periods."""
    availability_plan = getattr(resource, "availability_plan", None)
    if availability_plan is None:
        return np.empty(0, dtype=_PERIOD_TYPE)
    rows = availability_plan.get_scheduled_time_slots()
    rows = rows[rows["Blocker Name"] == RESOURCE_FAILURE_BLOCKER]
    periods = np.empty(rows.size, dtype=_PERIOD_TYPE)
    periods["Start"], periods["End"] = rows["Start"], rows["End"]
    return periods
