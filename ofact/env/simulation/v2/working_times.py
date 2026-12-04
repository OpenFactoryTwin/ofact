# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the working time calendar of the v2 simulation execution (ADR 0055).

The blocked times of the resources (``Planner`` entries of their availability
plans, e.g. nights and breaks from an Availability Plan) as tick periods. The
engine asks it whether a resource may start a ProcessExecution now and, for a
started one, where it pauses over blocked times.

Usage example:
    calendar = WorkingTimeCalendar.from_resources(resources, clock.to_tick)
    calendar.unavailable_until(printer, tick)  # None inside the working time
    calendar.start_wait_until(printer, tick, duration_ticks, WorkingTimeStart.MAJORITY)
"""

from __future__ import annotations

import bisect
from datetime import datetime
from typing import Any, Callable, Iterable, Optional

import numpy as np

from ofact.env.simulation.v2.policy import WorkingTimeStart

# Blocker of the working times in a resource's availability plan
WORKING_TIME_BLOCKER = "Planner"

Period = tuple[int, int]


def _merged(periods: Iterable[Period]) -> list[Period]:
    """Sorted, non-overlapping periods (touching ones joined)."""
    result: list[Period] = []
    for start, end in sorted(p for p in periods if p[1] > p[0]):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


class WorkingTimeCalendar:
    """Blocked tick periods per resource; resources without entries are always free.

    Args:
        blocked: Resource -> its blocked periods ``(start_tick, end_tick)``.
    """

    def __init__(self, blocked: dict[Any, list[Period]]) -> None:
        self._blocked = {r: _merged(p) for r, p in blocked.items() if p}
        self._starts = {r: [p[0] for p in ps] for r, ps in self._blocked.items()}

    @classmethod
    def from_resources(
        cls, resources: Iterable[Any], to_tick: Callable[[datetime], int]
    ) -> Optional["WorkingTimeCalendar"]:
        """Build the calendar from the resources' availability plans.

        Args:
            resources: Resources of the StateModel.
            to_tick: Conversion of a moment to a simulation tick.

        Returns:
            The calendar, or None when no resource has blocked times.
        """
        blocked: dict[Any, list[Period]] = {}
        for resource in resources:
            plan = getattr(resource, "availability_plan", None)
            if plan is None:
                continue
            rows = plan.get_scheduled_time_slots()
            rows = rows[rows["Blocker Name"] == WORKING_TIME_BLOCKER]
            periods = [
                (to_tick(_as_datetime(row["Start"])), to_tick(_as_datetime(row["End"])))
                for row in rows
            ]
            if periods:
                blocked[resource] = periods
        return cls(blocked) if blocked else None

    def _index(self, resource: Any, tick: int) -> int:
        """Index of the first blocked period that ends after ``tick``."""
        periods = self._blocked.get(resource, [])
        i = bisect.bisect_right(self._starts.get(resource, []), tick) - 1
        if i >= 0 and periods[i][1] > tick:
            return i
        return i + 1

    def unavailable_until(self, resource: Any, tick: int) -> Optional[int]:
        """Return the end of the blocked period containing ``tick``, or None."""
        periods = self._blocked.get(resource)
        if not periods:
            return None
        i = self._index(resource, tick)
        if i < len(periods) and periods[i][0] <= tick < periods[i][1]:
            return periods[i][1]
        return None

    def next_block(self, resource: Any, tick: int) -> Optional[Period]:
        """Return the next blocked period starting after ``tick``, or None."""
        periods = self._blocked.get(resource, [])
        i = self._index(resource, tick)
        if i < len(periods) and periods[i][0] <= tick:
            i += 1
        return periods[i] if i < len(periods) else None

    def working_time_begins(self, resource: Any, tick: int) -> bool:
        """Whether a blocked period of the resource ends exactly at ``tick``."""
        periods = self._blocked.get(resource, [])
        i = bisect.bisect_right(self._starts.get(resource, []), tick) - 1
        return i >= 0 and periods[i][1] == tick

    def start_wait_until(
        self, resource: Any, tick: int, duration: int, rule: WorkingTimeStart
    ) -> Optional[int]:
        """The tick to wait for before starting, or None to start now (ADR 0055).

        Args:
            resource: The resource of the ProcessExecution.
            tick: Now.
            duration: Duration of the ProcessExecution in ticks.
            rule: Start rule at the end of a working time.

        Returns:
            The end of the next blocked period when the process should wait.
        """
        until = self.unavailable_until(resource, tick)
        if until is not None:
            return until
        block = self.next_block(resource, tick)
        if block is None or rule is WorkingTimeStart.ANY:
            return None
        inside = block[0] - tick
        outside = duration - inside
        if outside <= 0 or self.working_time_begins(resource, tick):
            return None  # it fits, or waiting cannot give it more working time
        if rule is WorkingTimeStart.FITS or outside > inside:
            return block[1]
        return None

    def end_with_pauses(
        self, resources: Iterable[Any], start: int, work: int, max_overtime: int
    ) -> int:
        """End of a started process that pauses over blocked times (ADR 0055).

        The process may run ``max_overtime`` ticks into a blocked time of one of
        its resources; then it pauses until all of them are in their working time
        again and continues with its remaining work.

        Args:
            resources: Resources of the process.
            start: Start tick.
            work: Remaining work in ticks.
            max_overtime: Ticks a process may run into a blocked time.

        Returns:
            The end tick.
        """
        resources = [r for r in resources if r in self._blocked]
        tick, remaining = start, work
        while True:
            blocks = [b for r in resources if (b := self.next_block(r, tick))]
            if not blocks:
                return tick + remaining
            block_start = min(b[0] for b in blocks)
            available = block_start - tick + max_overtime
            if remaining <= available:
                return tick + remaining
            remaining -= available
            tick = block_start + max_overtime
            # pause until every resource is in its working time again
            while (
                until := max(
                    (self.unavailable_until(r, tick) or tick for r in resources),
                    default=tick,
                )
            ) > tick:
                tick = until


def _as_datetime(value: Any) -> datetime:
    """A numpy or Python moment as Python datetime."""
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[us]").astype(datetime)
    return value
