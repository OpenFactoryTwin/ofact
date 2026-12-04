# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the working time service of the resource agents' planning (ADR 0055).

The resource agents choose their windows like the execution starts and pauses
processes: a start follows the start rule before the end of a working time, and
a window spans the pauses over blocked times. Active only in runs whose resources
have blocked times; otherwise planning is unchanged.

Usage example:
    WorkingTimePlanning(calendar, WorkingTimeStart.MAJORITY, 300).activate()
    WorkingTimePlanning.current()  # None without working times
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional

from ofact.env.simulation.v2.policy import WorkingTimeStart
from ofact.env.simulation.v2.working_times import WorkingTimeCalendar


class WorkingTimePlanning:
    """Working times for the planning of the resource agents.

    Args:
        calendar: Blocked times of the resources.
        rule: Start rule before the end of a working time.
        max_overtime: Ticks a process may run into a blocked time; None = no limit.
    """

    _active: ClassVar[Optional["WorkingTimePlanning"]] = None

    def __init__(
        self,
        calendar: WorkingTimeCalendar,
        rule: WorkingTimeStart,
        max_overtime: Optional[int],
    ) -> None:
        self.calendar = calendar
        self.rule = rule
        self.max_overtime = max_overtime

    def activate(self) -> None:
        """Make this the working time service of the run."""
        WorkingTimePlanning._active = self

    @classmethod
    def current(cls) -> Optional["WorkingTimePlanning"]:
        """The active service, or None in runs without working times."""
        return cls._active

    @classmethod
    def deactivate(cls) -> None:
        """Remove the service at the end of the run."""
        cls._active = None

    def start_wait_until(
        self, resource: Any, tick: int, duration: int
    ) -> Optional[int]:
        """Tick to wait for before starting at ``tick``, or None (execution rule)."""
        return self.calendar.start_wait_until(resource, tick, duration, self.rule)

    def end(self, resource: Any, start: int, duration: int) -> int:
        """End of a process started at ``start``, pauses over blocked times included."""
        if self.max_overtime is None:
            return start + duration
        return self.calendar.end_with_pauses(
            [resource], start, duration, self.max_overtime
        )
