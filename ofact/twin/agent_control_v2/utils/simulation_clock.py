# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the in-process time master of a v2 simulation run (ADR 0019).

The ``SimulationClock`` advances integer ticks only when every registered client
(one per agent) waits. It then jumps to the earliest requested wake tick or the
next event of an external event source (e.g. the simulation execution engine).

Example:
    clock = SimulationClock(datetime(2025, 7, 4, 7), tick_duration=timedelta(minutes=1))
    clock.activate()  # time providers of kind "in-process" use this clock
    clock.register("resource_agent")
    tick = await clock.wait("resource_agent", wake_tick=5)  # -> 5
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import asyncio
import datetime
import math
from typing import ClassVar, Optional, Protocol

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports

END_OF_SIMULATION = -1


class ExternalEventSource(Protocol):
    """Source of events that the clock must not skip (e.g. the simulation execution)."""

    def next_event_tick(self) -> Optional[int]:
        """Return the tick of the next own event, or None if there is none."""

    def run_until(self, tick: int) -> None:
        """Process all own events up to and including ``tick``."""


class SimulationClock:
    """Single time master of one simulation run.

    Args:
        simulation_start: calendar time of tick 0 (scenario start time).
        tick_duration: length of one tick; configurable per scenario
            (e.g. 1 ms, 1 s, 1 min).
    """

    _active: ClassVar[Optional["SimulationClock"]] = None

    def __init__(
        self,
        simulation_start: datetime.datetime,
        tick_duration: datetime.timedelta = datetime.timedelta(seconds=1),
    ) -> None:
        if tick_duration <= datetime.timedelta(0):
            raise ValueError(f"tick_duration must be positive, got {tick_duration}")
        self.simulation_start = simulation_start
        self.tick_duration = tick_duration
        self.current_tick: int = 0
        self._clients: set[str] = set()
        self._waiting: dict[str, asyncio.Future] = {}
        self._wake_ticks: dict[str, int] = {}
        # wake ticks that end a wait at the latest but keep no clock alive (ADR 0054)
        self._deadlines: dict[str, int] = {}
        self._woken: set[str] = set()
        self._sources: list[ExternalEventSource] = []
        self._ended = False
        self._advancing = False
        # error while advancing (e.g. in the simulation execution); ends the run
        self.error: Optional[BaseException] = None

    # ---------- activation ----------

    def activate(self) -> None:
        """Make this clock the one used by time providers of kind ``in-process``."""
        SimulationClock._active = self

    @classmethod
    def active(cls) -> "SimulationClock":
        """Return the active clock.

        Raises:
            RuntimeError: if no clock was activated.
        """
        if cls._active is None:
            raise RuntimeError("No SimulationClock activated (call clock.activate())")
        return cls._active

    @classmethod
    def deactivate(cls) -> None:
        """Forget the active clock (end of a simulation run or a test)."""
        cls._active = None

    # ---------- tick <-> calendar time ----------

    def to_datetime(self, tick: int) -> datetime.datetime:
        """Return the calendar time of ``tick``."""
        return self.simulation_start + tick * self.tick_duration

    def to_tick(self, moment: datetime.datetime) -> int:
        """Return the first tick at or after ``moment``."""
        return math.ceil((moment - self.simulation_start) / self.tick_duration)

    def to_ticks(self, duration: datetime.timedelta) -> int:
        """Convert a duration to whole ticks.

        A duration of zero stays zero (e.g. a switch decision, ADR 0020 section 5a);
        a positive duration rounds up to at least one tick.
        """
        if duration <= datetime.timedelta(0):
            return 0
        return max(1, math.ceil(duration / self.tick_duration))

    # ---------- clients and sources ----------

    def register(self, client_id: str) -> None:
        """Register a client; the clock advances only when all clients wait."""
        self._clients.add(client_id)

    def deregister(self, client_id: str) -> None:
        """Remove a client (e.g. a stopped agent) and re-check whether time may advance."""
        self._clients.discard(client_id)
        self._wake_ticks.pop(client_id, None)
        self._deadlines.pop(client_id, None)
        self._woken.discard(client_id)
        future = self._waiting.pop(client_id, None)
        if future is not None and not future.done():
            future.cancel()
        self._try_advance()

    def add_event_source(self, source: ExternalEventSource) -> None:
        """Add an external event source whose events the clock must visit."""
        self._sources.append(source)

    # ---------- waiting and waking ----------

    def wait(
        self,
        client_id: str,
        wake_tick: int = END_OF_SIMULATION,
        wake_targets: Optional[list[str]] = None,
        deadline: bool = False,
    ) -> asyncio.Future:
        """Let a client wait until its wake tick, a wake-up, or the simulation end.

        Args:
            client_id: the waiting client (registered before).
            wake_tick: absolute tick to resume at; -1 = passive (only woken).
            wake_targets: clients to wake in the current tick.
            deadline: the wake tick is a deadline: the simulation ends earlier
                when nothing else is left (ADR 0054).

        Returns:
            Future resolving to the tick at which the client resumes
            (-1 = simulation end).
        """
        if client_id not in self._clients:
            raise KeyError(f"Client '{client_id}' is not registered at the clock")
        future = asyncio.get_running_loop().create_future()
        if self._ended:
            if self.error is not None:
                future.set_exception(self.error)
            else:
                future.set_result(END_OF_SIMULATION)
            return future
        self._waiting[client_id] = future
        if wake_tick >= 0:
            ticks = self._deadlines if deadline else self._wake_ticks
            ticks[client_id] = max(wake_tick, self.current_tick)
        for target in wake_targets or ():
            self.wake(target)
        self._try_advance()
        return future

    def wake(self, client_id: str) -> None:
        """Wake a client in the current tick (wake on message, wake now).

        A client that is running is resumed immediately at its next wait.
        """
        if client_id in self._clients:
            self._woken.add(client_id)
            self._try_advance()

    # ---------- advancing ----------

    def _all_waiting(self) -> bool:
        return bool(self._clients) and len(self._waiting) == len(self._clients)

    def _try_advance(self) -> None:
        """Advance time if every client waits (quiescence, ADR 0019)."""
        if self._advancing:
            return  # wake-ups from event sources are collected by the running pass
        self._advancing = True
        try:
            self._advance()
        except Exception as exc:  # never a silent hang: every waiter gets the error
            self._fail(exc)
        finally:
            self._advancing = False

    def _advance(self) -> None:
        while self._all_waiting():
            if self._woken:
                self._resume(self._woken & self._waiting.keys())
                return
            next_tick = self._next_tick()
            if next_tick is None:
                self._end()
                return
            for source in self._sources:
                source.run_until(next_tick)
                remaining = source.next_event_tick()
                if remaining is not None and remaining <= next_tick:
                    raise RuntimeError(
                        f"{source!r} left events at tick {remaining} <= {next_tick}"
                    )
            self.current_tick = next_tick
            due = {
                c
                for c, t in (*self._wake_ticks.items(), *self._deadlines.items())
                if t <= next_tick
            }
            resumed = (due | self._woken) & self._waiting.keys()
            if resumed:
                self._resume(resumed)
                return

    def _next_tick(self) -> Optional[int]:
        candidates = list(self._wake_ticks.values())
        for source in self._sources:
            tick = source.next_event_tick()
            if tick is not None:
                candidates.append(max(tick, self.current_tick))
        if not candidates:
            return None  # deadlines alone keep no simulation alive (ADR 0054)
        return min(candidates + list(self._deadlines.values()))

    def _resume(self, client_ids: set[str]) -> None:
        for client_id in sorted(client_ids):  # deterministic resume order
            self._woken.discard(client_id)
            self._wake_ticks.pop(client_id, None)
            self._deadlines.pop(client_id, None)
            future = self._waiting.pop(client_id)
            if not future.done():
                future.set_result(self.current_tick)

    def _fail(self, error: Exception) -> None:
        """End the simulation with ``error``: all waiting clients get it (T-0209)."""
        self._ended = True
        self.error = error
        for client_id in sorted(self._waiting):
            future = self._waiting[client_id]
            if not future.done():
                future.set_exception(error)
        self._waiting.clear()
        self._wake_ticks.clear()
        self._deadlines.clear()

    def _end(self) -> None:
        self._ended = True
        for client_id in sorted(self._waiting):
            future = self._waiting[client_id]
            if not future.done():
                future.set_result(END_OF_SIMULATION)
        self._waiting.clear()
        self._wake_ticks.clear()
        self._deadlines.clear()
