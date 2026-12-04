# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file shows the live progress of a v2 Simulation in its scenario column (T-0208).

``run_v2_simulation`` registers the running ``ScenarioSimulation`` per column prefix; a
5 s interval reads its clock and StateModel and writes the banner text, e.g.
"simulated 09:42 of 15:00 · 2/3 Orders finished · 47 s", plus a hint when the simulated
time has not advanced for a while.

Usage example:
    track("sa-s1", simulation, end_time=datetime(2025, 7, 4, 13))
    text = progress_text("sa-s1")
    untrack("sa-s1")
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from dash import Input, Output, no_update

from modules.shared.context import Ctx

from .runtime import SIMULATION_PROGRESS

# the simulated time not advancing this long is reported (seconds)
STALL_SECONDS = 30.0
PROGRESS_INTERVAL_ID = "sa-simulation-progress-interval"


@dataclass
class _Running:
    simulation: Any
    end_time: Optional[datetime]
    started: float
    last_tick: Optional[int] = None
    last_change: float = field(default=0.0)


def track(
    prefix: str,
    simulation: Any,
    end_time: Optional[datetime] = None,
    now: Optional[float] = None,
) -> None:
    """Register the running simulation of a column (its ``clock`` and ``state_model``)."""
    started = time.monotonic() if now is None else now
    SIMULATION_PROGRESS[prefix] = _Running(
        simulation,
        end_time,
        started,
        last_tick=getattr(getattr(simulation, "clock", None), "current_tick", None),
        last_change=started,
    )


def untrack(prefix: str) -> None:
    """Forget the simulation of a column (run ended)."""
    SIMULATION_PROGRESS.pop(prefix, None)


def _clock_time(moment: datetime, start: datetime, end: Optional[datetime]) -> str:
    several_days = moment.date() != start.date() or (
        end is not None and end.date() != start.date()
    )
    return moment.strftime("%d.%m. %H:%M" if several_days else "%H:%M")


def progress_text(prefix: str, now: Optional[float] = None) -> str:
    """Banner text of the running simulation of a column; empty if none runs.

    Args:
        prefix: Column prefix.
        now: Wall-clock time (``time.monotonic``); default: now.
    """
    running = SIMULATION_PROGRESS.get(prefix)
    if running is None:
        return ""
    now = time.monotonic() if now is None else now
    clock = running.simulation.clock
    if clock is None:  # tracked before the simulation is built (E-024 T-0223)
        return f"preparing the simulation · {now - running.started:.0f} s"
    tick = clock.current_tick
    if tick != running.last_tick:
        running.last_tick, running.last_change = tick, now
    start = clock.simulation_start
    simulated = _clock_time(clock.to_datetime(tick), start, running.end_time)
    if running.end_time is not None:
        simulated += f" of {_clock_time(running.end_time, start, running.end_time)}"
    orders = running.simulation.state_model.get_orders()
    finished = sum(1 for order in orders if order.delivery_date_actual is not None)
    parts = [
        f"simulated {simulated}",
        f"{finished}/{len(orders)} Orders finished",
        f"{now - running.started:.0f} s",
    ]
    if now - running.last_change >= STALL_SECONDS:
        parts.append(f"no progress for {now - running.last_change:.0f} s")
    return " · ".join(parts)


def register(ctx: Ctx) -> None:
    """Update the running banner text of every scenario column every 5 s."""
    for prefix in ctx.prefixes:

        @ctx.app.callback(
            Output(f"{prefix}-running-time", "children"),
            Input(PROGRESS_INTERVAL_ID, "n_intervals"),
            prevent_initial_call=True,
        )
        def update_progress(_n, _pfx=prefix):
            text = progress_text(_pfx)
            return text if text else no_update
