# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file builds the actual process execution at the end of a plan-PE (ADR 0020 section 6).

The StateModel's own logic creates and applies the actual-PE
(``ProcessExecution.create_actual`` + ``execute``: transformation, transition,
quality). The actual-PE is handed to a sink (the change handler) and the
material ledger is re-synchronised with the resulting part locations.

Example:
    completion = ActualCompletion(time=clock, material=ledgers.material, sink=change_handler.add_actual_process_execution)
    engine = SimulationExecution(ledgers, time=clock, completion=completion)
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional, Protocol

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.env.simulation.v2.ledgers import owner_of
from ofact.twin.state_model.entities import Resource

if TYPE_CHECKING:
    from datetime import datetime

    from ofact.env.simulation.v2.ledgers import MaterialLedger
    from ofact.twin.state_model.processes import ProcessExecution

SOURCE_APPLICATION = "simulation_execution_v2"


class CalendarTime(Protocol):
    """Tick -> calendar time (satisfied by ``SimulationClock``)."""

    def to_datetime(self, tick: int) -> datetime:
        """Calendar time of ``tick``."""


class ActualCompletion:
    """Creates, applies and hands over the actual-PE of a finished plan-PE.

    Args:
        time: tick -> calendar time conversion.
        material: material ledger to re-synchronise with the StateModel.
        sink: receives each actual-PE once (e.g. the change handler); optional.
        source_application: source written into the actual-PE.
    """

    def __init__(
        self,
        time: CalendarTime,
        material: MaterialLedger,
        sink: Optional[Callable[[Any], None]] = None,
        source_application: str = SOURCE_APPLICATION,
    ) -> None:
        self._time = time
        self._material = material
        self._sink = sink
        self._source_application = source_application

    def __call__(
        self,
        plan: ProcessExecution,
        start_tick: int,
        end_tick: int,
        dispatched_parts: list[tuple[Any, Any]] = (),
        dispatched_resources: list[Any] = (),
    ) -> ProcessExecution:
        """Build and apply the actual-PE of ``plan``.

        Args:
            plan: the finished plan-PE.
            start_tick: tick the plan-PE started.
            end_tick: tick the plan-PE finished.
            dispatched_parts: (part, entity transformation node) picked for the
                open inputs; written into the plan-PE before execution.
            dispatched_resources: resources assigned to the open further
                resources (e.g. the transporter of a box); written into the
                plan-PE before execution.

        Returns:
            The actual-PE, linked to ``plan``.
        """
        if dispatched_resources:
            plan.resources_used = list(plan.resources_used or []) + [
                (resource,) for resource in dispatched_resources
            ]
        if dispatched_parts:
            plan.parts_involved = list(plan.parts_involved or []) + list(
                dispatched_parts
            )
        start = self._time.to_datetime(start_tick)
        end = self._time.to_datetime(end_tick)
        actual = plan.create_actual(
            source_application=self._source_application,
            time_specification=True,
            executed_start_time=start,
            process_lead_time=(end - start).total_seconds(),
        )
        # exact tick time; create_actual rounds the lead time to whole seconds
        actual.executed_end_time = end
        actual.execute()
        if self._sink is not None:
            self._sink(actual)
        self._resync(plan, actual)
        return actual

    def _resync(self, plan: ProcessExecution, actual: ProcessExecution) -> None:
        """Set the ledger locations of all involved parts from the StateModel."""
        parts = {id(e[0]): e[0] for e in (plan.parts_involved or [])}
        parts.update({id(e[0]): e[0] for e in (actual.parts_involved or [])})
        for part in parts.values():
            situated_in = part.situated_in
            location = (
                owner_of(situated_in) if isinstance(situated_in, Resource) else None
            )
            self._material.move(part, location)
