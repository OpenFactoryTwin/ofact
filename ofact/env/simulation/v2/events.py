# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file holds the events, states and plan view of the v2 simulation execution.

Example:
    view = read_plan(plan_process_execution)
    print(view.planned_start, [p.part.name for p in view.parts])
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum, IntEnum
from typing import TYPE_CHECKING, Any, Optional, Protocol

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.env.simulation.v2.ledgers import owner_of
from ofact.twin.state_model.entities import NonStationaryResource, StationaryResource
from ofact.twin.state_model.processes import (
    TransitionController,
    get_process_transition_type,
)

if TYPE_CHECKING:
    from ofact.env.simulation.v2.claim import BlockingReason
    from ofact.twin.state_model.entities import Entity, Resource
    from ofact.twin.state_model.processes import ProcessExecution


class EventKind(IntEnum):
    """Engine event kinds; the value is the tie-break within one tick (ADR 0020 section 5a)."""

    FINISH = 0  # release gates first ...
    START_DUE = 1  # ... then try starts ...
    RETRY = 2  # ... then timed retries (working time / repair) ...
    EXPIRE = 3  # ... and fail only what still could not start
    RESOURCE_FAILURE = (
        4  # report a failure / repair of a paused ProcessExecution (ADR 0036)
    )


class ExecutionState(str, Enum):
    """Lifecycle of a planned process execution inside the engine."""

    ADMITTED = "admitted"
    BLOCKED = "blocked"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class PlannedPart:
    """A part of a plan-PE with its input/output behaviour."""

    part: Entity
    created: bool = False  # created by the process: no gate, it does not exist yet
    exists_after: bool = True  # still exists after the process (moved to destination)
    main: bool = False  # main entity (workpiece) of the process


@dataclass(frozen=True, slots=True)
class DispatchedResource:
    """A further resource the plan-PE leaves open (allocation mode ``dispatched``)."""

    entity_type: Any
    main: bool = False  # the open resource is the main resource of the group


@dataclass(frozen=True, slots=True)
class DispatchedDemand:
    """An input part the plan-PE leaves open (allocation mode ``dispatched``)."""

    entity_type: Any
    node: Any  # entity transformation node of the process
    location: Resource


@dataclass(frozen=True, slots=True)
class PlanView:
    """What the engine needs to know about a plan-PE."""

    planned_start: datetime
    exclusive_resources: tuple[Resource, ...]
    parts: tuple[PlannedPart, ...] = ()
    origin: Optional[Resource] = None
    destination: Optional[Resource] = None
    dispatched: tuple[DispatchedDemand, ...] = ()
    dispatched_resources: tuple[DispatchedResource, ...] = ()
    # station -> station: parts ride on the transport resource
    is_transport: bool = False
    # holds the main part during the process (ADR 0022)
    carrier: Optional[Resource] = None
    # every resource used, also locations: their working times apply (ADR 0055)
    timed_resources: tuple[Resource, ...] = ()

    @property
    def working_time_resources(self) -> tuple[Resource, ...]:
        """Resources whose working times the process keeps (ADR 0055)."""
        return self.timed_resources or self.exclusive_resources

    @property
    def moves_parts(self) -> bool:
        """True if existing parts change location (origin and destination differ).

        A transport (no base area intersection of origin and destination) moves
        the transport resource only; the parts on it keep their location.
        """
        return (
            not self.is_transport
            and self.destination is not None
            and self.destination is not self.origin
        )

    def part_origin(self, planned: PlannedPart) -> Optional[Resource]:
        """Where a part must be at the start: on the carrier (main part), anywhere
        not taken (transport), else at the origin."""
        if self.is_transport:
            return None  # rides along
        if planned.main and self.carrier is not None:
            return self.carrier
        return self.origin


def read_plan(process_execution: ProcessExecution) -> PlanView:
    """Build the engine's view of a plan-PE.

    Exclusive resources are the main resource plus every non-stationary resource
    used (AGV, worker); other stationary resources act as locations whose
    capacity the storage gates check. Input parts of the process (ingredients,
    sub entities) that the plan-PE leaves open become dispatched demand at the
    origin (or the main resource).
    """
    parts = []
    for entry in process_execution.parts_involved or []:
        node = entry[1] if len(entry) > 1 else None
        parts.append(
            PlannedPart(
                part=entry[0],
                created=bool(node is not None and node.io_behaviour_created()),
                exists_after=node is None or node.io_behaviour_exist(),
                main=bool(node is not None and node.transformation_type_main_entity()),
            )
        )
    main_resource = process_execution.main_resource
    exclusive = [main_resource] if main_resource is not None else []
    for resource in process_execution.get_resources():
        if isinstance(resource, NonStationaryResource) and resource not in exclusive:
            exclusive.append(resource)
    origin = owner_of(process_execution.origin)
    return PlanView(
        is_transport=_is_transport(process_execution),
        carrier=_carrier_of(process_execution, main_resource),
        planned_start=process_execution.executed_start_time,
        exclusive_resources=tuple(exclusive),
        timed_resources=tuple(
            dict.fromkeys([*exclusive, *process_execution.get_resources()])
        ),
        parts=tuple(parts),
        origin=origin,
        destination=owner_of(process_execution.destination),
        dispatched=_dispatched_demand(process_execution, origin or main_resource),
        dispatched_resources=_open_resources(process_execution),
    )


_DISPATCHABLE = ("INGREDIENT", "SUB_ENTITY")


def _part_count(node) -> int:
    """Whole number of parts of a node (``1.0`` -> 1); fractional amounts are rejected."""
    if node.amount != int(node.amount):
        raise ValueError(
            f"fractional amount {node.amount} of {node.entity_type.name} is not supported"
        )
    return int(node.amount)


def _open_resources(process_execution: ProcessExecution) -> tuple:
    """Resource types of the fitting resource group the plan-PE does not name."""
    given = list(process_execution.get_resources())
    model = process_execution.process.resource_controller.resource_model
    for group in model.resource_groups:
        remaining = list(group.resources)
        fits = True
        for resource in given:
            match = next(
                (
                    t
                    for t in remaining
                    if resource.entity_type.check_entity_type_match(t)
                ),
                None,
            )
            if match is None:
                fits = False
                break
            remaining.remove(match)
        if fits:
            main_ids = {id(t) for t in group.main_resources}
            return tuple(
                DispatchedResource(t, main=id(t) in main_ids) for t in remaining
            )
    return ()


def _carrier_of(process_execution: ProcessExecution, main_resource) -> Optional[Any]:
    """The carrier among the resources: a moving resource, not the main resource,
    matching a SUPPORT node of the process (ADR 0022)."""
    support_types = [
        node.entity_type
        for node in process_execution.process.transformation_controller.get_root_nodes()
        if node.transformation_type.name == "SUPPORT"
    ]
    if not support_types:
        return None
    for resource in process_execution.get_resources():
        if resource is main_resource or not isinstance(resource, NonStationaryResource):
            continue
        if any(resource.entity_type.check_entity_type_match(t) for t in support_types):
            return resource
    return None


def _is_transport(process_execution: ProcessExecution) -> bool:
    """True if the StateModel executes the plan-PE as a transport (position change)."""
    origin, destination = process_execution.origin, process_execution.destination
    if not (
        isinstance(origin, StationaryResource)
        and isinstance(destination, StationaryResource)
    ):
        return False
    transition_type, _ = get_process_transition_type(origin, destination, "PlanView")
    return transition_type == TransitionController.Types.TRANSPORT


def _dispatched_demand(process_execution, location) -> tuple[DispatchedDemand, ...]:
    """Input nodes of the process that no part of the plan-PE covers."""
    if location is None:
        return ()
    covered = {
        id(entry[1])
        for entry in process_execution.parts_involved or []
        if len(entry) > 1
    }
    demand = []
    for node in process_execution.process.transformation_controller.get_root_nodes():
        if id(node) in covered or node.io_behaviour_created():
            continue
        if node.transformation_type.name not in _DISPATCHABLE:
            continue
        demand.extend(
            DispatchedDemand(node.entity_type, node, location)
            for _ in range(_part_count(node))
        )
    return tuple(demand)


class ExecutionFeedback(Protocol):
    """Receiver of the engine's feedback (ADR 0020 section 7)."""

    def on_started(self, process_execution: Any, tick: int) -> None:
        """All gates claimed; the process execution runs."""

    def on_finished(self, process_execution: Any, actual: Any, tick: int) -> None:
        """The process execution finished; ``actual`` is the actual-PE, if built."""

    def on_failed(
        self, process_execution: Any, reason: BlockingReason, tick: int
    ) -> None:
        """The allowed start delay expired; ``reason`` names the blocking gate."""

    def on_deadlock(self, report: list[tuple[Any, BlockingReason]], tick: int) -> None:
        """All admitted process executions are blocked and nothing else can happen."""

    def on_resource_failed(self, failure: Any, tick: int) -> None:
        """A resource failed; its running ProcessExecution pauses (ADR 0036).

        Only called when the engine has a ResourceFailureClock.
        """

    def on_resource_repaired(self, failure: Any, tick: int) -> None:
        """The repair of a failed resource ended; its ProcessExecution goes on."""


class NoFeedback:
    """Feedback receiver that ignores everything (default)."""

    def on_started(self, process_execution, tick):
        """Ignore the start."""

    def on_finished(self, process_execution, actual, tick):
        """Ignore the finish."""

    def on_failed(self, process_execution, reason, tick):
        """Ignore the failure."""

    def on_deadlock(self, report, tick):
        """Ignore the deadlock report."""

    def on_resource_failed(self, failure, tick):
        """Ignore the resource failure."""

    def on_resource_repaired(self, failure, tick):
        """Ignore the repair end."""
