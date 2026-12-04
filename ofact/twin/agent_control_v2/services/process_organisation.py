# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the Process Organisation service of the ResourceAgent (Block 1).

It answers "what do I need for this one process?" from the StateModel: which
processes the agent's resources can perform as main resource (Resource Group),
how long a process takes on the resource (Process Time Model, converted to
ticks once) and which parts it needs (Transformation Model) with their
allocation mode. It also tells where a part currently is (Block 2).

Example:
    capabilities = derive_process_capabilities(resources, processes, tick_duration, allocation)
    capability = capabilities["print_p"]
    print(capability.duration_ticks, [d.entity_type.name for d in capability.part_demand])
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.config.agent_config import AllocationMode, EntityGroup
from ofact.twin.state_model.entities import Storage

if TYPE_CHECKING:
    from ofact.twin.state_model.entities import Entity, EntityType, Resource
    from ofact.twin.state_model.processes import Process

_INPUT_PART_TYPES = ("INGREDIENT", "SUB_ENTITY")


class RefuseReason(str, Enum):
    """Why a ResourceAgent refuses a ProcessExecutionRequest."""

    # no own resource can perform the process as main resource
    NOT_CAPABLE = "not_capable"
    # no free time window of the process duration in the requested window
    NO_SLOT = "no_slot"
    # a needed entity could not be supplied (Block 3)
    NO_SUPPLY = "no_supply"
    # the agent's carrier is bound to another order (ADR 0022)
    CARRIER_BOUND = "carrier_bound"
    # no origin / destination fits the process's TransitionModel (ADR 0032)
    NO_LOCATION = "no_location"


@dataclass(frozen=True, slots=True)
class PartDemand:
    """One input part a process needs."""

    entity_type: EntityType
    node: Any  # entity transformation node
    main_part: bool
    allocation: AllocationMode


@dataclass(frozen=True, slots=True)
class ProcessCapability:
    """What one process needs on one resource of the agent (Block 1 result)."""

    process: Process
    resource: Resource  # the agent's resource acting as main resource
    resource_group: Any
    duration_ticks: int
    part_demand: tuple[PartDemand, ...]
    carrier_type: Optional[Any] = (
        None  # SUPPORT resource holding the main part (ADR 0022)
    )

    @property
    def main_part_demand(self) -> Optional[PartDemand]:
        """The main part (workpiece) the process works on, if any."""
        return next((d for d in self.part_demand if d.main_part), None)


def duration_in_ticks(seconds: float, tick_duration: timedelta) -> int:
    """Convert a lead time to whole ticks (0 stays 0, positive rounds up to >= 1)."""
    if seconds <= 0:
        return 0
    return max(1, math.ceil(timedelta(seconds=seconds) / tick_duration))


def step_duration_ticks(
    capability: ProcessCapability,
    origin: Optional[Any],
    destination: Optional[Any],
    tick_duration: timedelta,
) -> int:
    """Duration of one step from its origin and destination (T-0128).

    For a moving main resource the process time is per distance unit and is
    multiplied by the straight-line distance between the positions of origin and
    destination, as the simulation execution does for the plan-PE
    (``get_expected_process_lead_time``). The distance is passed explicitly:
    ``Process.get_estimated_process_lead_time`` sets it to 0 as soon as origin
    or destination is a moving resource, which would drop the approach of a
    loading step.
    """
    seconds = capability.process.get_estimated_process_lead_time(
        main_resource=capability.resource, distance=_distance(origin, destination)
    )
    return duration_in_ticks(seconds, tick_duration)


def _distance(origin: Optional[Any], destination: Optional[Any]) -> float:
    """Straight-line distance between the positions; 0 if one is unknown."""
    start = getattr(getattr(origin, "physical_body", None), "position", None)
    end = getattr(getattr(destination, "physical_body", None), "position", None)
    if start is None or end is None:
        return 0.0
    return math.dist(start, end)


def derive_process_capabilities(
    resources: Iterable[Resource],
    processes: Iterable[Process],
    tick_duration: timedelta,
    allocation_mode: Mapping[EntityGroup, AllocationMode],
) -> dict[str, ProcessCapability]:
    """Derive, once per agent, which processes its resources can perform.

    The first own resource and the first fitting Resource Group win (alternative
    resource models are out of the MVP).

    Args:
        resources: the agent's resources.
        processes: candidate processes of the StateModel.
        tick_duration: length of one tick (from the time provider).
        allocation_mode: allocation mode per entity group (``ResourceAgentConfig``).

    Returns:
        Process name -> capability.
    """
    resources = list(resources)
    capabilities: dict[str, ProcessCapability] = {}
    for process in processes:
        for resource in resources:
            if not process.check_ability_to_perform_process_as_main_resource(resource):
                continue
            groups = process.get_resource_groups_for_main_resource(resource)
            seconds = process.get_estimated_process_lead_time(main_resource=resource)
            group = groups[0] if groups else None
            capabilities[process.name] = ProcessCapability(
                process=process,
                resource=resource,
                resource_group=group,
                duration_ticks=duration_in_ticks(seconds, tick_duration),
                part_demand=_part_demand(process, allocation_mode),
                carrier_type=carrier_type_of(process, group),
            )
            break
    return capabilities


def _part_demand(
    process: Process, allocation_mode: Mapping[EntityGroup, AllocationMode]
) -> tuple[PartDemand, ...]:
    demand = []
    for node in process.transformation_controller.get_root_nodes():
        if node.io_behaviour_created():
            continue
        if node.transformation_type_main_entity():
            demand.append(
                PartDemand(
                    node.entity_type,
                    node,
                    True,
                    allocation_mode[EntityGroup.MAIN_PART],
                )
            )
        elif node.transformation_type.name in _INPUT_PART_TYPES:
            allocation = allocation_mode[EntityGroup.STANDARD_PARTS]
            demand.extend(
                PartDemand(node.entity_type, node, False, allocation)
                for _ in range(part_count(node))
            )
    return tuple(demand)


def carrier_type_of(process: Process, resource_group: Any) -> Optional[Any]:
    """Entity type of the carrier a process needs: a SUPPORT node matching a further
    (not main) resource of the resource group (ADR 0022), or None."""
    if resource_group is None:
        return None
    main_ids = {id(t) for t in resource_group.main_resources}
    further = [t for t in resource_group.resources if id(t) not in main_ids]
    for node in process.transformation_controller.get_root_nodes():
        if node.transformation_type.name != "SUPPORT":
            continue
        if any(t.check_entity_type_match(node.entity_type) for t in further):
            return node.entity_type
    return None


def part_count(node: Any) -> int:
    """Number of parts a node needs; whole-number floats (``1.0``) are accepted.

    Raises:
        ValueError: a fractional amount (parts are counted, not measured).
    """
    amount = node.amount
    if amount != int(amount):
        raise ValueError(
            f"fractional amount {amount} of {node.entity_type.name} is not supported"
        )
    return int(amount)


def location_of(part: Entity) -> Optional[Resource]:
    """The resource a part is at: the owner of its storage, or the resource itself."""
    situated_in = part.situated_in
    if isinstance(situated_in, Storage) and situated_in.situated_in is not None:
        return situated_in.situated_in
    return situated_in
