# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file builds the plan-PEs a ResourceAgent hands to the simulation execution (Block 5).

One committed booking becomes one plan-PE, or one plan-PE per step of a
transport chain with consecutive planned starts. Pre-planned entities (main
resource, main part) are concrete; dispatched parts stay open (the simulation
execution picks them at start).

Origin and destination of every step follow its transition model: a step whose
possible origins contain the request's origin starts there, otherwise at the
carrier; the same for destinations. For ``pick up`` -> ``transport`` -> ``drop off``
this gives origin -> carrier, origin -> destination (the carrier moves, the part
rides on it) and carrier -> destination.

Example:
    steps = build_plan_process_executions(capability, None, booking, shirt, None, None, clock)
    for plan_pe in steps:
        change_handler.submit(plan_pe, receiver=resource_agent)
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Optional, Protocol

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.services.process_organisation import (
    location_of,
    step_duration_ticks,
)
from ofact.twin.state_model.entities import StationaryResource
from ofact.twin.state_model.processes import ProcessExecution

if TYPE_CHECKING:
    from datetime import datetime, timedelta

    from ofact.twin.agent_control_v2.agent_context.resource import (
        ScheduledProcessExecution,
    )
    from ofact.twin.agent_control_v2.services.process_organisation import (
        ProcessCapability,
    )
    from ofact.twin.agent_control_v2.utils.transport_chain import TransportChain

PLANNED_QUALITY = 1.0  # quality a plan-PE expects (required by the consistency check)


class CalendarTime(Protocol):
    """Tick -> calendar time (satisfied by the time provider / clock)."""

    def get_datetime(self, tick: Optional[int] = None) -> datetime:
        """Calendar time of ``tick``."""


def _locations(
    chain: TransportChain, origin: Any, destination: Any, carrier: Any
) -> list[tuple[Any, Any]]:
    """(origin, destination) of every chain step from its transition model."""
    locations = []
    for step in chain.steps:
        process = step.process
        start = origin if _contains(process.get_possible_origins(), origin) else carrier
        end = (
            destination
            if _contains(process.get_possible_destinations(), destination)
            else carrier
        )
        locations.append((start, end))
    return locations


_UNRESOLVED = object()


def _first_allowed(allowed: list[Any], candidates: list[Any]) -> Any:
    """First candidate the transition model allows, else its only entry (ADR 0032)."""
    if not allowed:
        return None  # the process needs no location (e.g. delivery out of the plant)
    for candidate in candidates:
        if candidate is not None and _contains(allowed, candidate):
            return candidate
    return allowed[0] if len(allowed) == 1 else _UNRESOLVED


def single_process_locations(
    process: Any,
    resource: Any,
    origin: Optional[Any] = None,
    destination: Optional[Any] = None,
    main_entity: Optional[Any] = None,
    carrier: Optional[Any] = None,
) -> Optional[tuple[Any, Any]]:
    """Origin and destination of a single process (no transport chain, ADR 0032).

    Both are compatible with the process's TransitionModel and the route of the
    main entity (Part or Resource with Transformation Type ``MAIN_ENTITY``).

    Args:
        process: the process to execute.
        resource: the executing (main) resource.
        origin: origin named by the request, if any.
        destination: destination named by the request, if any.
        main_entity: the main entity, whose location is an origin candidate.
        carrier: the Order's carrier, a destination candidate.

    Returns:
        ``(origin, destination)``; None if the TransitionModel allows none of
        the candidates.
    """
    entity_location = location_of(main_entity) if main_entity is not None else None
    start = _first_allowed(
        process.get_possible_origins(), [origin, resource, entity_location]
    )
    end = _first_allowed(
        process.get_possible_destinations(), [destination, resource, carrier]
    )
    if start is _UNRESOLVED or end is _UNRESOLVED:
        return None
    return start, end


def _contains(resources: list[Any], resource: Any) -> bool:
    """True if ``resource`` (or its owner, for a storage) is among ``resources``."""
    return any(
        candidate is resource or getattr(candidate, "situated_in", None) is resource
        for candidate in resources
    )


def _locations_by_kind(
    chain: TransportChain,
    origin: Any,
    destination: Any,
    carrier: Any,
    carrier_location: Optional[Any],
) -> list[tuple[Any, Any]]:
    """(origin, destination) per step from the step kinds (chains with an access step)."""
    by_kind = {
        "access": (carrier_location, origin),
        "pick_up": (origin, carrier),
        "transport": (origin, destination),
        "drop_off": (carrier, destination),
        "process": (carrier, destination),  # main part leaves the carrier
    }
    return [by_kind[kind] for kind in chain.kinds]


def step_locations(
    chain: TransportChain,
    origin: Any,
    destination: Any,
    carrier: Any,
    carrier_location: Optional[Any] = None,
) -> list[tuple[Any, Any]]:
    """(origin, destination) of every chain step, as the plan-PEs will carry them."""
    if "access" in chain.kinds or "process" in chain.kinds:
        return _locations_by_kind(chain, origin, destination, carrier, carrier_location)
    return _locations(chain, origin, destination, carrier)


def with_step_durations(
    chain: TransportChain,
    origin: Any,
    destination: Any,
    carrier: Any,
    carrier_location: Optional[Any],
    tick_duration: timedelta,
) -> TransportChain:
    """The chain with one duration per step from the step's distance (T-0128).

    Where the carrier itself is origin or destination of a step, its planned
    location is used, so a pick up includes the approach of the carrier; after
    each step the carrier is at the step's stationary end.

    Args:
        chain: the derived chain.
        origin: where the part starts.
        destination: where the part is needed.
        carrier: the moving main resource of the chain.
        carrier_location: where the carrier is before the chain; None = its
            current position in the StateModel.
        tick_duration: length of one tick.
    """
    carrier_at = carrier_location
    ticks = []
    for step, (start, end) in zip(
        chain.steps,
        step_locations(chain, origin, destination, carrier, carrier_location),
    ):
        effective_start = carrier_at if start is carrier and carrier_at else start
        effective_end = carrier_at if end is carrier and carrier_at else end
        ticks.append(
            step_duration_ticks(step, effective_start, effective_end, tick_duration)
        )
        stationary_end = start if end is carrier else end
        if stationary_end is not None and stationary_end is not carrier:
            carrier_at = stationary_end
    return replace(chain, step_ticks=tuple(ticks))


def further_stationary_resources(
    step: Any, locations: tuple, listed: list
) -> list[Any]:
    """Origin / destination of a step that are further resources of its Resource Group.

    A further stationary resource (e.g. the warehouse a part is loaded from) is
    recorded in the ProcessExecution, not booked (E-023 F14): it is a stationary
    location whose Entity Type is a further (not main, not carrier) resource of the
    step's Resource Group.

    Args:
        step: The process capability of the step (its Resource Group and carrier type).
        locations: Origin and destination of the step.
        listed: Resources already in the ProcessExecution.

    Returns:
        The stationary resources to add, without duplicates.
    """
    group = getattr(step, "resource_group", None)
    if group is None:
        return []
    main_ids = {id(t) for t in group.main_resources}
    carrier_type = getattr(step, "carrier_type", None)
    further = [
        t
        for t in group.resources
        if id(t) not in main_ids
        and not (carrier_type is not None and carrier_type.check_entity_type_match(t))
    ]
    added: list[Any] = []
    for location in locations:
        if (
            isinstance(location, StationaryResource)
            and location not in listed
            and location not in added
            and any(t.check_entity_type_match(location.entity_type) for t in further)
        ):
            added.append(location)
    return added


def build_plan_process_executions(
    capability: ProcessCapability,
    chain: Optional[TransportChain],
    booking: ScheduledProcessExecution,
    main_part: Optional[Any],
    origin: Optional[Any],
    destination: Optional[Any],
    time: CalendarTime,
    carrier_location: Optional[Any] = None,
    support_resources: tuple = (),
    order_carrier: Optional[Any] = None,
    order: Optional[Any] = None,
) -> list[ProcessExecution]:
    """Build the plan-PE(s) of one committed booking of the local schedule.

    Args:
        capability: Block 1 result of the requested process (its resource is the main resource).
        chain: transport chain of the request, or None for a single process.
        booking: the committed entry of the local schedule (planned start).
        main_part: the main part (pre-planned), or None.
        origin: where the main part starts (transport), or None = at the resource.
        destination: where the main part ends (transport), or None = at the resource.
        time: tick -> calendar time.
        carrier_location: where the carrier is before an access step.
        support_resources: further resources of a single process (e.g. the
            carrier the main part is on, ADR 0022).
        order_carrier: the Order's carrier, a destination candidate (ADR 0032).
        order: the State Model Order the booking serves (E-023 F13), or None.

    Returns:
        The plan-PEs in execution order.
    """
    resource = capability.resource
    if chain is None:
        steps = [capability]
        process = capability.process
        carrier = order_carrier or next(
            (r for r in support_resources if r is not None and r is not resource), None
        )
        resolved = single_process_locations(  # ADR 0032
            process, resource, origin, destination, main_part, carrier
        )
        if resolved is None:  # Block 1 refuses such requests; keep the old default
            resolved = (
                origin or (resource if process.get_possible_origins() else None),
                destination
                or (resource if process.get_possible_destinations() else None),
            )
        locations = [resolved]
    else:
        steps = list(chain.steps)
        locations = step_locations(
            chain, origin, destination, resource, carrier_location
        )
    plan_pes = []
    start_tick = booking.plan_start
    for index, (step, (step_origin, step_destination)) in enumerate(
        zip(steps, locations)
    ):
        duration = chain.ticks_of(index) if chain is not None else step.duration_ticks
        end_tick = start_tick + duration
        demand = step.main_part_demand
        parts = (
            [(main_part, demand.node)]
            if main_part is not None
            and demand is not None
            and main_part.entity_type.check_entity_type_match(demand.entity_type)
            else []  # e.g. access: the carrier moves empty
        )
        used = [resource] + (list(support_resources) if chain is None else [])
        used += further_stationary_resources(
            step, (step_origin, step_destination), used
        )
        plan_pes.append(
            ProcessExecution(
                event_type=ProcessExecution.EventTypes.PLAN,
                process=step.process,
                executed_start_time=time.get_datetime(start_tick),
                executed_end_time=time.get_datetime(end_tick),
                parts_involved=parts,
                resources_used=[(r,) for r in used],
                main_resource=resource,
                origin=step_origin,
                destination=step_destination,
                resulting_quality=PLANNED_QUALITY,
                order=order,
            )
        )
        start_tick = end_tick
    return plan_pes


@dataclass(frozen=True, slots=True)
class CommitmentPlan:
    """The plan-PEs of one committed request and whether its finish ends the carrier binding.

    Attributes:
        plan_pes: one plan-PE, or one per step of a transport chain.
        ends_binding: finishing the last step ends the carrier binding (ADR 0022).
    """

    plan_pes: list
    ends_binding: bool


def plan_process_executions_of_commitment(
    capability: Any,
    chain: Optional[Any],
    booking: Any,
    *,
    resource: Optional[Any],
    origin: Optional[Any],
    destination: Optional[Any],
    carrier_location: Optional[Any],
    chain_end: Optional[Any],
    branch_carrier: Optional[Any],
    order_carrier: Optional[Any],
    main_part: Optional[Any],
    order: Optional[Any],
    time: Any,
    bound_order_id: Optional[Any],
    related_order_id: Optional[Any],
) -> CommitmentPlan:
    """Plan the ProcessExecutions of a committed request (Block 5).

    Origin and destination follow the transport chain: a carrier process runs from
    the carrier location to the chain end, an approach to a pick up ends at the
    station of the pick up (T-0330). A single process gets the carrier of its supply
    branch, else the Order's carrier if the Resource Group asks for it (ADR 0034).

    Args:
        capability: the ProcessCapability that answered the request.
        chain: the transport chain of the request, or None for a single process.
        booking: the committed entry of the local schedule.
        resource: the resource that executes the request.
        origin: origin resource of the request.
        destination: destination resource of the request.
        carrier_location: where the carrier is when the chain starts.
        chain_end: where the chain ends.
        branch_carrier: the carrier of the supply branch, if any.
        order_carrier: the carrier bound to the Order, if any.
        main_part: the main part of the request.
        order: the Order of the request.
        time: the time provider (tick to datetime).
        bound_order_id: the Order the executing resource (or carrier) is bound to.
        related_order_id: the Order the request belongs to.

    Returns:
        The plan-PEs and whether their finish ends the carrier binding.
    """
    if chain is not None and "process" in chain.kinds:  # carrier process
        origin, destination = carrier_location, chain_end
    elif chain is not None and chain.kinds == ("access", "pick_up"):
        origin = chain_end  # the station of the pick up (T-0330)
    carrier = branch_carrier
    if carrier is None and chain is None:
        carrier = provided_carrier(order_carrier, capability, resource)
    plan_pes = build_plan_process_executions(
        capability,
        chain,
        booking,
        main_part=main_part,
        origin=origin,
        destination=destination,
        time=time,
        carrier_location=carrier_location,
        support_resources=(carrier,) if carrier is not None else (),
        order_carrier=order_carrier,
        order=order,
    )
    bound = bound_order_id is not None and related_order_id == bound_order_id
    ends_binding = (
        chain is not None
        and chain.kinds[-1:] in (("drop_off",), ("process",))
        and bound
    ) or (
        chain is None
        and bound
        and leaves_on_carrier(
            capability.process, resource, origin, destination, main_part, order_carrier
        )
    )
    return CommitmentPlan(plan_pes, bool(ends_binding))


def provided_carrier(
    order_carrier: Optional[Any], capability: Any, resource: Optional[Any]
) -> Optional[Any]:
    """The Order's bound carrier as further resource of a single process (ADR 0034).

    Only if its Entity Type is in the Resource Group and it is not the
    executing resource itself.

    Args:
        order_carrier: the carrier bound to the Order, if any.
        capability: the ProcessCapability of the single process.
        resource: the executing resource.

    Returns:
        The carrier, or None.
    """
    group = capability.resource_group
    if order_carrier is None or order_carrier is resource or group is None:
        return None
    if any(
        t.check_entity_type_match(order_carrier.entity_type) for t in group.resources
    ):
        return order_carrier
    return None


def leaves_on_carrier(
    process: Any,
    resource: Optional[Any],
    origin: Optional[Any],
    destination: Optional[Any],
    main_part: Optional[Any],
    order_carrier: Optional[Any],
) -> bool:
    """A single process that starts on the carrier and ends elsewhere (ADR 0034).

    Args:
        process: the process of the request.
        resource: the executing resource (the carrier).
        origin: origin resource of the request.
        destination: destination resource of the request.
        main_part: the main part of the request.
        order_carrier: the carrier bound to the Order, if any.

    Returns:
        True if the process starts at the resource and ends at another one.
    """
    resolved = single_process_locations(
        process, resource, origin, destination, main_part, order_carrier
    )
    return (
        resolved is not None
        and resolved[0] is resource
        and resolved[1] is not None
        and resolved[1] is not resource
    )
