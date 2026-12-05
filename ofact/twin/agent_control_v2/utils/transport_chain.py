# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file derives the transport chain a transporting ResourceAgent books as one unit.

For "move part P from L1 to L2" the chain consists of, derived from the
transition models of the agent's processes (not from process names):

0. access — empty move of the carrier from where it is to L1 (only if it is
   elsewhere and an access process exists; ADR 0022),
1. pick up at the origin — resource assignment transition L1 -> carrier
   (optional; skipped if P is already on the carrier),
2. transport — transport transition L1 -> L2 (required),
3. drop off at the destination — resource assignment transition carrier -> L2
   (optional; skipped with ``keep_on_carrier``).

Example:
    chain = derive_transport_chain(capabilities.values(), transport, warehouse, printer, [agv])
    print([step.process.name for step in chain.steps], chain.duration_ticks)
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Optional

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.twin.state_model.entities import Storage

if TYPE_CHECKING:
    from ofact.twin.agent_control_v2.services.process_organisation import (
        ProcessCapability,
    )


@dataclass(frozen=True, slots=True)
class TransportChain:
    """Process steps that move one part from an origin to a destination."""

    steps: tuple[ProcessCapability, ...]
    kinds: tuple[str, ...] = ()  # per step: access, pick_up, transport, drop_off
    # per step: duration from the step's origin and destination (T-0128); empty =
    # the steps' own durations (one distance unit)
    step_ticks: tuple[int, ...] = ()

    @property
    def duration_ticks(self) -> int:
        """Sum of the step durations (the chain is booked as one window)."""
        return sum(self.ticks_of(index) for index in range(len(self.steps)))

    def ticks_of(self, index: int) -> int:
        """Duration of step ``index``."""
        if self.step_ticks:
            return self.step_ticks[index]
        return self.steps[index].duration_ticks


def _owners(resources: Iterable[Any]) -> set[int]:
    """ids of the resources, a storage counted as its owner (e.g. the AGV's storage place)."""
    owners = set()
    for resource in resources:
        if isinstance(resource, Storage) and resource.situated_in is not None:
            resource = resource.situated_in
        owners.add(id(resource))
    return owners


def _moves(
    capability: ProcessCapability, origins: set[int], destinations: set[int]
) -> bool:
    process = capability.process
    return bool(
        _owners(process.get_possible_origins()) & origins
        and _owners(process.get_possible_destinations()) & destinations
    )


def derive_transport_chain(
    capabilities: Iterable[ProcessCapability],
    transport: ProcessCapability,
    origin: Any,
    destination: Any,
    carriers: Iterable[Any],
    part_on_carrier: bool = False,
    keep_on_carrier: bool = False,
    carrier_location: Optional[Any] = None,
    part_type: Optional[Any] = None,
) -> Optional[TransportChain]:
    """Build the chain pick up -> transport -> drop off from the agent's capabilities.

    Args:
        capabilities: all processes the agent can perform (Block 1 results).
        transport: the requested transport process.
        origin: resource the part is at.
        destination: resource the part is needed at.
        carriers: the agent's resources that carry the part (e.g. the AGV).
        part_on_carrier: the part is already on the carrier (no pick up).
        keep_on_carrier: the part stays on the carrier (no drop off).
        carrier_location: where the carrier is; elsewhere than the origin ->
            access step first (if an access process connects them).
        part_type: entity type of the moved part; pick up and drop off must
            handle it (e.g. black vs. white t-shirt loading).

    Returns:
        The chain, or None if the transport process does not connect origin and
        destination.
    """
    carriers = list(carriers)
    origin_ids, destination_ids = {id(origin)}, {id(destination)}
    carrier_ids = _owners(carriers)
    if not _moves(transport, origin_ids, destination_ids):
        return None
    capabilities = [c for c in capabilities if c is not transport]
    access = None
    if carrier_location is not None and carrier_location is not origin:
        access = find_access(capabilities, carrier_location, origin, carriers)
    handles = [c for c in capabilities if _handles(c, part_type)]
    pick_up = None
    if not part_on_carrier:
        pick_up = next((c for c in handles if _moves(c, origin_ids, carrier_ids)), None)
    drop_off = None
    if not keep_on_carrier:
        drop_off = next(
            (c for c in handles if _moves(c, carrier_ids, destination_ids)), None
        )
    named = [
        (step, kind)
        for step, kind in (
            (access, "access"),
            (pick_up, "pick_up"),
            (transport, "transport"),
            (drop_off, "drop_off"),
        )
        if step is not None
    ]
    return TransportChain(
        steps=tuple(step for step, _ in named), kinds=tuple(k for _, k in named)
    )


def find_access(
    capabilities: Iterable[ProcessCapability],
    carrier_location: Any,
    station: Any,
    carriers: Iterable[Any],
) -> Optional[ProcessCapability]:
    """The empty move of the carrier from where it is to a station (ADR 0022).

    Args:
        capabilities: processes the agent can perform.
        carrier_location: where the carrier is.
        station: where the carrier is needed (e.g. the warehouse of a pick up).
        carriers: the carriers that may move.

    Returns:
        The first access process connecting both, or None.
    """
    carriers = list(carriers)
    return next(
        (
            c
            for c in capabilities
            if _moves(c, {id(carrier_location)}, {id(station)})
            and moves_carrier(c, carriers)
        ),
        None,
    )


def _handles(capability: ProcessCapability, part_type: Optional[Any]) -> bool:
    """True if no type is given or the step's main entity matches the part."""
    if part_type is None:
        return True
    demand = capability.main_part_demand
    return demand is not None and part_type.check_entity_type_match(demand.entity_type)


def moves_carrier(capability: ProcessCapability, carriers: list) -> bool:
    """True if the process moves the carrier empty: its main entity is the carrier
    itself, or it needs no part at all (e.g. a generated 'transport access', T-0330)."""
    demand = capability.main_part_demand
    if demand is None:
        return True
    return any(
        carrier.entity_type.check_entity_type_match(demand.entity_type)
        for carrier in carriers
    )
