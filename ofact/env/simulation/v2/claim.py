# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the gate model and the all-or-nothing claim of the v2 simulation execution.

Each gate stands for one thing a planned process execution needs at its start;
a busy gate names the blocking reason reported to the agents (ADR 0020 section 3).

Example:
    gates = [ResourceGate(agv, ledgers.resources), PartGate(shirt, warehouse, ledgers.material)]
    result = ClaimEngine.try_claim(process_execution, gates, now=12)
    if not result.ok:
        print(result.blocker.reason)
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Callable, Hashable, Optional

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports

if TYPE_CHECKING:
    from ofact.env.simulation.v2.routing import Entering, Route, RoutePlanner
    from ofact.env.simulation.v2.sequences import EntitySequences
    from ofact.env.simulation.v2.ledgers import (
        MaterialLedger,
        ResourceLedger,
        StorageLedger,
    )
    from ofact.twin.state_model.entities import Entity, EntityType, Resource
    from ofact.twin.state_model.processes import ProcessExecution


class BlockingReason(str, Enum):
    """Why a planned process execution cannot start (reported to the agents)."""

    PREDECESSOR_NOT_FINISHED = "predecessor_not_finished"  # planned order (3a)
    RESOURCE_NOT_AVAILABLE = "resource_not_available"  # working time / down
    RESOURCE_OCCUPIED = "resource_occupied"
    PART_NOT_AT_ORIGIN = "part_not_at_origin"
    PART_NOT_AVAILABLE = "part_not_available"  # no free dispatched part
    STORAGE_FULL = "storage_full"
    ROUTE_BLOCKED = "route_blocked"  # no route in the horizon (ADR 0062)


def _sort_key(entity) -> int:
    identification = getattr(entity, "identification", None)
    return identification if identification is not None else id(entity)


class Gate:
    """Something a process execution needs at its start.

    Subclasses define ``kind`` (claim order), ``reason`` and the claim logic.
    ``watch_key`` is the key a blocked process execution waits on; None means
    the gate is time-based and blocked process executions retry at
    ``retry_at``.
    """

    kind: int = 0
    reason: BlockingReason

    @property
    def watch_key(self) -> Optional[Hashable]:
        """Key in the WatcherIndex, or None for time-based gates."""
        return None

    @property
    def order_key(self) -> tuple:
        """Deterministic claim order: gate kind, then entity identification."""
        return (self.kind, 0)

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        """Claim the gate for the process execution; return False if busy."""
        raise NotImplementedError

    def undo(self, process_execution: ProcessExecution) -> None:
        """Roll back a successful claim (another gate of the same claim was busy)."""

    def release(self, process_execution: ProcessExecution) -> None:
        """Release the gate when the process execution finished."""


class SequenceGate(Gate):
    """The plan-PE is the head of the planned order of an entity (ADR 0020 section 3a)."""

    kind = -1
    reason = BlockingReason.PREDECESSOR_NOT_FINISHED

    def __init__(self, entity, sequences: EntitySequences) -> None:
        self.entity = entity
        self._sequences = sequences

    @property
    def watch_key(self) -> Hashable:
        return ("sequence", self.entity)

    @property
    def order_key(self) -> tuple:
        return (self.kind, _sort_key(self.entity))

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        return self._sequences.is_head(self.entity, process_execution)


class ResourceTimeGate(Gate):
    """The resource is inside its working time and not down."""

    kind = 0
    reason = BlockingReason.RESOURCE_NOT_AVAILABLE

    def __init__(self, resource: Resource, resources: ResourceLedger) -> None:
        self.resource = resource
        self._resources = resources
        self.retry_at: Optional[int] = None

    @property
    def order_key(self) -> tuple:
        return (self.kind, _sort_key(self.resource))

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        until = self._resources.unavailable_until(self.resource)
        if until is not None and until > now:
            self.retry_at = until
            return False
        self.retry_at = None
        return True


class ResourceGate(Gate):
    """The resource is not held by another running process execution."""

    kind = 1
    reason = BlockingReason.RESOURCE_OCCUPIED

    def __init__(self, resource: Resource, resources: ResourceLedger) -> None:
        self.resource = resource
        self._resources = resources

    @property
    def watch_key(self) -> Hashable:
        return ("resource", self.resource)

    @property
    def order_key(self) -> tuple:
        return (self.kind, _sort_key(self.resource))

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        if not self._resources.is_free(self.resource):
            return False
        self._resources.occupy(self.resource, process_execution)
        return True

    def undo(self, process_execution: ProcessExecution) -> None:
        self._resources.release(self.resource, process_execution)

    release = undo


class ResourcePoolGate(Gate):
    """Any free resource of an entity type (further resource, allocation mode ``dispatched``)."""

    kind = 1
    reason = BlockingReason.RESOURCE_OCCUPIED

    def __init__(self, entity_type, resources: ResourceLedger) -> None:
        self.entity_type = entity_type
        self._resources = resources
        self.bound_resource: Optional[Resource] = None

    @property
    def watch_key(self) -> Hashable:
        return ("resource_pool", self.entity_type)

    @property
    def order_key(self) -> tuple:
        return (self.kind, _sort_key(self.entity_type))

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        resource = self._resources.pick(self.entity_type, now)
        if resource is None:
            return False
        self._resources.occupy(resource, process_execution)
        self.bound_resource = resource
        return True

    def undo(self, process_execution: ProcessExecution) -> None:
        self._resources.release(self.bound_resource, process_execution)
        self.bound_resource = None

    def release(self, process_execution: ProcessExecution) -> None:
        self._resources.release(self.bound_resource, process_execution)


class CarrierGate(Gate):
    """The carrier that holds the main part is at the origin station (E-027 F29).

    The station of a carrier is the destination of the last transport that moved it;
    while it is unknown, the gate is free.
    """

    kind = 2
    reason = BlockingReason.PART_NOT_AT_ORIGIN

    def __init__(
        self, carrier: Resource, origin: Resource, stations: dict[Resource, Resource]
    ) -> None:
        self.carrier = carrier
        self.origin = origin
        self._stations = stations

    @property
    def watch_key(self) -> Hashable:
        return ("carrier", self.carrier)

    @property
    def order_key(self) -> tuple:
        return (self.kind, _sort_key(self.carrier))

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        station = self._stations.get(self.carrier)
        return station is None or station is self.origin


class PartGate(Gate):
    """A pre-planned part is at the origin and not taken (no origin: only not taken)."""

    kind = 2
    reason = BlockingReason.PART_NOT_AT_ORIGIN

    def __init__(
        self, part: Entity, origin: Optional[Resource], material: MaterialLedger
    ) -> None:
        self.part = part
        self.origin = origin
        self._material = material

    @property
    def watch_key(self) -> Hashable:
        return ("part", self.part)

    @property
    def order_key(self) -> tuple:
        return (self.kind, _sort_key(self.part))

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        if self.origin is None:
            available = self._material.taken_by(self.part) is None
        else:
            available = self._material.is_available_at(self.part, self.origin)
        if not available:
            return False
        self._material.take(self.part, process_execution)
        return True

    def undo(self, process_execution: ProcessExecution) -> None:
        self._material.release(self.part, process_execution)

    release = undo


class PoolGate(Gate):
    """Any free part of an entity type at a location (allocation mode ``dispatched``)."""

    kind = 3
    reason = BlockingReason.PART_NOT_AVAILABLE

    def __init__(
        self,
        entity_type: EntityType,
        location: Resource,
        material: MaterialLedger,
        node=None,
    ) -> None:
        self.entity_type = entity_type
        self.location = location
        self._material = material
        self.node = node  # entity transformation node the bound part fills
        self.bound_part: Optional[Entity] = None

    @property
    def watch_key(self) -> Hashable:
        return ("pool", self.entity_type, self.location)

    @property
    def order_key(self) -> tuple:
        return (self.kind, _sort_key(self.entity_type), _sort_key(self.location))

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        part = self._material.pick(self.entity_type, self.location)
        if part is None:
            return False
        self._material.take(part, process_execution)
        self.bound_part = part
        return True

    def undo(self, process_execution: ProcessExecution) -> None:
        self._material.release(self.bound_part, process_execution)
        self.bound_part = None

    def release(self, process_execution: ProcessExecution) -> None:
        self._material.release(self.bound_part, process_execution)


class StorageGate(Gate):
    """The destination has a free slot for the moved entity's type."""

    kind = 4
    reason = BlockingReason.STORAGE_FULL

    def __init__(
        self, resource: Resource, entity_type: EntityType, storage: StorageLedger
    ) -> None:
        self.resource = resource
        self.entity_type = entity_type
        self._storage = storage

    @property
    def watch_key(self) -> Hashable:
        return ("storage", self.resource, self.entity_type)

    @property
    def order_key(self) -> tuple:
        return (self.kind, _sort_key(self.resource), _sort_key(self.entity_type))

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        if not self._storage.has_room(self.resource, self.entity_type):
            return False
        self._storage.reserve(self.resource, self.entity_type)
        return True

    def undo(self, process_execution: ProcessExecution) -> None:
        self._storage.cancel_reservation(self.resource, self.entity_type)

    def release(self, process_execution: ProcessExecution) -> None:
        self._storage.occupy_reserved(self.resource, self.entity_type)


class RouteGate(Gate):
    """A route of the active moving resource can be reserved (ADR 0062).

    Last in claim order: the search is the most expensive check. Time-based: a
    blocked transport retries after ``retry_ticks``. Without a resource known to
    the route planner, or if the transport cannot have a route at all, the gate is
    free and the transport runs without route (T-0344).
    """

    kind = 5
    reason = BlockingReason.ROUTE_BLOCKED

    def __init__(
        self,
        planner: RoutePlanner,
        origin: Resource,
        destination: Resource,
        resource: Optional[Resource] = None,
        pool_gate: Optional[ResourcePoolGate] = None,
        retry_ticks: int = 5,
    ) -> None:
        self._planner = planner
        self.origin = origin
        self.destination = destination
        self.resource = resource
        self._pool_gate = pool_gate
        self._retry_ticks = retry_ticks
        self.retry_at: Optional[int] = None
        self.route: Optional[Route] = None
        self._watch: Optional[tuple] = None

    @property
    def watch_key(self) -> Optional[Hashable]:
        """Event key while every entry cell of the destination is held, else None."""
        return self._watch

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        self._watch = None
        resource = self.resource
        if resource is None and self._pool_gate is not None:
            resource = self._pool_gate.bound_resource
        if resource is None or not self._planner.knows(resource):
            return True
        if not self._planner.routable(resource, self.origin, self.destination):
            self.retry_at = None
            return True
        route = self._planner.plan(resource, self.origin, self.destination, now)
        if route is None:
            if self._planner.full_site is not None:
                # nothing changes until a held cell is freed: wait for that event
                self._watch = cell_freed_key(self._planner.full_site)
                self.retry_at = None
                return False
            self.retry_at = now + self._retry_ticks
            return False
        self.retry_at = None
        self.route = route
        return True

    def undo(self, process_execution: ProcessExecution) -> None:
        if self.route is not None:
            self._planner.release(self.route)
            self.route = None


class EnterGate(Gate):
    """A held active moving resource may enter its stationary resource (ADR 0063).

    For a Process at a stationary resource (no transport): free if the resource
    holds no cell in front of it; else capacity must be left. Event-based: a blocked
    Process waits until an active moving resource leaves the stationary resource.
    """

    kind = 5
    reason = BlockingReason.RESOURCE_OCCUPIED

    def __init__(
        self,
        planner: RoutePlanner,
        resource: Resource,
        station: Resource,
    ) -> None:
        self._planner = planner
        self.resource = resource
        self.station = station
        self.entering: Optional[Entering] = None

    @property
    def watch_key(self) -> Hashable:
        return station_left_key(self.station)

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        entering = self._planner.enter(self.resource, self.station, now)
        if entering is None:
            return False
        self.entering = entering
        return True

    def undo(self, process_execution: ProcessExecution) -> None:
        if self.entering is not None:
            self._planner.undo_enter(self.entering)
            self.entering = None


class CallOffGate(Gate):
    """A transport to a station starts only when its resource is called (ADR 0063).

    Its Process at the destination must be among the next ones of the planned
    order of the destination, as many as there are places to wait in front of it.
    Event-based: a blocked transport waits until the planned order advances.
    """

    kind = 5
    reason = BlockingReason.PREDECESSOR_NOT_FINISHED

    def __init__(self, destination: Resource, is_called: Callable[[], bool]) -> None:
        self.destination = destination
        self._is_called = is_called

    @property
    def watch_key(self) -> Hashable:
        return call_off_key(self.destination)

    def try_claim(self, process_execution: ProcessExecution, now: int) -> bool:
        return self._is_called()


def call_off_key(station: Hashable) -> tuple:
    """Return the watch key woken when the planned order of the station advances."""
    return ("call_off", station)


def cell_freed_key(station: Hashable) -> tuple:
    """Return the watch key woken when a held cell in front of the station is freed."""
    from ofact.env.simulation.v2.routing import outermost_site

    return ("station_cell_freed", outermost_site(station))


def station_left_key(station: Hashable) -> tuple:
    """Return the watch key woken when an active moving resource leaves the station."""
    from ofact.env.simulation.v2.routing import outermost_site

    return ("station_left", outermost_site(station))


@dataclass(slots=True)
class ClaimResult:
    """Outcome of a claim: all gates taken, or the first busy gate."""

    ok: bool
    blocker: Optional[Gate] = None
    claimed: list[Gate] = field(default_factory=list)


class ClaimEngine:
    """All-or-nothing claim of the gates of one process execution (ADR 0020 section 3)."""

    @staticmethod
    def order(gates: list[Gate]) -> list[Gate]:
        """Return the gates in deterministic claim order."""
        return sorted(gates, key=lambda gate: gate.order_key)

    @staticmethod
    def try_claim(
        process_execution: ProcessExecution, gates: list[Gate], now: int
    ) -> ClaimResult:
        """Claim every gate or none.

        Args:
            process_execution: the planned process execution that wants to start.
            gates: its gates, already in claim order (see ``order``).
            now: current tick.

        Returns:
            ``ClaimResult(ok=True, claimed=gates)`` or ``ClaimResult(ok=False,
            blocker=<first busy gate>)`` with all earlier claims rolled back.
        """
        claimed: list[Gate] = []
        for gate in gates:
            if gate.try_claim(process_execution, now):
                claimed.append(gate)
                continue
            for taken in reversed(claimed):
                taken.undo(process_execution)
            return ClaimResult(ok=False, blocker=gate)
        return ClaimResult(ok=True, claimed=claimed)
