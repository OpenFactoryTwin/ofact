# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the state-now bookkeeping of the v2 simulation execution (ADR 0020 section 2).

Three ledgers answer the gate questions of the engine in O(1): is a resource
free, is a part at a location and not taken, is there room for one more entity
of a type at a resource. They hold no calendar; only the engine changes them.

Example:
    ledgers = Ledgers.from_state_model(state_model)
    if ledgers.material.is_available_at(part, origin):
        ledgers.material.take(part, process_execution)
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Optional

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.twin.state_model.entities import NonStationaryResource, Storage

if TYPE_CHECKING:
    from ofact.twin.state_model.entities import Entity, EntityType, Resource
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.state_model.processes import ProcessExecution

_STORAGE_ATTRIBUTES = ("buffer_stations", "storage_places")


def owner_of(resource: Optional[Resource]) -> Optional[Resource]:
    """Return the resource that owns a storage, or the resource itself.

    A part is situated in a ``Storage``; the location that processes refer to
    (origin, destination) is the resource owning that storage.
    """
    if isinstance(resource, Storage) and resource.situated_in is not None:
        return resource.situated_in
    return resource


def storages_of(resource: Resource) -> list[Storage]:
    """Return the storages of a resource (buffer stations or storage places)."""
    for attribute in _STORAGE_ATTRIBUTES:
        storages = getattr(resource, attribute, None)
        if isinstance(storages, list) and storages:
            return [s for s in storages if isinstance(s, Storage)]
    return []


class ResourceLedger:
    """Occupancy and temporal unavailability of resources at the current tick."""

    __slots__ = ("_holder", "_unavailable_until", "_pool")

    def __init__(self, pool: Iterable[Resource] = ()) -> None:
        self._holder: dict[Resource, ProcessExecution] = {}
        self._unavailable_until: dict[Resource, int] = {}
        # moving resources the execution may assign (allocation mode dispatched)
        self._pool: list[Resource] = sorted(pool, key=_identification)

    def has_pool_resources(self, entity_type) -> bool:
        """True if the factory has moving resources of the type (or a sub type)."""
        return any(
            r.entity_type.check_entity_type_match(entity_type) for r in self._pool
        )

    def pick(self, entity_type, now: int) -> Optional[Resource]:
        """First free and available pool resource of the type, or None."""
        for resource in self._pool:
            if not resource.entity_type.check_entity_type_match(entity_type):
                continue
            until = self._unavailable_until.get(resource)
            if resource not in self._holder and (until is None or until <= now):
                return resource
        return None

    def holder(self, resource: Resource) -> Optional[ProcessExecution]:
        """Return the running process execution that holds the resource, if any."""
        return self._holder.get(resource)

    def is_free(self, resource: Resource) -> bool:
        """Return True if no running process execution holds the resource."""
        return resource not in self._holder

    def occupy(self, resource: Resource, process_execution: ProcessExecution) -> None:
        """Let a process execution hold the resource.

        Raises:
            ValueError: if another process execution holds it.
        """
        holder = self._holder.get(resource)
        if holder is not None and holder is not process_execution:
            raise ValueError(f"{resource.name} is held by another process execution")
        self._holder[resource] = process_execution

    def release(self, resource: Resource, process_execution: ProcessExecution) -> None:
        """Release the resource held by the process execution.

        Raises:
            ValueError: if the process execution does not hold the resource.
        """
        if self._holder.get(resource) is not process_execution:
            raise ValueError(f"{resource.name} is not held by this process execution")
        del self._holder[resource]

    def unavailable_until(self, resource: Resource) -> Optional[int]:
        """Return the tick until which the resource is unavailable, if any."""
        return self._unavailable_until.get(resource)

    def set_unavailable_until(self, resource: Resource, tick: Optional[int]) -> None:
        """Mark the resource unavailable until ``tick``; None makes it available."""
        if tick is None:
            self._unavailable_until.pop(resource, None)
        else:
            self._unavailable_until[resource] = tick


class MaterialLedger:
    """Location and taking of parts; free parts per (entity type, location)."""

    __slots__ = ("_location", "_taken", "_free")

    def __init__(self, parts: Iterable[Entity] = ()) -> None:
        self._location: dict[Entity, Resource] = {}
        self._taken: dict[Entity, ProcessExecution] = {}
        self._free: dict[tuple[EntityType, Resource], set[Entity]] = defaultdict(set)
        for part in parts:
            location = owner_of(part.situated_in)
            if location is not None:
                self._location[part] = location
                self._free[(part.entity_type, location)].add(part)

    def location(self, part: Entity) -> Optional[Resource]:
        """Return the resource the part is at."""
        return self._location.get(part)

    def taken_by(self, part: Entity) -> Optional[ProcessExecution]:
        """Return the process execution that took the part, if any."""
        return self._taken.get(part)

    def is_available_at(self, part: Entity, location: Resource) -> bool:
        """Return True if the part is at ``location`` and not taken."""
        return self._location.get(part) is location and part not in self._taken

    def take(self, part: Entity, process_execution: ProcessExecution) -> None:
        """Let a process execution take the part (it stays at its location).

        Raises:
            ValueError: if the part is taken by another process execution.
        """
        taker = self._taken.get(part)
        if taker is not None and taker is not process_execution:
            raise ValueError(f"{part.name} is taken by another process execution")
        self._taken[part] = process_execution
        location = self._location.get(part)
        if location is not None:
            self._free[(part.entity_type, location)].discard(part)

    def release(self, part: Entity, process_execution: ProcessExecution) -> None:
        """Give the part free again at its current location.

        Raises:
            ValueError: if the process execution did not take the part.
        """
        if self._taken.get(part) is not process_execution:
            raise ValueError(f"{part.name} is not taken by this process execution")
        del self._taken[part]
        location = self._location.get(part)
        if location is not None:
            self._free[(part.entity_type, location)].add(part)

    def move(self, part: Entity, location: Optional[Resource]) -> None:
        """Move the part to ``location`` (None: the part left the shop floor)."""
        old = self._location.get(part)
        if old is not None:
            self._free[(part.entity_type, old)].discard(part)
        if location is None:
            self._location.pop(part, None)
            return
        location = owner_of(location)
        self._location[part] = location
        if part not in self._taken:
            self._free[(part.entity_type, location)].add(part)

    def pick(self, entity_type: EntityType, location: Resource) -> Optional[Entity]:
        """Return a free part of ``entity_type`` at ``location``, lowest identification first."""
        free = self._free.get((entity_type, location))
        if not free:
            return None
        return min(free, key=_identification)

    def free_count(self, entity_type: EntityType, location: Resource) -> int:
        """Return the number of free parts of ``entity_type`` at ``location``."""
        return len(self._free.get((entity_type, location), ()))


class StorageLedger:
    """Occupied and reserved slots versus capacity per resource and entity type.

    Only resources with storages for an entity type are constrained; for others
    ``has_room`` is always True. A storage without capacity (None) leaves its
    resource unconstrained for the entity type.
    """

    __slots__ = ("_capacity", "_occupied", "_reserved", "_total_capacity", "_total")

    def __init__(self, storages: Iterable[Storage] = ()) -> None:
        self._capacity: dict[tuple[Resource, EntityType], int] = defaultdict(int)
        self._occupied: dict[tuple[Resource, EntityType], int] = defaultdict(int)
        self._reserved: dict[tuple[Resource, EntityType], int] = defaultdict(int)
        self._total_capacity: dict[Resource, int] = {}
        self._total: dict[Resource, int] = defaultdict(int)  # occupied + reserved
        storages = list(storages)
        unconstrained = {
            (owner_of(storage), storage.allowed_entity_type)
            for storage in storages
            if storage.capacity is None
        }
        for storage in storages:
            owner = owner_of(storage)
            key = (owner, storage.allowed_entity_type)
            if key in unconstrained:
                continue
            stored = storage.get_number_of_stored_entities()
            self._capacity[key] += storage.capacity
            self._occupied[key] += stored
            self._total[owner] += stored
        for owner in {key[0] for key in self._capacity}:
            total_capacity = getattr(owner, "capacity", None)
            if owner is not None and isinstance(total_capacity, int):
                self._total_capacity[owner] = total_capacity

    def is_constrained(self, resource: Resource, entity_type: EntityType) -> bool:
        """Return True if the resource has storage for the entity type."""
        return (resource, entity_type) in self._capacity

    def free_slots(self, resource: Resource, entity_type: EntityType) -> Optional[int]:
        """Return the free slots for the entity type, or None if unconstrained."""
        key = (resource, entity_type)
        if key not in self._capacity:
            return None
        free = self._capacity[key] - self._occupied[key] - self._reserved[key]
        total_capacity = self._total_capacity.get(resource)
        if total_capacity is not None:
            free = min(free, total_capacity - self._total[resource])
        return max(free, 0)

    def has_room(self, resource: Resource, entity_type: EntityType) -> bool:
        """Return True if one more entity of the type fits at the resource."""
        free = self.free_slots(resource, entity_type)
        return free is None or free > 0

    def reserve(self, resource: Resource, entity_type: EntityType) -> None:
        """Reserve one slot for an entity that is on its way.

        Raises:
            ValueError: if there is no room.
        """
        if not self.is_constrained(resource, entity_type):
            return
        if not self.has_room(resource, entity_type):
            raise ValueError(f"no room for {entity_type.name} at {resource.name}")
        self._reserved[(resource, entity_type)] += 1
        self._total[resource] += 1

    def cancel_reservation(self, resource: Resource, entity_type: EntityType) -> None:
        """Give one reserved slot free again (claim rolled back)."""
        key = (resource, entity_type)
        if key not in self._capacity:
            return
        if self._reserved[key] <= 0:
            raise ValueError(
                f"no reservation for {entity_type.name} at {resource.name}"
            )
        self._reserved[key] -= 1
        self._total[resource] -= 1

    def occupy_reserved(self, resource: Resource, entity_type: EntityType) -> None:
        """Turn one reservation into occupancy (the entity arrived)."""
        key = (resource, entity_type)
        if key not in self._capacity:
            return
        if self._reserved[key] <= 0:
            raise ValueError(
                f"no reservation for {entity_type.name} at {resource.name}"
            )
        self._reserved[key] -= 1
        self._occupied[key] += 1

    def vacate(self, resource: Resource, entity_type: EntityType) -> None:
        """Free one occupied slot (the entity left)."""
        key = (resource, entity_type)
        if key not in self._capacity:
            return
        if self._occupied[key] <= 0:
            raise ValueError(f"no {entity_type.name} stored at {resource.name}")
        self._occupied[key] -= 1
        self._total[resource] -= 1


@dataclass(slots=True)
class Ledgers:
    """The three ledgers of one simulation run."""

    resources: ResourceLedger
    material: MaterialLedger
    storage: StorageLedger

    @classmethod
    def from_state_model(cls, state_model: StateModel) -> "Ledgers":
        """Build the ledgers from the current StateModel."""
        resources = state_model.get_all_resources()
        storages = {id(s): s for s in state_model.get_storages()}
        for resource in resources:
            for storage in storages_of(resource):
                storages.setdefault(id(storage), storage)
        return cls(
            resources=ResourceLedger(
                r for r in resources if isinstance(r, NonStationaryResource)
            ),
            material=MaterialLedger(state_model.get_parts()),
            storage=StorageLedger(storages.values()),
        )


def _identification(entity: Entity) -> int:
    identification = entity.identification
    return identification if identification is not None else id(entity)
