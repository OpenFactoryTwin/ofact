# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the Stock Provider service: where are parts, and how do they get elsewhere?

Used by the OrderAgent's Block 4 (Entity Supply Fulfillment Evaluation): find the
requested part, tell where it currently is (in stock) and which transport
process can move it from its location to the requested one. Lookups are indexed
once per simulation run.

Example:
    stock = StockProvider(state_model)
    stock.activate()  # used by OrderAgents of this simulation run
    part = stock.find_part(part_id)
    process = stock.transport_process(stock.location_of(part), printer)
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Optional

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.services.process_organisation import location_of
from ofact.twin.state_model.entities import StationaryResource
from ofact.twin.state_model.processes import ProcessExecution, ValueAddedProcess

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel


class SupplyRefuseReason(str, Enum):
    """Why an OrderAgent refuses a PartRequest (Block 4)."""

    NOT_IN_STOCK = "not_in_stock"  # part unknown, consumed or target unknown
    NO_TRANSPORT = "no_transport"  # no transport process, or no RA accepted it


def _moves_entity_type(process: Any, entity_type: Optional[Any]) -> bool:
    """True if no type is given or the process's main entity matches it."""
    if entity_type is None:
        return True
    main = StockProvider.main_entity_type(process)
    return main is not None and entity_type.check_entity_type_match(main)


def _in_stock(part: Any) -> bool:
    """True if the part lies at a stationary resource (warehouse, station storage)."""
    location = location_of(part)
    return location is not None and isinstance(location, StationaryResource)


class StockProvider:
    """Read access to parts, resources and transport processes of the StateModel.

    Args:
        state_model: the StateModel of the simulation run.
    """

    _active: ClassVar[Optional["StockProvider"]] = None

    def __init__(self, state_model: StateModel) -> None:
        self._state_model = state_model
        self._parts: Optional[dict[int, Any]] = None
        self._resources: Optional[dict[int, Any]] = None
        self._transports: dict[tuple[int, int], Optional[Any]] = {}
        self._processes: Optional[dict[str, Any]] = None
        self._reserved: dict[int, Any] = {}  # part identification -> owner (order id)

    def activate(self) -> None:
        """Make this provider the one OrderAgents of this simulation run use."""
        StockProvider._active = self

    @classmethod
    def active(cls) -> "StockProvider":
        """Return the active provider.

        Raises:
            RuntimeError: if no provider was activated.
        """
        if cls._active is None:
            raise RuntimeError("No StockProvider activated (call provider.activate())")
        return cls._active

    @classmethod
    def deactivate(cls) -> None:
        """Forget the active provider (end of a simulation run or a test)."""
        cls._active = None

    def find_part(self, identification: Optional[int]) -> Optional[Any]:
        """Return the part with this identification, or None."""
        if identification is None:
            return None
        if self._parts is None:
            self._parts = {p.identification: p for p in self._state_model.get_parts()}
        return self._parts.get(identification)

    def find_resource(self, identification: Optional[int]) -> Optional[Any]:
        """Return the resource with this identification, or None."""
        if identification is None:
            return None
        if self._resources is None:
            self._resources = {
                r.identification: r for r in self._state_model.get_all_resources()
            }
        return self._resources.get(identification)

    def find_process_execution(self, identification: int) -> Optional[Any]:
        """Return the actual ProcessExecution with this identification, or None.

        Recent executions are searched first (they are appended at the end).
        """
        executions = self._state_model.get_process_executions_list(
            event_type=ProcessExecution.EventTypes.ACTUAL
        )
        return next(
            (pe for pe in reversed(executions) if pe.identification == identification),
            None,
        )

    def find_process(self, name: str) -> Optional[Any]:
        """Return the process with this name, or None."""
        if self._processes is None:
            self._processes = {p.name: p for p in self._state_model.get_all_processes()}
        return self._processes.get(name)

    @staticmethod
    def main_entity_type(process: Any) -> Optional[Any]:
        """Entity type of the main entity node of a process, or None."""
        for node in process.transformation_controller.get_root_nodes():
            if node.transformation_type_main_entity():
                return node.entity_type
        return None

    def reserve_part(self, entity_type: Any, owner: Any) -> Optional[Any]:
        """Reserve a free part in stock of ``entity_type`` (or a sub type) for ``owner``.

        Main part selection (ADR 0022): the part with the lowest identification
        that is in stock and not reserved; parts on a moving resource do not count.

        Returns:
            The reserved part, or None if no part is free.
        """
        candidates = sorted(
            (
                part
                for part in self._state_model.get_parts()
                if part.identification not in self._reserved
                and part.entity_type.check_entity_type_match(entity_type)
                and _in_stock(part)
            ),
            key=lambda part: part.identification,
        )
        if not candidates:
            return None
        part = candidates[0]
        self._reserved[part.identification] = owner
        return part

    def release_parts(self, owner: Any) -> int:
        """Release every part reserved for ``owner``; returns how many."""
        released = [pid for pid, o in self._reserved.items() if o == owner]
        for pid in released:
            del self._reserved[pid]
        return len(released)

    def reserved_by(self, part: Any) -> Optional[Any]:
        """Owner of the reservation of ``part``, or None."""
        return self._reserved.get(part.identification)

    @staticmethod
    def location_of(part: Any) -> Optional[Any]:
        """The resource the part is at (owner of its storage); None if not in stock."""
        return location_of(part)

    def transport_process(
        self, origin: Any, destination: Any, part: Optional[Any] = None
    ) -> Optional[Any]:
        """The first process that can move an entity from ``origin`` to ``destination``.

        With ``part``: only processes whose main entity matches the part (not
        e.g. the empty move of a carrier). A ValueAddedProcess is never a
        transport: with two stations in its Transition Model (pool, duplicated
        station) origin and destination combine to an apparent move (T-0144).
        """
        entity_type = getattr(part, "entity_type", None)
        key = (id(origin), id(destination), id(entity_type))
        if key not in self._transports:
            self._transports[key] = next(
                (
                    process
                    for process in self._state_model.get_all_processes()
                    if not isinstance(process, ValueAddedProcess)
                    and origin in process.get_possible_origins()
                    and destination in process.get_possible_destinations()
                    and origin is not destination
                    and _moves_entity_type(process, entity_type)
                ),
                None,
            )
        return self._transports[key]
