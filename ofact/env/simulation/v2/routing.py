# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the route planner of the v2 simulation execution (ADR 0062).

It wraps the space-time core of ``ofact/twin/path_planning``: a route of an
active moving resource leads from the exit cells of the origin to the entry cells
of the destination, is reserved on the shop floor map and can be released again
(rollback of a claim, cancel). One planner time step is one engine tick. Between
two routes the resource is inside the station it drove to (an obstacle, off the
grid); its next route starts at an exit of that station (T-0340). A transport that
cannot have a route at all (no exit, no entry or no connection on the empty shop
floor) is not routed; ``routable`` warns once per origin and destination (T-0344).

Example:
    planner = RoutePlanner.from_state_model(state_model)
    route = planner.plan(agv, warehouse, printer, start_tick=120)
    if not planner.routable(agv, warehouse, printer):
        ...  # drive without route, see planner.warnings
    elif route is None:
        ...  # no route in the horizon: ROUTE_BLOCKED
    planner.release(route)  # e.g. the claim is rolled back
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Hashable, Iterable, Optional

from ofact.twin.path_planning.classes import (
    AGV,
    ShopFloorMap,
    State,
    TrajectoryPoint,
)
from ofact.twin.path_planning.planner import (
    _neighbors_4,
    _slot_blocked,
    _time_astar_multi_goal,
)

from ofact.twin.state_model.entities import StationaryResource

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel

Cell = tuple[int, int]
Spot = tuple[float, float]

DEFAULT_HORIZON = 600  # ticks a route may take at most, waiting included
MAX_OUTWARD_CELLS = 3  # an exit / entry spot inside its station moves out this far

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Route:
    """A reserved route of one active moving resource.

    Attributes:
        resource: the active moving resource that drives.
        start_tick: tick at which the route starts (first point).
        arrival_tick: tick at which the destination cell is reached.
        points: reserved space-time slots ``(i, j, tick)`` in driving order.
        previous_cell: cell of the resource before the route (restored on release).
    """

    resource: Hashable
    start_tick: int
    arrival_tick: int
    points: tuple[tuple[int, int, int], ...]
    previous_cell: Optional[Cell]

    @property
    def duration(self) -> int:
        """Return the ticks from the start to the arrival."""
        return self.arrival_tick - self.start_tick


class RoutePlanner:
    """Plans, reserves and releases routes of active moving resources.

    Args:
        shop_floor_map: cell grid with the reservation table.
        vehicles: planner vehicle per active moving resource.
        exit_spots: world positions in front of the exit of a stationary resource.
        entry_spots: world positions in front of the entry of a stationary resource.
        horizon: ticks a route may take at most, waiting included.
        headway: time distance in ticks to other occupations (0: none).
        centers: position of a stationary resource; a spot whose cell lies in an
            obstacle moves one cell outward, away from this center.
    """

    def __init__(
        self,
        shop_floor_map: ShopFloorMap,
        vehicles: dict[Hashable, AGV],
        exit_spots: dict[Hashable, Iterable[Spot]],
        entry_spots: dict[Hashable, Iterable[Spot]],
        horizon: int = DEFAULT_HORIZON,
        headway: int = 0,
        centers: Optional[dict[Hashable, Spot]] = None,
    ) -> None:
        self._map = shop_floor_map
        self._vehicles = vehicles
        centers = centers or {}
        self._exits = {
            r: self._free_cells(s, centers.get(r)) for r, s in exit_spots.items()
        }
        self._entries = {
            r: self._free_cells(s, centers.get(r)) for r, s in entry_spots.items()
        }
        self._cells: dict[Hashable, Optional[Cell]] = {
            resource: self._cell_of(vehicle.position)
            for resource, vehicle in vehicles.items()
        }
        self._horizon = horizon
        self._headway = headway
        self._components: Optional[dict[Cell, int]] = None
        self._in_horizon: dict[tuple, bool] = {}
        self._unroutable: set[tuple[Hashable, Hashable, str]] = set()
        self.warnings: list[str] = []

    @classmethod
    def from_state_model(
        cls, state_model: StateModel, horizon: int = DEFAULT_HORIZON
    ) -> RoutePlanner:
        """Build the planner from the layout of the StateModel at tick 0.

        Args:
            state_model: StateModel with plant corners and positioned resources.
            horizon: ticks a route may take at most, waiting included.

        Returns:
            The route planner of all active moving resources of the StateModel.
        """
        from ofact.twin.path_planning.rt_interface import DigitalTwinAdapter

        vehicles = {
            resource: AGV(
                id=f"{resource.identification}_{resource.name}",
                agv_speed=float(resource.get_expected_performance() or 1.0),
                available_at=0,
                position=TrajectoryPoint(*map(float, resource.get_position()), 0),
            )
            for resource in state_model.get_active_moving_resources()
        }
        adapter = DigitalTwinAdapter(state_model)
        shop_floor_map = adapter.get_layout(0, horizon, list(vehicles.values()))
        centers = {
            resource: tuple(map(float, resource.get_position()))
            for resource in state_model.get_stationary_resources()
        }
        exit_spots = _as_spot_lists(shop_floor_map.resource_exits_cache)
        entry_spots = _as_spot_lists(shop_floor_map.resource_entries_cache)
        for resource, center in centers.items():
            # the adapter turns an edge of length 0 into no cell (T-0345)
            for edge, spots in (
                (resource.exit_edge, exit_spots),
                (resource.entry_edge, entry_spots),
            ):
                if not spots.get(resource) and _is_point(edge):
                    spots[resource] = [point_edge_spot(edge[0], center)]
        for resource in centers:
            # a resource situated in a stationary resource is reached through it
            site = outermost_site(resource)
            if site is not resource and site in centers:
                exit_spots[resource] = exit_spots.get(site, [])
                entry_spots[resource] = entry_spots.get(site, [])
                centers[resource] = centers[site]
        return cls(
            shop_floor_map,
            vehicles,
            exit_spots=exit_spots,
            entry_spots=entry_spots,
            horizon=horizon,
            centers=centers,
        )

    def knows(self, resource: Hashable) -> bool:
        """Return True if the resource drives on the shop floor map."""
        return resource in self._vehicles

    def cell_of(self, resource: Hashable) -> Optional[Cell]:
        """Return the cell the resource stands on, or None if unknown."""
        return self._cells.get(resource)

    def routable(
        self, resource: Hashable, origin: Hashable, destination: Hashable
    ) -> bool:
        """Return whether a route can exist on the empty shop floor (T-0344).

        False if the transport has no start cell, the destination no entry cell, no
        start cell is connected with an entry cell, or the shortest route is longer
        than the horizon even without other routes; the first time for an origin,
        destination and reason a warning is logged and kept in ``warnings``.

        Args:
            resource: the active moving resource that drives.
            origin: stationary resource the transport starts at.
            destination: stationary resource the transport ends at.

        Returns:
            True if the transport is routed, False if it runs without route.
        """
        starts = self._start_cells(resource, origin)
        goals = self._entries.get(destination, [])
        if not starts:
            reason = "no exit of the origin"
        elif not goals:
            reason = "no entry of the destination"
        else:
            components = self._connected_components()
            start_components = {components[c] for c in starts if c in components}
            if not start_components & {components[c] for c in goals if c in components}:
                reason = "no connection on the shop floor"
            elif self._reaches_in_horizon(resource, starts, goals):
                return True
            else:
                reason = (
                    f"shortest route longer than the horizon ({self._horizon} ticks); "
                    "raise engine.route_planning.horizon"
                )
        if (origin, destination, reason) not in self._unroutable:
            self._unroutable.add((origin, destination, reason))
            message = (
                f"Transport from {_name(origin)} to {_name(destination)} runs "
                f"without route: {reason}"
            )
            self.warnings.append(message)
            logger.warning(message)
        return False

    def plan(
        self,
        resource: Hashable,
        origin: Hashable,
        destination: Hashable,
        start_tick: int,
    ) -> Optional[Route]:
        """Search and reserve a route from the origin to the destination.

        The route starts at a free exit cell of the origin (or at the cell of the
        resource if the origin has none) and ends at an entry cell of the
        destination; routes reserved earlier are respected.

        Args:
            resource: the active moving resource that drives.
            origin: stationary resource the transport starts at.
            destination: stationary resource the transport ends at.
            start_tick: tick of the start.

        Returns:
            The reserved route, or None if no route exists in the horizon (nothing
            is reserved then).
        """
        vehicle = self._vehicles[resource]
        goals = self._entries.get(destination, [])
        starts = [
            cell
            for cell in self._start_cells(resource, origin)
            if not _slot_blocked(self._map, vehicle.id, *cell, start_tick, 0)
        ]
        if not starts or not goals:
            return None
        path = _time_astar_multi_goal(
            shop=self._map,
            agv=vehicle,
            starts=[TrajectoryPoint(i, j, start_tick) for i, j in starts],
            goal_cells=[TrajectoryPoint(i, j, start_tick + 1) for i, j in goals],
            headway_k=self._headway,
            max_time=start_tick + self._horizon,
        )
        if not path:
            return None
        points = tuple((int(p.x), int(p.y), p.step_time) for p in path)
        if not self._reserve(points, vehicle.id):
            return None
        route = Route(
            resource=resource,
            start_tick=start_tick,
            arrival_tick=points[-1][2],
            points=points,
            previous_cell=self._cells.get(resource),
        )
        self._cells[resource] = points[-1][:2]
        return route

    def release(self, route: Route) -> None:
        """Remove the reservations of the route and restore the previous cell.

        Args:
            route: a route returned by ``plan``.
        """
        vehicle_id = self._vehicles[route.resource].id
        for i, j, tick in route.points:
            slot = TrajectoryPoint(i, j, tick)
            reservation = self._map.get_reservation(slot)
            if reservation is not None and reservation.agv_id == vehicle_id:
                self._map.unregister_reservation(slot)
        if self._cells.get(route.resource) == route.points[-1][:2]:
            self._cells[route.resource] = route.previous_cell

    def _start_cells(self, resource: Hashable, origin: Hashable) -> list[Cell]:
        exits = self._exits.get(origin)
        if exits:
            return exits
        cell = self._cells.get(resource)
        return [cell] if cell is not None else []

    def _reserve(self, points: tuple, vehicle_id: Hashable) -> bool:
        reserved = []
        for i, j, tick in points:
            slot = TrajectoryPoint(i, j, tick)
            if self._map.get_occupation(slot) == vehicle_id:
                continue
            if not self._map.register_reservation(slot, vehicle_id, State.TRANSPORT):
                for done in reversed(reserved):
                    self._map.unregister_reservation(done)
                return False
            reserved.append(slot)
        return True

    def _cell_of(self, position: TrajectoryPoint) -> Optional[Cell]:
        cell = self._map.get_cell(float(position.x), float(position.y))
        return (cell.i, cell.j) if cell is not None else None

    def _free_cells(
        self, spots: Iterable[Spot], center: Optional[Spot] = None
    ) -> list[Cell]:
        cells: list[Cell] = []
        for x, y in spots:
            cell = self._map.get_cell(float(x), float(y))
            if cell is not None and cell.is_obstacle and center is not None:
                cell = self._outward(cell, (float(x), float(y)), center)
            if cell is None or cell.is_obstacle:
                continue
            if (cell.i, cell.j) not in cells:
                cells.append((cell.i, cell.j))
        return cells

    def _outward(self, cell, spot: Spot, center: Spot):
        # the grid counts the upper station bound as obstacle (T-0336)
        dx, dy = spot[0] - center[0], spot[1] - center[1]
        if abs(dx) >= abs(dy):
            step = (1 if dx > 0 else -1, 0)
        else:
            step = (0, 1 if dy > 0 else -1)
        for _ in range(MAX_OUTWARD_CELLS):
            cell = self._map.get_cell(cell.i + step[0], cell.j + step[1])
            if cell is None or not cell.is_obstacle:
                return cell
        return cell

    def _reaches_in_horizon(
        self, resource: Hashable, starts: list[Cell], goals: list[Cell]
    ) -> bool:
        """Return whether the empty shop floor has a route within the horizon."""
        move_cost = max(1, round(1.0 / self._vehicles[resource].agv_speed))
        key = (tuple(starts), tuple(goals), move_cost)
        if key not in self._in_horizon:
            goal_cells = set(goals)
            seen = set(starts)
            frontier = list(starts)
            found = bool(goal_cells & seen)
            # breadth-first search, stopped at the horizon
            for _ in range(self._horizon // move_cost):
                if found or not frontier:
                    break
                next_frontier = []
                for i, j in frontier:
                    for neighbour in _neighbors_4(self._map, i, j):
                        if neighbour not in seen:
                            seen.add(neighbour)
                            next_frontier.append(neighbour)
                found = not goal_cells.isdisjoint(next_frontier)
                frontier = next_frontier
            self._in_horizon[key] = found
        return self._in_horizon[key]

    def _connected_components(self) -> dict[Cell, int]:
        """Label the free cells by connected area (4-neighbourhood), built once."""
        if self._components is not None:
            return self._components
        components: dict[Cell, int] = {}
        for index, cell in self._map.cell_lookup.items():
            if cell.is_obstacle or index in components:
                continue
            label = len(components)
            components[index] = label
            queue = deque([index])
            while queue:
                i, j = queue.popleft()
                for neighbour in _neighbors_4(self._map, i, j):
                    if neighbour not in components:
                        components[neighbour] = label
                        queue.append(neighbour)
        self._components = components
        return components


def outermost_site(resource: Hashable) -> Hashable:
    """Return the outermost stationary resource the resource is situated in (T-0346).

    Args:
        resource: a stationary resource, e.g. a Storage in a Warehouse.

    Returns:
        The resource itself if it is not situated in a stationary resource.
    """
    site, seen = resource, set()
    while id(site) not in seen:
        seen.add(id(site))
        parent = getattr(site, "situated_in", None)
        if not isinstance(parent, StationaryResource):
            break
        site = parent
    return site


def point_edge_spot(point: Spot, center: Spot) -> Spot:
    """Return the spot half a cell outward of a point edge on the rim (T-0345).

    Args:
        point: the point of the edge.
        center: center of the stationary resource.

    Returns:
        The spot in front of the point, away from the center along the longer axis.
    """
    dx, dy = point[0] - center[0], point[1] - center[1]
    if abs(dx) >= abs(dy):
        return (point[0] + (0.5 if dx > 0 else -0.5), float(point[1]))
    return (float(point[0]), point[1] + (0.5 if dy > 0 else -0.5))


def _is_point(edge) -> bool:
    return bool(edge) and tuple(edge[0]) == tuple(edge[-1])


def _name(resource: Hashable) -> str:
    return str(getattr(resource, "name", resource))


def _as_spot_lists(spots_by_resource: dict) -> dict[Hashable, list[Spot]]:
    """Normalize the adapter caches: one position or a list of positions."""
    normalized = {}
    for resource, spots in spots_by_resource.items():
        if isinstance(spots, tuple) and spots and not isinstance(spots[0], tuple):
            spots = [spots]
        normalized[resource] = [tuple(spot) for spot in spots]
    return normalized
