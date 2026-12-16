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

A stationary resource takes at most ``station_capacity`` counted active moving
resources (ADR 0063): a counted resource ends its route on a free entry cell, holds
it and joins the station queue; ``enter`` lets it in when its Process there starts
and capacity is left, ``plan`` of its next route frees the capacity again.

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
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Hashable, Iterable, Mapping, Optional

from ofact.twin.path_planning.classes import (
    AGV,
    ShopFloorMap,
    State,
    TrajectoryPoint,
)
from ofact.twin.path_planning.planner import (
    SearchBudgetExceeded,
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
DEFAULT_STATION_CAPACITY = 1
# states one route search may examine; beyond it the search is aborted with a note
MAX_SEARCH_EXPANSIONS = 50_000
# waiting resources one route search may move aside, and how far (T-0352)
MAX_EVASIVE_MOVES = 2
EVASION_RADIUS = 6
OPEN_AREA = 64  # cells a local flood needs to count a goal as not enclosed
DEFAULT_QUEUE_DEPTH = 2  # rows of the waiting area in front of an entry (ADR 0063)
# parking (ADR 0063): ring search around the station, candidates per search
MAX_PARKING_DISTANCE = 40
PARKING_CANDIDATES = 8  # counted active moving resources inside at a time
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
        left: stationary resource whose capacity the route freed (ADR 0063).
        queued_at: stationary resource in front of which the resource holds the
            end cell of the route.
        left_hold: hold the route started from, as ``(site, cell, queue index)``.
        left_park: parking cell the route started from, as ``(site, cell)``.
    """

    resource: Hashable
    start_tick: int
    arrival_tick: int
    points: tuple[tuple[int, int, int], ...]
    previous_cell: Optional[Cell]
    left: Optional[Hashable] = None
    queued_at: Optional[Hashable] = None
    left_hold: Optional[tuple[Hashable, Cell, int]] = None
    left_park: Optional[tuple[Hashable, Cell]] = None

    @property
    def duration(self) -> int:
        """Return the ticks from the start to the arrival."""
        return self.arrival_tick - self.start_tick


@dataclass(frozen=True)
class Entering:
    """A held active moving resource enters its stationary resource (ADR 0063).

    Attributes:
        resource: the active moving resource.
        site: the stationary resource it enters; None if it held no cell there.
        cell: the cell it held.
        queue_index: its place in the station queue before entering.
        start_tick: tick of entering.
        ticks: duration of the move from the held cell into the resource.
        displaced: idle resource that made way and took the held cell.
        displaced_cell: cell of the displaced resource before.
        marked_busy: the resource stayed inside and its Process started there.
        hold_start: first tick of the hold it entered from.
    """

    resource: Hashable
    site: Optional[Hashable] = None
    cell: Optional[Cell] = None
    queue_index: int = 0
    start_tick: int = 0
    ticks: int = 0
    displaced: Optional[Hashable] = None
    displaced_cell: Optional[Cell] = None
    marked_busy: bool = False
    hold_start: int = 0


class _Hold:
    """A cell held without end by a waiting active moving resource."""

    __slots__ = ("site", "cell", "until", "start", "detour")

    def __init__(self, site: Hashable, cell: Cell, until: int) -> None:
        self.site = site  # a stationary resource, or a parking key
        self.cell = cell
        self.until = until  # last tick reserved so far
        self.start = until + 1  # first tick held
        self.detour = 0  # cells an evasive move took it away from its place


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
        counted: active moving resources counted for the capacity of a stationary
            resource (ADR 0063); a resource not listed is never counted.
        station_capacity: counted active moving resources inside a stationary
            resource at the same time.
        queue_depth: rows of the waiting area in front of the entry of a stationary
            resource (ADR 0063 rule 3); the row at the entry is the front.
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
        counted: Optional[Mapping[Hashable, Iterable[Hashable]]] = None,
        station_capacity: int = DEFAULT_STATION_CAPACITY,
        queue_depth: int = DEFAULT_QUEUE_DEPTH,
    ) -> None:
        if queue_depth < 1:
            raise ValueError(f"queue_depth must be at least 1, got {queue_depth}")
        if station_capacity < 1:
            raise ValueError(
                f"station_capacity must be at least 1, got {station_capacity}"
            )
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
        self._counted = {site: frozenset(r) for site, r in (counted or {}).items()}
        self._capacity = station_capacity
        # ordered (dict keys) for deterministic runs; busy: its Process runs there
        self._inside: dict[Hashable, dict] = defaultdict(dict)
        self._busy: set[Hashable] = set()
        self._queue: dict[Hashable, list] = defaultdict(list)
        self._holds: dict[Hashable, _Hold] = {}
        # parked active moving resources per stationary resource, in parking order
        self._parked: dict[Hashable, list] = defaultdict(list)
        # set by plan: the destination whose entry cells are all held, else None
        self.full_site: Optional[Hashable] = None
        self.warnings: list[str] = []
        self.aborted_searches = 0
        self._rows = self._waiting_areas(centers, queue_depth)

    @classmethod
    def from_state_model(
        cls,
        state_model: StateModel,
        horizon: int = DEFAULT_HORIZON,
        station_capacity: int = DEFAULT_STATION_CAPACITY,
        queue_depth: int = DEFAULT_QUEUE_DEPTH,
    ) -> RoutePlanner:
        """Build the planner from the layout of the StateModel at tick 0.

        Args:
            state_model: StateModel with plant corners and positioned resources.
            horizon: ticks a route may take at most, waiting included.
            station_capacity: counted active moving resources inside a stationary
                resource at the same time (ADR 0063).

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
            counted=counted_resources(state_model, list(vehicles)),
            station_capacity=station_capacity,
            queue_depth=queue_depth,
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
        self.full_site = None
        self._extend_holds(start_tick)
        site = outermost_site(destination)
        hold = self._holds.get(resource)
        left_hold = None
        left_park = None
        if hold is not None and not _is_park_key(hold.site):
            # leaves from its place in a station queue, also of a station whose
            # Process was cancelled or failed meanwhile (no orphaned hold, T-0353)
            left_hold = (hold.site, hold.cell, self._queue[hold.site].index(resource))
            left_detour = hold.detour
            self._end_hold(resource, start_tick)
            starts = [hold.cell]
        elif hold is not None and _is_park_key(hold.site):
            # leaves from its parking cell
            left_park = (hold.site[1], hold.cell)
            self._end_hold(resource, start_tick)
            starts = [hold.cell]
        else:
            starts = [
                cell
                for cell in self._start_cells(resource, origin)
                if not _slot_blocked(self._map, vehicle.id, *cell, start_tick, 0)
            ]
        # a counted resource waits in front until its Process there starts
        queues = resource in self._counted.get(site, ())
        if queues:
            rows_all = self._rows_of(destination)
        else:
            rows_all = [list(self._entries.get(destination, []))]
        goals_all = {cell for row in rows_all for cell in row}
        rows = self._open_rows(starts, rows_all)
        moves: list[tuple] = []
        route = None
        if rows:
            route = self._search_rows(vehicle, starts, rows, start_tick, queues)
        free_goals = goals_all - {hold.cell for hold in self._holds.values()}
        if route is None and free_goals:
            # the moving resource goes first: waiting resources on its path move aside
            targets = [[cell for cell in row if cell in free_goals] for row in rows_all]
            moves = self._make_way(resource, starts, targets, start_tick)
            if moves:
                rows = self._open_rows(starts, rows_all)
                if rows:
                    route = self._search_rows(vehicle, starts, rows, start_tick, queues)
        if route is None:
            self._undo_moves(moves, start_tick)
            self._restore_left(resource, left_hold, left_park, start_tick)
            if left_hold is not None:
                self._holds[resource].detour = left_detour
            if not free_goals:
                # waits until a cell in front of the destination is freed (event)
                self.full_site = site
            return None
        points = route
        left = None
        inside_at = next(
            (other for other, inside in self._inside.items() if resource in inside),
            None,
        )
        if left_hold is not None:
            self._queue[left_hold[0]].remove(resource)
            self._advance(left_hold[0], left_hold[1], start_tick)
        elif left_park is not None:
            self._parked[left_park[0]].remove(resource)
        elif inside_at is not None:
            # also leaves a station whose Process was cancelled (no orphaned capacity)
            del self._inside[inside_at][resource]
            self._busy.discard(resource)
            left = inside_at
        arrival = points[-1][2]
        if queues:
            self._queue[site].append(resource)
            self._start_hold(
                resource,
                site,
                points[-1][:2],
                len(self._queue[site]) - 1,
                arrival + 1,
                enqueue=False,
            )
        route = Route(
            resource=resource,
            start_tick=start_tick,
            arrival_tick=arrival,
            points=points,
            previous_cell=self._cells.get(resource),
            left=left,
            queued_at=site if queues else None,
            left_hold=left_hold,
            left_park=left_park,
        )
        self._cells[resource] = points[-1][:2]
        return route

    def _search(
        self, vehicle: AGV, starts: list[Cell], goals: list[Cell], start_tick: int
    ) -> Optional[tuple]:
        """Search and reserve a path; return its points or None (nothing reserved)."""
        if not starts or not goals:
            return None
        try:
            path = _time_astar_multi_goal(
                shop=self._map,
                agv=vehicle,
                starts=[TrajectoryPoint(i, j, start_tick) for i, j in starts],
                goal_cells=[TrajectoryPoint(i, j, start_tick + 1) for i, j in goals],
                headway_k=self._headway,
                max_time=start_tick + self._horizon,
                max_expansions=MAX_SEARCH_EXPANSIONS,
            )
        except SearchBudgetExceeded:
            # obviously no route now: treated like a blocked route, noted once
            self.aborted_searches += 1
            if self.aborted_searches == 1:
                message = (
                    f"route search of {vehicle.id} aborted at tick {start_tick}: "
                    f"more than {MAX_SEARCH_EXPANSIONS} states (counted in "
                    "aborted_searches)"
                )
                logger.warning(message)
                self.warnings.append(message)
            return None
        if not path:
            return None
        points = tuple((int(p.x), int(p.y), p.step_time) for p in path)
        if not self._reserve(points, vehicle.id):
            return None
        return points

    def release(self, route: Route) -> None:
        """Remove the reservations of the route and restore the previous cell.

        Args:
            route: a route returned by ``plan``.
        """
        self._unreserve(route.points, self._vehicles[route.resource].id)
        resource = route.resource
        if route.queued_at is not None:
            self._end_hold(resource, route.start_tick)
            self._queue[route.queued_at].remove(resource)
        if route.left is not None:
            self._inside[route.left][resource] = None
        if route.left_hold is not None:
            self._start_hold(resource, *route.left_hold, route.start_tick)
        if route.left_park is not None:
            site, cell = route.left_park
            self._parked[site].append(resource)
            self._start_hold(
                resource, _park_key(site), cell, 0, route.start_tick, False
            )
        if self._cells.get(resource) == route.points[-1][:2]:
            self._cells[resource] = route.previous_cell

    def counts(self, resource: Hashable, station: Hashable) -> bool:
        """Return True if the resource counts for the capacity of the station."""
        return resource in self._counted.get(outermost_site(station), ())

    def slots(self, station: Hashable) -> int:
        """Return the number of places to wait in front of the station."""
        return len(self._slot_cells(station))

    def waiting(self, site: Hashable) -> list[Hashable]:
        """Return the station queue of a stationary resource, in arrival order."""
        return list(self._queue.get(outermost_site(site), ()))

    def inside(self, site: Hashable) -> set[Hashable]:
        """Return the counted active moving resources inside a stationary resource."""
        return set(self._inside.get(outermost_site(site), ()))

    def enter(
        self, resource: Hashable, station: Hashable, now: int
    ) -> Optional[Entering]:
        """Let an active moving resource start its Process at a station (ADR 0063).

        A held resource enters if capacity is left or an idle resource inside makes
        way (it takes the held cell and queues at the back); a resource inside stays.

        Args:
            resource: the active moving resource.
            station: the stationary resource its Process runs at.
            now: tick of entering.

        Returns:
            An ``Entering`` (with ``site`` None if the resource holds no cell there),
            or None while the stationary resource is full of busy resources.
        """
        site = outermost_site(station)
        if resource in self._inside[site]:
            marked = resource not in self._busy
            self._busy.add(resource)
            return Entering(resource, marked_busy=marked)
        hold = self._holds.get(resource)
        if hold is not None and hold.site == _park_key(site):
            return None  # parked: it enters after it returned (``return_parked``)
        if hold is None or hold.site is not site:
            return Entering(resource)
        displaced = None
        if len(self._inside[site]) >= self._capacity:
            idle = [r for r in self._inside[site] if r not in self._busy]
            if not idle:
                return None
            displaced = idle[0]
        index = self._queue[site].index(resource)
        # the held cell is an entry cell: entering takes no extra tick (stage 1);
        # a returning resource enters on its arrival there
        ticks = (
            max(0, hold.start - 1 - now)
            + self._row_index(station, hold.cell)
            + hold.detour
        )
        hold_start = hold.start
        self._end_hold(resource, now)
        self._queue[site].remove(resource)
        if displaced is None:
            self._advance(site, hold.cell, now)
        displaced_cell = None
        if displaced is not None:
            del self._inside[site][displaced]
            displaced_cell = self._cells.get(displaced)
            self._start_hold(displaced, site, hold.cell, len(self._queue[site]), now)
            self._cells[displaced] = hold.cell
        self._inside[site][resource] = None
        self._busy.add(resource)
        return Entering(
            resource,
            site,
            hold.cell,
            index,
            now,
            ticks,
            displaced,
            displaced_cell,
            hold_start=hold_start,
        )

    def process_finished(self, resource: Hashable, station: Hashable, now: int) -> bool:
        """The Process of a resource inside ended: it is idle, makes way if others wait.

        It drives out to a free entry cell, holds it and queues at the back; without
        a free entry cell it stays inside, idle, until an entering resource
        displaces it.

        Args:
            resource: the active moving resource whose Process at the station ended.
            station: the stationary resource of the Process.
            now: tick of the end of the Process.

        Returns:
            True if others wait at the station (they may enter now).
        """
        site = outermost_site(station)
        if resource not in self._inside[site]:
            return False
        self._busy.discard(resource)
        if not self._queue[site]:
            return False
        free = [
            cell for cell in self._slot_cells(station) if self._free_from(cell, now)
        ]
        if free:
            del self._inside[site][resource]
            # the move from inside to the entry cell takes no extra tick (stage 1)
            self._start_hold(resource, site, free[0], len(self._queue[site]), now)
            self._cells[resource] = free[0]
        return True

    def is_parked(self, resource: Hashable) -> bool:
        """Return True if the active moving resource holds a parking cell."""
        hold = self._holds.get(resource)
        return hold is not None and _is_park_key(hold.site)

    def parked(self, site: Hashable) -> list[Hashable]:
        """Return the active moving resources parked for a station, in parking order."""
        return list(self._parked.get(outermost_site(site), ()))

    def park(self, resource: Hashable, station: Hashable, now: int) -> Optional[Route]:
        """Drive a resource that is not called yet to a parking cell (ADR 0063).

        It leaves the station (or its cell in front of it), drives to the nearest
        free parking cell and holds it until it is called back.

        Args:
            resource: the active moving resource whose Process at the station ended.
            station: the stationary resource its next Process runs at.
            now: tick of the end of the Process.

        Returns:
            The reserved route to the parking cell (``left`` or ``left_hold`` say
            what it freed), or None if no parking cell is reachable (nothing
            changes then).
        """
        site = outermost_site(station)
        hold = self._holds.get(resource)
        vehicle = self._vehicles[resource]
        self._extend_holds(now)
        left_hold = None
        if hold is not None and hold.site is site:
            left_hold = (site, hold.cell, self._queue[site].index(resource))
            self._end_hold(resource, now)
            starts = [hold.cell]
        elif resource in self._inside[site]:
            exits = self._exits.get(station) or self._exits.get(site) or []
            starts = [
                cell
                for cell in exits
                if not _slot_blocked(self._map, vehicle.id, *cell, now, 0)
            ]
        else:
            return None
        held = {h.cell for h in self._holds.values()}
        candidates = self._parking_cells(site, now)
        reachable = self._reachable(starts, held, set(candidates))
        goals = [cell for cell in candidates if cell in reachable]
        route = None
        while goals:
            route = self._search(vehicle, starts, goals, now)
            if route is None:
                break
            end = route[-1][:2]
            if self._free_from(end, route[-1][2] + 1):
                break
            self._unreserve(route, vehicle.id)
            goals.remove(end)
            route = None
        if route is None:
            self._restore_left(resource, left_hold, None, now)
            return None
        left = None
        if left_hold is not None:
            self._queue[site].remove(resource)
            self._advance(site, left_hold[1], now)
        else:
            del self._inside[site][resource]
            self._busy.discard(resource)
            left = site
        arrival = route[-1][2]
        self._parked[site].append(resource)
        self._start_hold(
            resource, _park_key(site), route[-1][:2], 0, arrival + 1, enqueue=False
        )
        previous = self._cells.get(resource)
        self._cells[resource] = route[-1][:2]
        return Route(
            resource=resource,
            start_tick=now,
            arrival_tick=arrival,
            points=route,
            previous_cell=previous,
            left=left,
            left_hold=left_hold,
        )

    def return_parked(
        self, resource: Hashable, station: Hashable, now: int
    ) -> Optional[Route]:
        """Drive a parked resource back to a free entry cell of its station.

        It holds the entry cell from its arrival on and queues at the back; its
        Process enters on the arrival at the earliest.

        Args:
            resource: a parked active moving resource that is called now.
            station: the stationary resource it is parked for.
            now: tick of the call.

        Returns:
            The reserved route, or None if no entry cell is free or reachable (it
            stays parked then).
        """
        site = outermost_site(station)
        hold = self._holds.get(resource)
        if hold is None or hold.site != _park_key(site):
            return None
        self._extend_holds(now)
        held = {h.cell for h in self._holds.values()}
        slots = set(self._slot_cells(station))
        reachable = self._reachable([hold.cell], held - {hold.cell}, slots)
        goals = [cell for cell in self._slot_cells(station) if cell in reachable]
        if not goals:
            return None
        vehicle = self._vehicles[resource]
        left_park = (site, hold.cell)
        self._end_hold(resource, now)
        route = None
        while goals:
            route = self._search(vehicle, [hold.cell], goals, now)
            if route is None:
                break
            end = route[-1][:2]
            if self._free_from(end, route[-1][2] + 1):
                break
            self._unreserve(route, vehicle.id)
            goals.remove(end)
            route = None
        if route is None:
            self._restore_left(resource, None, left_park, now)
            return None
        self._parked[site].remove(resource)
        arrival = route[-1][2]
        self._queue[site].append(resource)
        self._start_hold(
            resource,
            site,
            route[-1][:2],
            len(self._queue[site]) - 1,
            arrival + 1,
            enqueue=False,
        )
        previous = self._cells.get(resource)
        self._cells[resource] = route[-1][:2]
        return Route(
            resource=resource,
            start_tick=now,
            arrival_tick=arrival,
            points=route,
            previous_cell=previous,
            queued_at=site,
            left_park=left_park,
        )

    def _parking_cells(self, site: Hashable, now: int) -> list[Cell]:
        """Return the nearest free cells to park, by rings around the station.

        A parking cell is no obstacle, no cell in front of an entry or exit (nor
        next to one) and free from the tick on.
        """
        entries = list(self._entries.get(site, [])) + list(self._exits.get(site, []))
        if not entries:
            return []
        access = set()
        for cells in list(self._entries.values()) + list(self._exits.values()):
            for i, j in cells:
                access.add((i, j))
                access.update(_neighbors_4(self._map, i, j))
        for rows in self._rows.values():
            access.update(cell for row in rows for cell in row)
        seen = set(entries)
        frontier = list(entries)
        found: list[Cell] = []
        for _ in range(MAX_PARKING_DISTANCE):
            next_frontier = []
            for i, j in frontier:
                for neighbour in _neighbors_4(self._map, i, j):
                    if neighbour in seen:
                        continue
                    seen.add(neighbour)
                    next_frontier.append(neighbour)
                    if neighbour not in access and self._free_from(neighbour, now):
                        found.append(neighbour)
            if len(found) >= PARKING_CANDIDATES or not next_frontier:
                break
            frontier = next_frontier
        return found[:PARKING_CANDIDATES]

    def _restore_left(
        self,
        resource: Hashable,
        left_hold: Optional[tuple],
        left_park: Optional[tuple],
        tick: int,
    ) -> None:
        """Hold again the cell a failed search started from."""
        if left_hold is not None:
            self._start_hold(resource, *left_hold, tick, enqueue=False)
        if left_park is not None:
            site, cell = left_park
            self._start_hold(resource, _park_key(site), cell, 0, tick, enqueue=False)

    def undo_enter(self, entering: Entering) -> None:
        """Roll back ``enter``: the resource holds its cell again.

        Args:
            entering: the result of ``enter``.
        """
        resource = entering.resource
        if entering.site is None:
            if entering.marked_busy:
                self._busy.discard(resource)
            return
        site = entering.site
        self._busy.discard(resource)
        del self._inside[site][resource]
        if entering.displaced is not None:
            self._end_hold(entering.displaced, entering.start_tick)
            self._queue[site].remove(entering.displaced)
            self._inside[site][entering.displaced] = None
            self._cells[entering.displaced] = entering.displaced_cell
        self._start_hold(
            resource,
            site,
            entering.cell,
            entering.queue_index,
            max(entering.start_tick, entering.hold_start),
        )

    def _unreserve(self, points: Iterable, vehicle_id: Hashable) -> None:
        for i, j, tick in points:
            slot = TrajectoryPoint(i, j, tick)
            reservation = self._map.get_reservation(slot)
            if reservation is not None and reservation.agv_id == vehicle_id:
                self._map.unregister_reservation(slot)

    def _free_from(self, cell: Cell, tick: int) -> bool:
        """Return True if no reservation of the cell lies at or after the tick."""
        reservations = self._map.get_cell(*cell).reservation
        return all(t < tick for t in reservations)

    def _start_hold(
        self,
        resource: Hashable,
        site: Hashable,
        cell: Cell,
        queue_index: int,
        from_tick: int,
        enqueue: bool = True,
    ) -> None:
        """Hold the cell from the tick on and keep the place in the station queue."""
        if enqueue:
            self._queue[site].insert(queue_index, resource)
        self._holds[resource] = _Hold(site, cell, from_tick - 1)
        self._extend_hold(resource, self._hold_until(from_tick))

    def _open_rows(
        self, starts: list[Cell], rows: list[list[Cell]]
    ) -> list[list[Cell]]:
        """Return the rows reduced to goals neither held nor enclosed by held cells.

        A held cell stays reserved without end: no search can end there, and a goal
        enclosed by held cells would let the search exhaust.
        """
        held = {hold.cell for hold in self._holds.values()}
        goals = {cell for row in rows for cell in row}
        reachable = self._reachable(starts, held, goals)
        rows = [[cell for cell in row if cell in reachable] for row in rows]
        return [row for row in rows if row]

    def _search_rows(
        self,
        vehicle: AGV,
        starts: list[Cell],
        rows: list[list[Cell]],
        start_tick: int,
        queues: bool,
    ) -> Optional[tuple]:
        """Search a route to the first row with a reachable goal; None if none."""
        for row in rows:  # the front row first: back slots stay reachable
            goals = list(row)
            while goals:
                route = self._search(vehicle, starts, goals, start_tick)
                if route is None or not queues:
                    break
                # the end cell is held from the arrival on: nobody may pass it later
                end = route[-1][:2]
                if self._free_from(end, route[-1][2] + 1):
                    return route
                self._unreserve(route, vehicle.id)
                goals.remove(end)
                route = None
            if route is not None:
                return route
        return None

    def _make_way(
        self,
        resource: Hashable,
        starts: list[Cell],
        rows: list[list[Cell]],
        start_tick: int,
    ) -> list[tuple]:
        """Move waiting resources on the only path aside (T-0352, ADR 0063).

        The moving resource goes first: each waiting resource whose held cell lies on
        a shortest path around obstacles takes a free cell near it off that path, from
        the next tick on, and keeps its place in the station queue. Nothing is moved
        if more than ``MAX_EVASIVE_MOVES`` would be needed or one finds no cell.

        Returns:
            The moves done (for ``_undo_moves``), empty if none.
        """
        path = self._static_path(starts, {cell for row in rows for cell in row})
        if path is None:
            return []
        held_by = {
            hold.cell: other
            for other, hold in self._holds.items()
            if other is not resource
        }
        on_path = [cell for cell in path if cell in held_by]
        if not on_path or len(on_path) > MAX_EVASIVE_MOVES:
            return []
        avoid = set(path) | set(held_by) | self._access_cells()
        moves: list[tuple] = []
        for cell in on_path:
            mover = held_by[cell]
            found = self._evasion_cell(cell, avoid, set(held_by), start_tick + 1)
            if found is None:
                self._undo_moves(moves, start_tick)
                return []
            target, distance = found
            hold = self._holds[mover]
            moves.append((mover, hold.site, cell, hold.start, hold.detour, target))
            self._end_hold(mover, start_tick + 1)
            self._start_hold(mover, hold.site, target, 0, start_tick + 1, False)
            self._holds[mover].detour = hold.detour + distance
            self._cells[mover] = target
            avoid.add(target)
        return moves

    def _undo_moves(self, moves: list[tuple], start_tick: int) -> None:
        """Put moved resources back on their held cells."""
        for mover, site, cell, start, detour, _ in reversed(moves):
            self._end_hold(mover, start_tick + 1)
            self._start_hold(mover, site, cell, 0, start_tick + 1, False)
            self._holds[mover].start = start
            self._holds[mover].detour = detour
            self._cells[mover] = cell

    def _static_path(self, starts: list[Cell], goals: set[Cell]) -> Optional[list]:
        """Return a shortest path around obstacles only (breadth first), or None."""
        parent: dict[Cell, Optional[Cell]] = {cell: None for cell in starts}
        queue = deque(starts)
        while queue:
            cell = queue.popleft()
            if cell in goals:
                path = []
                while cell is not None:
                    path.append(cell)
                    cell = parent[cell]
                return path[::-1]
            for neighbour in _neighbors_4(self._map, *cell):
                if neighbour not in parent:
                    parent[neighbour] = cell
                    queue.append(neighbour)
        return None

    def _evasion_cell(
        self, cell: Cell, avoid: set[Cell], held: set[Cell], from_tick: int
    ) -> Optional[tuple[Cell, int]]:
        """Return the nearest free cell off ``avoid`` and its distance, or None."""
        seen = {cell}
        frontier = [cell]
        for distance in range(1, EVASION_RADIUS + 1):
            next_frontier = []
            for i, j in frontier:
                for neighbour in _neighbors_4(self._map, i, j):
                    if neighbour in seen or neighbour in held:
                        continue
                    seen.add(neighbour)
                    next_frontier.append(neighbour)
                    if neighbour not in avoid and self._free_from(neighbour, from_tick):
                        return neighbour, distance
            frontier = next_frontier
        return None

    def _access_cells(self) -> set[Cell]:
        """Return entry and exit cells and all waiting-area slots."""
        access = set()
        for cells in list(self._entries.values()) + list(self._exits.values()):
            access.update(cells)
        for rows in self._rows.values():
            access.update(cell for row in rows for cell in row)
        return access

    def _advance(self, site: Hashable, cell: Cell, now: int) -> None:
        """Move the waiting resources behind a freed slot one cell forward.

        The resource in the same lane one row further back moves up, then the one
        behind it: the back row stays reachable from outside (ADR 0063 rule 4).
        """
        step = self._steps.get(site)
        if step is None:
            return
        while True:
            behind = (cell[0] + step[0], cell[1] + step[1])
            mover = next(
                (
                    resource
                    for resource, hold in self._holds.items()
                    if hold.site is site and hold.cell == behind and hold.start <= now
                ),
                None,
            )
            if mover is None:
                return
            self._end_hold(mover, now + 1)
            self._start_hold(mover, site, cell, 0, now + 1, enqueue=False)
            self._cells[mover] = cell
            cell = behind

    def _end_hold(self, resource: Hashable, from_tick: int) -> None:
        """Remove the hold reservations at and after the tick."""
        hold = self._holds.pop(resource)
        vehicle_id = self._vehicles[resource].id
        cell = self._map.get_cell(*hold.cell)
        for tick in [t for t in cell.reservation if t >= from_tick]:
            if cell.reservation[tick].agv_id == vehicle_id:
                del cell.reservation[tick]

    def _hold_until(self, tick: int) -> int:
        return tick + self._horizon + 1

    def _extend_holds(self, tick: int) -> None:
        """Reserve every hold up to the end of a search that starts at the tick."""
        until = self._hold_until(tick)
        for resource in list(self._holds):
            self._extend_hold(resource, until)

    def _extend_hold(self, resource: Hashable, until: int) -> None:
        hold = self._holds[resource]
        vehicle_id = self._vehicles[resource].id
        i, j = hold.cell
        for tick in range(hold.until + 1, until + 1):
            self._map.register_reservation(
                TrajectoryPoint(i, j, tick), vehicle_id, State.TRANSPORT
            )
        hold.until = max(hold.until, until)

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

    def _rows_of(self, station: Hashable) -> list[list[Cell]]:
        """Return the slot rows of the waiting area of a station, front to back."""
        return self._rows.get(station) or self._rows.get(outermost_site(station), [])

    def _slot_cells(self, station: Hashable) -> list[Cell]:
        """Return the slots of the waiting area of a station, front to back."""
        return [cell for row in self._rows_of(station) for cell in row]

    def _row_index(self, station: Hashable, cell: Cell) -> int:
        """Return the row of a slot (0 = front); a cell off the area counts as front."""
        for index, row in enumerate(self._rows_of(station)):
            if cell in row:
                return index
        return 0

    def _waiting_areas(
        self, centers: dict[Hashable, Spot], depth: int
    ) -> dict[Hashable, list[list[Cell]]]:
        """Derive the waiting area in front of every entry (ADR 0063 rule 3).

        The front row are the entry cells; each further row lies one cell outward,
        away from the center of the stationary resource. Obstacles, cells outside
        the map, entry and exit cells of other resources and cells of a nearer
        waiting area are removed; within a row the cell nearer to the middle of the
        entry is further forward. A resource without a slot gets a warning.
        """
        access = {
            cell: resource
            for spots in (self._entries, self._exits)
            for resource, cells in spots.items()
            for cell in cells
        }
        candidates: dict[Hashable, list[list[Cell]]] = {}
        self._steps: dict[Hashable, tuple[int, int]] = {}
        for resource, entries in self._entries.items():
            if not entries or outermost_site(resource) is not resource:
                continue  # a contained resource uses the area of its site
            center = centers.get(resource)
            middle = (
                sum(i for i, _ in entries) / len(entries),
                sum(j for _, j in entries) / len(entries),
            )
            step = self._outward_step(middle, center)
            self._steps[resource] = step
            rows = []
            for row in range(depth):
                cells = []
                for i, j in entries:
                    cell = self._map.get_cell(i + step[0] * row, j + step[1] * row)
                    if cell is None or cell.is_obstacle:
                        continue
                    owner = access.get((cell.i, cell.j))
                    if owner is not None and owner is not resource and row > 0:
                        continue
                    cells.append((cell.i, cell.j))
                cells.sort(key=lambda c: abs(c[0] - middle[0]) + abs(c[1] - middle[1]))
                rows.append(cells)
            candidates[resource] = rows
        # a cell in two waiting areas goes to the nearer entry (lower row)
        best: dict[Cell, tuple[int, int]] = {}
        for order, rows in enumerate(candidates.values()):
            for index, row in enumerate(rows):
                for cell in row:
                    if cell not in best or index < best[cell][0]:
                        best[cell] = (index, order)
        areas: dict[Hashable, list[list[Cell]]] = {}
        for order, (resource, rows) in enumerate(candidates.items()):
            kept = [
                [cell for cell in row if best[cell] == (index, order)]
                for index, row in enumerate(rows)
            ]
            kept = [row for row in kept if row]
            if kept:
                areas[resource] = kept
            elif resource in self._counted:
                self.warnings.append(f"no waiting area in front of {resource}")
        return areas

    @staticmethod
    def _outward_step(cell: tuple, center: Optional[Spot]) -> tuple[int, int]:
        """Return the grid step away from the center (left without a center)."""
        if center is None:
            return (-1, 0)
        dx, dy = cell[0] + 0.5 - center[0], cell[1] + 0.5 - center[1]
        if abs(dx) >= abs(dy):
            return (1 if dx > 0 else -1, 0)
        return (0, 1 if dy > 0 else -1)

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

    def _reachable(
        self, starts: list[Cell], blocked: set[Cell], goals: set[Cell]
    ) -> set[Cell]:
        """Return the goals not enclosed by blocked cells.

        A local flood from each goal around the blocked cells: it is reachable if it
        meets a start or opens into more than ``OPEN_AREA`` cells (an enclosure by
        held cells is local, e.g. a slot behind a full row of a waiting area).
        """
        start_set = set(starts)
        found = set()
        for goal in goals:
            if goal in blocked:
                continue
            seen = {goal}
            queue = deque([goal])
            while queue and len(seen) <= OPEN_AREA:
                i, j = queue.popleft()
                if (i, j) in start_set:
                    break
                for neighbour in _neighbors_4(self._map, i, j):
                    if neighbour not in seen and neighbour not in blocked:
                        seen.add(neighbour)
                        queue.append(neighbour)
            if len(seen) > OPEN_AREA or seen & start_set:
                found.add(goal)
        return found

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


def counted_resources(
    state_model: StateModel, resources: Iterable[Hashable]
) -> dict[Hashable, frozenset]:
    """Return the active moving resources counted per stationary resource (ADR 0063).

    An active moving resource counts at stationary resource S if its entity type is
    in a resource group of a Process that is no transport and has S as possible
    origin and destination (it starts and ends there); loading, unloading and
    transports do not count, so suppliers are not counted.

    Args:
        state_model: StateModel with the Processes.
        resources: the active moving resources of the route planner.

    Returns:
        The counted active moving resources per outermost stationary resource.
    """
    from ofact.twin.state_model.processes import TransitionController

    transport = TransitionController.Types.TRANSPORT
    by_type: dict[Hashable, set] = defaultdict(set)
    for resource in resources:
        entity_type = resource.entity_type
        by_type[entity_type].add(resource)
        if entity_type.super_entity_type is not None:
            by_type[entity_type.super_entity_type].add(resource)
    counted: dict[Hashable, set] = defaultdict(set)
    for process in state_model.get_all_processes():
        origins = process.get_possible_origins()
        destinations = process.get_possible_destinations()
        stations = [
            r
            for r in origins
            if isinstance(r, StationaryResource) and r in destinations
        ]
        if not stations:
            continue
        controller = process.transition_controller
        # the possible origins and destinations of a transport overlap as lists
        if any(
            controller.get_transition_type(o, d) == transport
            for o in origins
            for d in destinations
            if isinstance(o, StationaryResource) and isinstance(d, StationaryResource)
        ):
            continue
        members = set()
        for group in process.get_resource_groups():
            for entity_type in group.resources:
                members |= by_type.get(entity_type, set())
        for station in stations:
            counted[outermost_site(station)] |= members
    return {site: frozenset(r) for site, r in counted.items() if r}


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


def _park_key(site: Hashable) -> tuple:
    """Return the hold site of a resource parked for the stationary resource."""
    return ("parked", site)


def _is_park_key(site: Hashable) -> bool:
    return isinstance(site, tuple) and len(site) == 2 and site[0] == "parked"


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
