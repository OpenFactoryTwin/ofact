# This file was developed with AI assistance.
"""
Classes for the path_planning.

classes:
    ShopFloorMap: digital representation of the shop floor
    Zone: special areas on the shop floor map
    Cell: single cell in the cell grid

    AGV: represents an active moving resource
    State: state of vehicle on the shop floor
    TrajectoryPoint: used to describe a position at a specific timestamp
    Reservation: temporarily block certain trajectories on the shop floor

    TransportOrder: routing-specific transport order (good transport or simply vehicle repositioning)

    SimulationParameters: static parameter set of the simulation
"""

import math
import logging
import random
from datetime import datetime, timedelta

from enum import Enum
from itertools import product
from dataclasses import dataclass, field

import numpy as np


class State(Enum):
    """
    Represents the state of vehicle on the shop floor.
    The TRANSPORT mode means the vehicle is carrying an order to its goal destination.
    """

    TRANSPORT = "transporting"
    REPOSITION = "repositioning"
    DEBOUNCE = "debouncing"
    IDLE = "idling"
    BOUND = "bound"  # can be in an obstacle (workstation), where the AGV is posited during processing


@dataclass
class TrajectoryPoint:
    """
    Represents a trajectory point consisting of (x, y) coordinates and a time step variable t.
    The coordinates can be floats (representing x and y, so real coordinates) or
    integers (representing i and j, the indices of a cell). The timestamp is
    an optional parameter and is always an integer.
    """

    x: float | int
    y: float | int
    step_time: int | datetime | None

    def __eq__(self, other):
        if self.step_time is None or other.step_time is None:
            raise KeyError(
                f"Both trajectory points need to have timestamps to compare them. "
                f"Got {type(self.step_time)} and {type(other.step_time)}"
            )
        elif (self.x, self.y, self.step_time) == (other.x, other.y, other.step_time):
            return True
        else:
            return False

    def __str__(self):
        return f"({self.x}, {self.y}, {self.step_time})"

    def __iter__(self):
        return iter([self.x, self.y, self.step_time])

    def tuple(self):
        return self.x, self.y, self.step_time

    def copy(self):
        return TrajectoryPoint(self.x, self.y, self.step_time)


@dataclass
class SimulationParameters:
    """
    Contains the static parameter of the simulation, that are relevant for the routing.
    Process times (loading and unloading), map characteristics, max. simulation time period
    and headway_k (ToDo: time safety distance between AGVs???)
    """

    load_time: int | timedelta  # in s
    unload_time: int | timedelta  # in s
    max_time: int | timedelta = 100  # in s
    cell_size: float = 1.0  # in m
    max_waiting_time: int = 3
    headway_k: int = 0


@dataclass
class AGV:  # ToDo: rename to Active Moving Resource or Autonomous Mobile Robot
    """
    Represents a single autonomous guided vehicle.
    """

    id: int | str  # ToDo: robot size would be also relevant
    agv_speed: float  # in m/s
    available_at: int  # timestep
    current_order: str | None = None
    position: TrajectoryPoint = field(default_factory=TrajectoryPoint)
    trajectory: list[TrajectoryPoint] = field(default_factory=list)

    def __str__(self):
        trajectory_string = (
            ", ".join(str(p) for p in self.trajectory) if self.trajectory else "[]"
        )
        return (
            f"ID: {self.id}\n"
            f"  Speed: {self.agv_speed}\n"
            f"  Available at: {self.available_at}\n"
            f"  Current/Last Order: {self.current_order}\n"
            f"  Last Position: {self.position}\n"
            f"  Trajectory: {trajectory_string}"
        )


@dataclass
class Reservation:
    """
    Represents a reservation, that is mainly defined by the applicant (agv_id).
    Reservations are used to temporarily block certain trajectories on the shop floor.
    """

    kind: State  # TRANSPORT | DEBOUNCE | IDLE
    agv_id: int  # ID of the reserving AGV


@dataclass
class Zone:
    """
    Represents a zone, defined by the DT Model. Zones are special areas on the shop floor map.
    """

    id: str
    bounds: tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max)
    capacity: int = 1


@dataclass
class Cell:
    """
    Represents a single cell in the cell grid. The Cell grid can vary from the zone grid,
    e.g., to use dynamic cell decomposition methods.
    """

    i: int
    j: int
    is_obstacle: bool = False
    idle_from: None | tuple[int, int] = None  # tuple[timestamp, agv_id]
    occupation: dict[int, int] = field(default_factory=dict)
    reservation: dict[int, Reservation] = field(default_factory=dict)

    def __str__(self):
        times = sorted(self.reservation.keys())
        return (
            f"Cell ({self.i}, {self.j})\n"
            f"  Obstacle: {'Yes' if self.is_obstacle else 'No'}\n"
            f"  Occupied at: {times if times else 'None'}"
        )

    def set_idle(self, timestamp: int, agv_id: int) -> bool:
        """
        Set a new idle time value, with timestamp and agv_id.
        """
        try:
            self.idle_from = (timestamp, agv_id)
            return True
        except ValueError:
            return False


@dataclass
class TransportOrder:
    """
    A routing-specific transport order object, that can either represent the transportation
    of goods from one station to another, or the repositioning of a vehicle.
    A transport order has to be scheduled and planned to be executed.
    """

    id: str
    start_time: int | datetime
    available_from: int | datetime
    source_trajectories: list[TrajectoryPoint]
    target_trajectories: list[TrajectoryPoint]
    agv: AGV | None
    skips: int = 0
    delay: int = 0
    priority: int = 0
    planned_duration: int = 0
    order_type: State = State.TRANSPORT
    trajectory: list[TrajectoryPoint] = field(default_factory=list)

    def __str__(self):
        typ = self.order_type.value.capitalize()
        trajectory_string = (
            ", ".join(str(p) for p in self.trajectory) if self.trajectory else "[]"
        )
        return (
            f"{typ} Order '{self.id}'\n"
            f"  AGV: {self.agv}\n"
            f"  Delay: {self.delay}\n"
            f"  Route: {self.source_trajectories} → {self.target_trajectories}\n"
            f"  Available from: {self.available_from}\n"
            f"  Planned duration: {self.planned_duration}\n"
            f"  Trajectory: {trajectory_string}"
        )


class ShopFloorMap:
    def __init__(
        self,
        zones: list[Zone],
        vehicles: list[AGV],
        obstacles: list[Zone],
        map_size: tuple[int, int],
        sim_parameter: SimulationParameters,
        resource_entries_cache: dict = None,
        resource_exits_cache: dict = None,
        material_supply_spots: dict = None,
    ):
        """
        The digital representation of the shop floor.
        It contains all relevant information for a successful AGV routing.
        :param zones: List of zones that exist on the shop floor.
        :param vehicles: List of agv and other vehicles that exist on the shop floor.
        :param obstacles: List of obstacles that will be present on the shop floor.
        :param sim_parameter: An object containing the parameters of the simulation.
        """
        # Initialize parameter
        self.zones: list[Zone] = zones
        self.vehicles: list[AGV] = vehicles
        self.obstacles: list[Zone] = obstacles
        self.sim_parameter: SimulationParameters = sim_parameter
        self.map_size: tuple[int, int] = map_size
        self.cell_size: float = sim_parameter.cell_size

        self.conflict_log = []
        self.cell_lookup: dict[tuple[int, int], Cell] = {}  # Dict[(i,j), Cell]
        self.obstacle_grid: np.ndarray | None = None

        self.resource_entries_cache: dict = resource_entries_cache
        self.resource_exits_cache: dict = resource_exits_cache
        self.material_supply_spots: dict = material_supply_spots

        # Initialize additional objects
        self._initialize_cell_lookup(self.zones, self.obstacles)
        # self._build_graph(self.sim_parameter.max_time)

        # Registering the AGVs on the Shop Floor Map
        for agv in self.vehicles:
            self.register_occupation(agv.position, agv.id)

    # ------------------------------------------------------
    # -------- Initialization Helper-Functions -------------
    # ------------------------------------------------------
    def _get_float_range(self, start: float, stop: float) -> list[float]:
        """
        Helper function to get the Distance between points.
        :param start: Start of range.
        :param stop: Stop of range.
        :return: List of floats.
        """
        vals = []
        x = start
        while x < stop:
            vals.append(round(x, 3))
            x += self.cell_size
        return vals

    @staticmethod
    def _in_cell_bounds(
        x: float, y: float, bounds: tuple[float, float, float, float]
    ) -> bool:
        """
        Determine if a point is inside the bounds of the grid.
        :param x: X coordinate of the point
        :param y: Y coordinate of the point
        :param bounds: Bounds of the grid
        :return: Boolean value indicating if the point is inside the bounds of the grid
        """
        x_min, x_max, y_min, y_max = bounds
        return x_min <= x <= x_max and y_min <= y <= y_max

    def _initialize_cell_lookup(self, zones: list[Zone], obstacles: list[Zone]) -> None:
        """
        Initialize the reservation_table based on the zones and obstacles
        :param zones: A zones' list representing the ones on the shop floor.
        :param obstacles: An obstacles' list representing the ones on the shop floor.
        :return: None
        """
        # Combine all active Zones
        all_bounds = zones + obstacles
        if not all_bounds:
            return

        # Aktuelle map_size (z.B. aus sim_param)
        original_x, original_y = self.map_size

        # Berechne Max-Bounds aus den gegebenen Zonen und Hindernissen
        x_max = max(z.bounds[1] for z in all_bounds)
        y_max = max(z.bounds[3] for z in all_bounds)

        # Bestimme neue Größe, aber nur wenn größer als Original
        new_x = max(original_x, int(x_max))
        new_y = max(original_y, int(y_max))
        self.map_size = (new_x, new_y)
        print(self.map_size)

        # Create a cell grid map of the shop floor
        # for x in self._get_float_range(0, new_x + 1):
        #     for y in self._get_float_range(0, new_y + 1):
        #         # Determine the relevant cell
        #         i, j = self.get_cell_index(x, y)
        #         is_obstacle = any(self._in_cell_bounds(x, y, o.bounds) for o in obstacles)
        #         # Create the individual Cell with obstacle information
        #         self.cell_lookup[(i, j)] = Cell(i, j, is_obstacle)

        self.build_cells(new_x, new_y, obstacles)

        # print(self.reservation_table)

    def build_cells(self, new_x, new_y, obstacles):
        """Build the grid and mark cells that intersect with any obstacle."""
        cell_size = self.cell_size
        i_max = int(new_x // cell_size)
        j_max = int(new_y // cell_size)

        # 1. Initialisiere Obstacle-Grid
        self.obstacle_grid = np.zeros((i_max + 1, j_max + 1), dtype=bool)

        # 2. Für jedes Hindernis: Markiere betroffene Zellen direkt
        for obstacle in obstacles:
            x_min, x_max, y_min, y_max = obstacle.bounds

            # Berechne Zellbereich, der vom Hindernis betroffen ist
            i_start = int(np.floor(x_min / cell_size))
            i_end = int(np.floor(x_max / cell_size))
            j_start = int(np.floor(y_min / cell_size))
            j_end = int(np.floor(y_max / cell_size))

            # Clamp zu Grid-Grenzen
            i_start = max(0, i_start)
            i_end = min(i_max, i_end)
            j_start = max(0, j_start)
            j_end = min(j_max, j_end)

            # Sample Punkte in diesem Bereich und prüfe exakt
            for i in range(i_start, i_end + 1):
                for j in range(j_start, j_end + 1):
                    # Teste ob Sample-Punkt in dieser Zelle im Hindernis liegt
                    x_sample = i * cell_size
                    y_sample = j * cell_size

                    if x_min <= x_sample <= x_max and y_min <= y_sample <= y_max:
                        self.obstacle_grid[i, j] = True

        # 3. Erstelle cell_lookup
        for i in range(i_max + 1):
            for j in range(j_max + 1):
                self.cell_lookup[(i, j)] = Cell(i, j, bool(self.obstacle_grid[i, j]))

    # def _build_graph(self, max_time: int) -> None:
    #     """
    #     Build a time-expanded directed graph with 8-neighbor connectivity.
    #     Each node is a tuple(i, j, t) representing cell (i, j) at time t.
    #     Diagonal moves are allowed unless blocked by obstacles.
    #     :param max_time: The maximum time steps the graph should be expanded to.
    #     :return: None
    #     """
    #     shop_floor_graph = nx.DiGraph()
    #     for (i, j), cell in self.cell_lookup.items():
    #         if cell.is_obstacle:
    #             continue
    #         for t in range(max_time):
    #             current = (i, j, t)
    #             for di, dj in [  # 8 directions
    #                 (-1, 0), (1, 0), (0, -1), (0, 1),  # N, S, W, E
    #                 (-1, -1), (-1, 1), (1, -1), (1, 1)  # NW, NE, SW, SE
    #             ]:
    #                 ni, nj = i + di, j + dj
    #
    #                 # Zielzelle muss existieren und frei sein
    #                 if (ni, nj) not in self.cell_lookup or self.cell_lookup[(ni, nj)].is_obstacle:
    #                     continue
    #
    #                 # Diagonale Bewegungen nur, wenn beide orthogonalen Nachbarn frei sind → kein Corner-Cutting
    #                 if di != 0 and dj != 0:
    #                     if (((i + di, j) not in self.cell_lookup or
    #                          self.cell_lookup[(i + di, j)].is_obstacle) or
    #                             ((i, j + dj) not in self.cell_lookup or
    #                              self.cell_lookup[(i, j + dj)].is_obstacle)):
    #                         continue
    #
    #                 # Kosten
    #                 weight = math.sqrt(2) if abs(di) + abs(dj) == 2 else 1.0
    #                 shop_floor_graph.add_edge(current, (ni, nj, t + 1), weight=weight)
    #     self.graph = shop_floor_graph

    # ------------------------------------------------------
    # -------------- Cell API Functions --------------------
    # ------------------------------------------------------
    def get_cell(self, param_1: float | int, param_2: float | int) -> Cell:
        """
        Get the Cell object at (x, y).
        If the parameters are integer, they will be treated as the index of the cell.
        If the parameters are float, they will be treated as coordinates in an unknown cell.
        :param param_1: Either x coordinate or i-index of the Cell object.
        :param param_2: Either y coordinate or j-index of the Cell object.
        :return: Cell object at the coordinates (x, y)/index (i,j).
        """
        if isinstance(param_1, int) and isinstance(param_2, int):
            return self.cell_lookup.get((param_1, param_2), None)
        elif isinstance(param_1, float) and isinstance(param_2, float):
            i, j = self.get_cell_index(param_1, param_2)
            return self.cell_lookup.get((i, j), None)
        else:
            raise KeyError(
                f"The Parameters have to be the same type (int or float), "
                f"but got {type(param_1)} and {type(param_2)} instead"
            )

    def get_cell_center(self, i: int, j: int) -> tuple[float, float]:
        """
        Get the center coordinates of the cell at index (i,j).
        :param i: Index of the cell.
        :param j: Index of the cell.
        :return: A tuple with the center coordinates of the cell as floats.
        """
        x = (i + 0.5) * self.cell_size
        y = (j + 0.5) * self.cell_size
        return x, y

    def get_cell_index(self, x: float, y: float) -> tuple[int, int]:
        """
        Get the reservation_table index, a given coordinate (x,y) corresponds to.
        :param x: X Coordinate of the point.
        :param y: Y Coordinate of the point.
        :return: Cell index, the point corresponds to.
        """
        return int(x // self.cell_size), int(y // self.cell_size)

    def get_cell_utilization(self) -> list[Cell]:
        """
        Calculate the utilization of the floor map's utilization_table
        :return: A list of utilization_table sorted by their utilization.
        """
        utilization_table = []
        for cell in self.cell_lookup.keys():
            utilization_table.append(self.cell_lookup[cell])
        reservation_table_sorted = sorted(
            utilization_table, key=lambda c: len(c.occupation), reverse=True
        )
        return reservation_table_sorted

    # ------------------------------------------------------
    # ----------- Occupancy Helper-Functions ---------------
    # ------------------------------------------------------
    def register_occupation(self, traj: TrajectoryPoint, agv_id: int) -> bool:
        """
        Register the occupation of a cell at a time step t.
        :param agv_id: The occupying AGVs ID.
        :param traj: A TrajectoryPoint object.
        :return: Boolean value indicating if the cell occupation was registered.
        """
        trajectory_time = traj.step_time
        cell = self.get_cell(traj.x, traj.y)
        if cell.occupation.get(traj.step_time, None) is None:
            cell.occupation.update({trajectory_time: agv_id})
            return True
        else:
            print(f"The slot ({cell.i},{cell.j},{traj.step_time}) is already booked.")
            return False

    def unregister_occupation(self, traj: TrajectoryPoint) -> bool:
        """
        Unregister the occupation of a cell at a time step t.
        :param traj: A TrajectoryPoint object.
        :return: Boolean value indicating if the cell occupation was successfully unregistered.
        """
        t = traj.step_time
        cell = self.get_cell(traj.x, traj.y)
        if (
            cell.occupation.pop(t, None) is not None
            and cell.reservation.pop(t, None) is not None
        ):
            return True
        else:
            print(
                f"The occupied time {t} for cell {cell.i},{cell.j} was not found. KeyError {traj}"
            )
            return False

    def get_occupation(self, traj: TrajectoryPoint) -> int | None:
        """
        Determine the owner of a cell at a certain timestamp.
        :param traj: TrajectoryPoint of a Position on the shop floor.t.
        :return: ID of the occupying AGV or None.
        """
        t = traj.step_time
        cell = self.get_cell(traj.x, traj.y)
        return cell.occupation.get(t, None)

    def is_occupied(self, traj: TrajectoryPoint) -> bool:
        """
        Determine if a cell is occupied.
        :param traj: TrajectoryPoint of a Position on the shop floor.t.
        :return: Boolean value indicating whether the cell is occupied.
        """
        return self.get_occupation(traj) is not None

    # ------------------------------------------------------
    # ---------- Reservation Helper-Functions --------------
    # ------------------------------------------------------
    def register_reservation(
        self, traj: TrajectoryPoint, agv_id: int, kind: State
    ) -> bool:
        """
        Tries to create a reservation for (i,j,t). If there is an existing one, returns False and otherwise True.
        (Check if the slot is already occupied or reserved by another AGV).
        :param traj: A TrajectoryPoint object defining a point in time on the shop floor.
        :param agv_id: ID of the agv to reserve.
        :param kind: Kind of the reservation.
        :return: Boolean value indicating if the reservation was created.
        """
        t = traj.step_time
        cell = self.get_cell(traj.x, traj.y)
        reservation_item = Reservation(kind=kind, agv_id=agv_id)
        if (
            cell.reservation.get(t, None) is None
            and cell.occupation.get(t, None) is None
            or kind == State.BOUND
        ):
            cell.reservation.update({t: reservation_item})
            return True
        else:
            msg = f"The slot ({cell.i},{cell.j},{t}) is already reserved or booked."
            self.conflict_log.append(msg)
            print(msg)
            return False

    def unregister_reservation(self, traj: TrajectoryPoint) -> bool:
        """
        Remove reservation (rollback).
        :param traj: A TrajectoryPoint object defining a point in time on the shop floor.
        :return: Boolean value indication if the reservation was removed.
        """
        t = traj.step_time
        cell = self.get_cell(traj.x, traj.y)
        if cell.reservation.pop(t, None) is not None:
            return True
        else:
            print(
                f"The reservation at timestamp {t} for cell {cell.i},{cell.j} was not found. "
                f"KeyError for Trajectory: {traj}"
            )
            return False

    def get_reservation(self, traj: TrajectoryPoint) -> Reservation | None:
        """
        Return the reservation object for the slot defined by traj if existing, else return None.
        :param traj: A TrajectoryPoint object defining a point in time on the shop floor.
        :return: Reservation class if exists, None otherwise.
        """
        t = traj.step_time
        cell = self.get_cell(traj.x, traj.y)
        return cell.reservation.get(t, None)

    def is_reserved(self, traj: TrajectoryPoint) -> bool:
        """
        Determine if a cell is reserved.
        :param traj: A TrajectoryPoint object defining a point in time on the shop floor.
        :return: Boolean value indicating whether the cell is reserved.
        """
        return self.get_reservation(traj) is not None

    def confirm_reservation(self, traj: TrajectoryPoint, agv_id: int) -> bool:
        """
        Promote a reservation to authoritative occupation entries (commit).
        :param traj: A TrajectoryPoint object defining a point in time on the shop floor.
        :param agv_id: ID of the agv that is going to be booked on the slot.
        :return: Boolean value indicating if the reservation was created.
        """
        if self.get_reservation(traj) is not None and self.get_occupation(traj) is None:
            self.unregister_reservation(traj)
            self.register_occupation(traj, agv_id)
            return True
        else:
            print(
                f"The reservation for {traj} could not be confirmed. "
                f"Either there was no registration [Registration: {self.get_reservation(traj)}], "
                f"or the slot is already occupied [Occupation owner: {self.get_occupation(traj)}]"
            )
            return False

    def reserve_path(self, path: list[TrajectoryPoint], agv_id: int) -> bool:
        reserved = []
        for p in path:
            # Skip already occupied-by-self slots (z.B. Start)
            owner = self.get_occupation(p)
            if owner == agv_id:
                continue
            ok = self.register_reservation(traj=p, agv_id=agv_id, kind=State.TRANSPORT)
            if not ok:
                # rollback any earlier reservations
                for q in reversed(reserved):
                    self.unregister_reservation(q)
                return False
            reserved.append(p)
        return True

    def confirm_path(self, path: list[TrajectoryPoint], agv_id: int) -> bool:
        confirmed = []
        for p in path:
            ok = self.confirm_reservation(traj=p, agv_id=agv_id)
            if not ok:
                # rollback already confirmed reservation_table to reservations again
                for q in reversed(confirmed):
                    # undo occupation and re-create reservation to maintain consistency
                    try:
                        self.unregister_occupation(q)
                    except Exception as e:
                        print(f"Exception while unregistering occupation: {e}")
                        pass
                    self.register_reservation(
                        traj=q, agv_id=agv_id, kind=State.TRANSPORT
                    )
                # and remove any remaining reservations on the rest of the path
                for r in path:
                    try:
                        self.unregister_reservation(r)
                    except Exception as e:
                        print(f"Exception while unregistering reservation: {e}")
                        pass
                return False
            confirmed.append(p)
        return True

    # ------------------------------------------------------
    # ------------ Idle Logic Helper-Functions -------------
    # ------------------------------------------------------
    def get_idle(self, traj: TrajectoryPoint) -> tuple[int, int] | None:
        cell = self.get_cell(traj.x, traj.y)
        if cell and cell.idle_from is not None:
            return cell.idle_from
        else:
            return None

    def is_idle(self, traj: TrajectoryPoint) -> bool:
        return self.get_idle(traj) is not None

    def register_idle(self, traj: TrajectoryPoint, agv_id: int) -> bool:
        t = traj.step_time
        cell = self.get_cell(traj.x, traj.y)
        if cell.idle_from is None:
            cell.set_idle(timestamp=t, agv_id=agv_id)
            return True
        else:
            print(f"The idling on {traj} could not be registered.")
            return False

    @staticmethod
    def unregister_idle(cell: Cell) -> bool:
        if cell.idle_from is not None:
            cell.idle_from = None
            return True
        else:
            print(
                f"The idle from {cell.idle_from} could not be unregistered. There is no AGV idling here."
            )
            return False

    # ------------------------------------------------------
    # --------- Debounce Logic Helper-Functions ------------
    # ------------------------------------------------------
    def find_neighbors_to_debounce(
        self, traj: TrajectoryPoint, d8: bool = True
    ) -> list[TrajectoryPoint] | None:
        """
        Search for a cell which is free in the reservation- and in
        the occupation-table and is a dirct neighbor to the source trajectory.
        :param traj: A TrajectoryPoint object defining the source of the debouncing.
        :param d8: Boolean value indicating if AGV can move diagonal (On all eight neighbors).
        :return: List of Tuples representing the indices of free reservation_table if existing, None otherwise.
        """
        t1 = traj.step_time + 1
        i, j = self.get_cell_index(traj.x, traj.y)

        # Prepare offset
        if d8:
            offsets = product([-1, 0, 1], repeat=2)
        else:
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        unoccupied = []
        for di, dj in offsets:
            if di == 0 and dj == 0:
                continue  # Skip the origin

            x, y = i + di, j + dj
            poi = TrajectoryPoint(x, y, t1)
            if self._in_cell_bounds(x, y, (0, self.map_size[0], 0, self.map_size[1])):
                if (
                    not self.is_occupied(poi)
                    and not self.is_reserved(poi)
                    and self.get_cell(poi.x, poi.y).idle_from is None
                ):
                    unoccupied.append(poi)

        # It has to be assumed that the position the second agv is approaching from is free.
        # To be debounce-able, there has to be at least one other available neighbor.
        if len(unoccupied) > 1:
            return unoccupied
        else:
            print(
                f"The slot at {traj} reserved by {self.get_occupation(traj)} is not debounce-able."
            )
            return None

    def attempt_debounce(self, current_position: TrajectoryPoint, agv_id) -> bool:
        """
        Debounce an AGV that is reserved for this slot by moving it back and forth.
        Cannot be used on AGVs doing REPOSITION or TRANSPORT orders.
        :param current_position: A TrajectoryPoint giving the agv's current position.
        :return: Boolean value indicating if the debouncing was successful.
        """
        # Chose a free adjacent cell to debounce
        free_cells = self.find_neighbors_to_debounce(current_position)
        try:
            free_cells.remove(current_position)
        except ValueError as e:
            print(
                f"The AGVs current position {current_position} "
                f"could not be deleted from free reservation_table {free_cells}. "
                f"It seems like it is already occupied. {e}"
            )
            return False

        # Confirm that status quo → try to perform the debouncing
        for debounce_target in free_cells:
            old_reservation = self.get_reservation(debounce_target)
            if old_reservation is None:
                self.unregister_reservation(current_position)
                self.register_reservation(
                    traj=debounce_target, agv_id=agv_id, kind=State.DEBOUNCE
                )
                return True
            else:
                continue

        # If no possible debounce can be found → False
        return False

    def attempt_debounce_idle(self, idle_cell: Cell, current_t: int) -> bool:
        """
        Try to move an idle AGV aside when another AGV needs its cell.
        :param idle_cell: A TrajectoryPoint giving the agv's idle cell.
        :param current_t: An integer giving the timestep at which the debouncing should be performed.
        :return: Boolean value indicating if the debouncing was successful.
        """
        i, j = idle_cell.i, idle_cell.j
        idle_t, idle_agv = idle_cell.idle_from
        free_targets = self.find_neighbors_to_debounce(
            traj=TrajectoryPoint(idle_cell.i, idle_cell.j, current_t)
        )

        # Neue Zelle reservieren
        target = random.choice(free_targets)
        target.idle_from = (current_t + 1, idle_agv)

        # Alte Zelle freigeben
        idle_cell.idle_from = None
        print(
            f"Debounced idle AGV {idle_agv} from {(i, j)} to {(target.i, target.j)} at t={current_t + 1}"
        )

        # Alle Zeitschritte vom letzten Idle-Zeitpunkt bis jetzt reservieren
        for t in range(idle_t, current_t + 1):
            traj = TrajectoryPoint(target.i, target.j, t)
            ok = self.register_reservation(traj=traj, agv_id=idle_agv, kind=State.IDLE)
            if not ok:
                print(
                    f"[DEBOUNCE] Reservation for idle AGV {idle_agv} at ({target.i},{target.j},{t}) failed."
                )

        # 5. Frühere Idle-Einträge löschen (veraltete Einträge)
        for c in self.cell_lookup.values():
            if c.idle_from and c.idle_from[1] == idle_agv and c is not target:
                if c.idle_from[0] <= current_t:
                    self.unregister_idle(cell=c)

        print(
            f"[DEBOUNCE] Idle AGV {idle_agv} moved from {(i, j)} to {(target.i, target.j)} at t={current_t + 1}"
        )
        return True
