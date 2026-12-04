from __future__ import annotations

from datetime import datetime, timedelta
from copy import deepcopy
from typing import Optional, Dict, Any, Tuple, List, TYPE_CHECKING

import numpy as np

from ofact.twin.path_planning.classes import (
    ShopFloorMap,
    AGV,
    SimulationParameters,
    TransportOrder,
    TrajectoryPoint,
    Zone,
    State,
)
from ofact.twin.path_planning.scheduler import try_schedule_single_order, Scheduler
from ofact.twin.state_model.entities import (
    StationaryResource,
    ActiveMovingResource,
    WorkStation,
    Storage,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.entities import PhysicalBody, Resource, ProcessExecution


def _station_entry_cells(
    center: tuple[float, float],
    edge: list[tuple[float, float]],
    cell_size: float = 1.0,
) -> list[tuple[float, float]]:
    """
    Returns cell centers one cell outside the station entry edge (away from center).

    Example:
        center=(1,1), edge=((0,0),(0,2)) → [(-0.5, 0.5), (-0.5, 1.5)]
    """
    (r1, c1), (r2, c2) = edge

    if r1 == r2:  # horizontale Kante
        sign = -1 if (r1 - center[0]) < 0 else 1  # vom Center weg
        entry_row = r1 + sign * cell_size / 2
        c_lo, c_hi = min(c1, c2), max(c1, c2)
        n = round((c_hi - c_lo) / cell_size)
        return [(entry_row, c_lo + (k + 0.5) * cell_size) for k in range(n)]

    elif c1 == c2:  # vertikale Kante
        sign = -1 if (c1 - center[1]) < 0 else 1
        entry_col = c1 + sign * cell_size / 2
        r_lo, r_hi = min(r1, r2), max(r1, r2)
        n = round((r_hi - r_lo) / cell_size)
        return [(r_lo + (k + 0.5) * cell_size, entry_col) for k in range(n)]

    raise ValueError(f"Entry edge must be axis-aligned: {edge}")


def _get_resources_spots(stationary_resources: list[StationaryResource]):
    resource_entries_cache = {}
    resource_exits_cache = {}
    material_supply_spots = {}

    # for resource in non_stationary_resources:
    #     pass

    for resource in stationary_resources:
        if resource not in resource_entries_cache:
            if resource.entry_edge:
                if isinstance(resource, StationaryResource):
                    origin_positions_entries: list[tuple[float, float]] = (
                        _station_entry_cells(resource.position, resource.entry_edge)
                    )
                else:
                    continue

                resource_entries_cache[resource] = origin_positions_entries
            else:
                if "Loading" in resource.name:
                    resource_entries_cache[resource] = resource.get_position()
                else:  # warehouse
                    warehouse_position = list(resource.get_position())
                    warehouse_position[1] -= resource.physical_body.length / 2
                    resource_entries_cache[resource] = tuple(warehouse_position)

        if resource not in resource_exits_cache:
            if resource.exit_edge:
                if isinstance(resource, StationaryResource):
                    origin_positions_exit: list[tuple[float, float]] = (
                        _station_entry_cells(resource.position, resource.exit_edge)
                    )
                else:
                    continue  # ToDo: No transport

                resource_exits_cache[resource] = origin_positions_exit
            else:
                if "Loading" in resource.name:
                    resource_exits_cache[resource] = resource.get_position()
                else:  # warehouse
                    warehouse_position = list(resource.get_position())
                    warehouse_position[1] -= resource.physical_body.length / 2
                    resource_exits_cache[resource] = tuple(warehouse_position)

        if resource not in material_supply_spots:
            origin_position = list(resource.get_position())
            if origin_position[1] > 5:
                origin_position[1] += resource.physical_body.length / 2
            else:
                origin_position[1] -= resource.physical_body.length / 2
            material_supply_spots[resource] = tuple(origin_position)

    return resource_entries_cache, resource_exits_cache, material_supply_spots


class DigitalTwinAdapter:
    """
    Describing the information the routing core expects from the digital twin.
    """

    def __init__(self, state_model):
        self._state_model = state_model
        self.agv_list = None

    def get_layout(
        self,
        start_time: int | datetime,
        simulation_end: int | datetime,
        agv_list: List[AGV],
    ) -> ShopFloorMap:
        """
        Returns layout information required to build the ShopFloorMap.
        The exact structure is DT-specific (zones, obstacles, map size, cell size, etc.).
        """
        stationary_resources = self._state_model.get_stationary_resources()
        plant = self._state_model.get_plant()
        corners = plant.corners

        def get_floor_area(physical_body: PhysicalBody):
            position = physical_body.position
            half_width = physical_body.width / 2
            half_length = physical_body.length / 2

            floor_area = (
                position[0] - half_width,
                position[0] + half_width,
                position[1] - half_length,
                position[1] + half_length,
            )

            return floor_area

        # visible stations

        obstacles_stationary = [
            stationary_resource
            for stationary_resource in stationary_resources
            if not isinstance(stationary_resource, Storage)
        ]
        not_obstacles_stationary = [
            stationary_resource
            for stationary_resource in stationary_resources
            if isinstance(stationary_resource, Storage)
        ]

        resource_entries_cache, resource_exits_cache, material_supply_spots = (
            _get_resources_spots(stationary_resources)
        )

        obstacle_zones = [
            Zone(
                id=str(stationary_resource.identification)
                + "_"
                + stationary_resource.name,
                bounds=get_floor_area(stationary_resource.physical_body),
            )
            for stationary_resource in obstacles_stationary
        ]

        not_obstacles_zones = [
            Zone(
                id=str(stationary_resource.identification)
                + "_"
                + stationary_resource.name,
                bounds=get_floor_area(stationary_resource.physical_body),
            )
            for stationary_resource in not_obstacles_stationary
        ]

        zones = not_obstacles_zones + obstacle_zones

        # obstacles
        obstacles = obstacle_zones

        map_size = (corners[1][0] - corners[0][0], corners[2][1] - corners[1][1])

        sim_params = self.get_simulation_parameters(simulation_end)

        shop_floor = ShopFloorMap(
            zones=zones,
            vehicles=agv_list,
            obstacles=obstacles,
            sim_parameter=sim_params,
            map_size=map_size,
            resource_entries_cache=resource_entries_cache,
            resource_exits_cache=resource_exits_cache,
            material_supply_spots=material_supply_spots,
        )

        for a in agv_list:
            if shop_floor.get_occupation(a.position) is None:
                shop_floor.register_occupation(a.position, a.id)

        return shop_floor

    def get_active_moving_resources(self, start_time: int | datetime) -> List[AGV]:
        """
        Returns a list of vehicle descriptions (id, position, speed, etc.).
        The mapping from this representation to AGV instances is project-specific.
        """
        active_moving_resources = self._state_model.get_active_moving_resources()
        agv_list = [
            AGV(
                id=str(active_moving_resource.identification)
                + "_"
                + active_moving_resource.name,
                agv_speed=active_moving_resource.speed,
                available_at=start_time,
                position=TrajectoryPoint(
                    *active_moving_resource.get_position(), start_time
                ),
            )
            for active_moving_resource in active_moving_resources
        ]
        return agv_list

    def get_simulation_parameters(self, simulation_end) -> SimulationParameters:
        """
        Returns routing-related simulation parameters (e.g. cell_size, headway_k, max_time).
        The mapping to SimulationParameters is project-specific.
        """
        sim_params = SimulationParameters(
            load_time=timedelta(seconds=1),
            unload_time=timedelta(seconds=1),
            max_time=simulation_end,
            cell_size=1.0,
        )

        return sim_params


class RoutingService:
    """
    High-level interface for integrating the routing core into a digital twin.

    This class encapsulates:
      - The ShopFloorMap (environment and reservations/occupations).
      - The list of AGVs and their current state.
      - The single-order scheduling core.

    The digital twin interacts with this class instead of calling low-level
    planner/scheduler functions directly.
    """

    def __init__(
        self,
        shop_floor_map: ShopFloorMap,
        active_moving_resources: list[AGV],
        sim_parameter: SimulationParameters,
        current_time: int | datetime = 0,
    ):
        """
        Initializes the routing service with an existing shop floor and AGV state.

        :param shop_floor_map: ShopFloorMap representing the current environment.
        :param active_moving_resources: List of AGV instances operating on the shop floor.
        :param sim_parameter: SimulationParameters defining simulation and timing constraints.
        """
        self.shop_floor_map = shop_floor_map
        self.active_moving_resources = active_moving_resources
        self.agv_mapper: dict[str, AGV] = {
            agv.id: agv for agv in active_moving_resources
        }
        self.simulation_parameters = sim_parameter

        self.scheduler: Scheduler = Scheduler(
            shop_floor_map=shop_floor_map,
            simulation_parameters=sim_parameter,
            current_time=current_time,
        )

        # Internal storage for scheduled orders (by ID).
        self._orders: Dict[str, TransportOrder] = {}
        self._transport_order_by_process_execution: Dict[str, TransportOrder] = {}

    # ----------------------------------------------------------------------
    # Factory for DT integration (placeholder)
    # ----------------------------------------------------------------------
    @classmethod
    def from_state_model(
        cls,
        state_model,
        current_time: int | datetime = 0,
        simulation_end: int | datetime = 0,
    ) -> "RoutingService":
        """
        Factory method that demonstrates how the routing core would collect its
        input data from a digital twin via an adapter.

        The concrete adapter implementation and the mapping from the adapter's
        data structures to ShopFloorMap, AGVs and SimulationParameters must be
        provided by the digital-twin team.

        :param state_model: state_model objects that contains parameters such as the layout
        :param current_time: current time of the routing service
        :param simulation_end: end of simulation/ max datetime
        adapter: Adapter instance that exposes DT data through the DigitalTwinAdapter protocol.
        :return: Initialized RoutingService instance.
        """

        state_model_adapter: DigitalTwinAdapter = DigitalTwinAdapter(state_model)
        agv_list = state_model_adapter.get_active_moving_resources(current_time)

        routing_service = RoutingService(
            shop_floor_map=state_model_adapter.get_layout(
                current_time, simulation_end, agv_list
            ),
            active_moving_resources=agv_list,
            sim_parameter=state_model_adapter.get_simulation_parameters(simulation_end),
            current_time=current_time,
        )

        return routing_service

    def simulate_until(self, new_current_time: datetime) -> None:
        """
        Simulate the map until the new_current_time.

        The digital twin should call this whenever its global time advances.
        The routing core itself does not advance time autonomously.

        Also, the order have to progress until the new time

        :param new_current_time: Current simulation time step.
        """
        self.scheduler.schedule_until(new_current_time)

    # ----------------------------------------------------------------------
    # Scheduling API
    # ----------------------------------------------------------------------
    def add_process_execution(
        self,
        process_execution: ProcessExecution,
        active_moving_resource: ActiveMovingResource,
    ):
        """Add process executions with spatial or resource assignment changes"""

        origin_resource = process_execution.origin
        destination_resource = process_execution.destination

        # print(f"Transportation Order from {origin_resource.name} ({type(origin_resource)}) "
        #       f"to {destination_resource.name} ({type(destination_resource)}) - {process_execution.get_process_name()}")

        start_time = process_execution.executed_start_time
        end_time = process_execution.executed_end_time

        transport_order_identification = f"{process_execution.order.identification}_{process_execution.identification}"

        if "Main" in active_moving_resource.name:
            origin_positions_exit = self.shop_floor_map.resource_exits_cache[
                origin_resource
            ]
            destination_positions_entry = self.shop_floor_map.resource_entries_cache[
                destination_resource
            ]
        elif "Individual" in active_moving_resource.name:
            origin_positions_exit = self.shop_floor_map.material_supply_spots[
                origin_resource
            ]
            destination_positions_entry = self.shop_floor_map.material_supply_spots[
                destination_resource
            ]
        else:
            raise Exception

        source_trajectories = [
            TrajectoryPoint(*origin_position_exit, start_time)
            for origin_position_exit in origin_positions_exit
        ]
        target_trajectories = [
            TrajectoryPoint(*destination_position_entry, end_time)
            for destination_position_entry in destination_positions_entry
        ]
        available_from = start_time

        print(
            f"Transportation Order from {origin_resource.name} ({type(origin_resource)}) "
            f"to {destination_resource.name} ({type(destination_resource)}) - {process_execution.get_process_name()}"
        )

        agv = self.agv_mapper[
            str(active_moving_resource.identification)
            + "_"
            + active_moving_resource.name
        ]

        transport_order = TransportOrder(
            id=transport_order_identification,
            source_trajectories=source_trajectories,
            target_trajectories=target_trajectories,
            start_time=start_time,
            available_from=available_from,
            agv=agv,
            skips=timedelta(seconds=0),
        )
        self._transport_order_by_process_execution[process_execution] = transport_order
        self.scheduler.add_order(transport_order)

    def checkout_agv(self, process_execution, current_time, active_moving_resource):
        if "Individual" in active_moving_resource.name:
            return

        agv = self.agv_mapper[
            str(active_moving_resource.identification)
            + "_"
            + active_moving_resource.name
        ]

        # Set to the exit area
        if (
            process_execution.destination
            not in self.shop_floor_map.resource_exits_cache
        ):
            print(
                process_execution.destination, self.shop_floor_map.resource_exits_cache
            )
            raise Exception(
                self.resource_exits_cache.shop_floor_map,
                process_execution.destination,
                process_execution.destination.name,
            )
        position = process_execution.main_resource.get_position()
        time_stamp = current_time
        trajectory = None
        while time_stamp <= process_execution.executed_end_time:
            trajectory = TrajectoryPoint(
                float(position[0]), float(position[1]), time_stamp
            )
            self.shop_floor_map.register_reservation(
                traj=trajectory, agv_id=agv.id, kind=State.BOUND
            )
            self.shop_floor_map.register_occupation(trajectory, agv.id)

            # agv.available_at = step_time
            agv.trajectory.append(trajectory)
            time_stamp += timedelta(seconds=1)

            time_stamp += timedelta(seconds=1)

        agv.position = trajectory

    def checkin_agv(self, process_execution, current_time, active_moving_resource):
        if "Individual" in active_moving_resource.name:
            return

        agv = self.agv_mapper[
            str(active_moving_resource.identification)
            + "_"
            + active_moving_resource.name
        ]

        end_time = current_time + timedelta(seconds=1)  # after the process
        # ToDo: check if the field is free
        # Set to the exit area
        exit_positions = self.shop_floor_map.resource_exits_cache[
            process_execution.destination
        ]
        exit_position = exit_positions[0]  # ToDo
        exit_trajectory = TrajectoryPoint(
            float(exit_position[0]), float(exit_position[1]), end_time
        )

        successful = self.shop_floor_map.register_reservation(
            traj=exit_trajectory, agv_id=agv.id, kind=State.REPOSITION
        )
        while not successful:
            end_time = process_execution.executed_end_time + timedelta(
                seconds=1
            )  # after the process
            exit_trajectory = TrajectoryPoint(
                float(exit_position[0]), float(exit_position[1]), end_time
            )

            successful = self.shop_floor_map.register_reservation(
                traj=exit_trajectory, agv_id=agv.id, kind=State.REPOSITION
            )  # could be a problem?

        self.shop_floor_map.register_occupation(exit_trajectory, agv.id)

        agv.position = exit_trajectory
        # agv.available_at = step_time
        agv.trajectory.append(exit_trajectory)

        end_time -= timedelta(seconds=1)
        return end_time

    def execute_process_execution(
        self, process_execution: ProcessExecution, current_time
    ):
        transport_order = self._transport_order_by_process_execution[process_execution]
        start_time, end_time = self.scheduler.execute_order(
            transport_order, current_time
        )

        return start_time, end_time

    def check_delay(self, planned_process_execution: ProcessExecution, current_time):
        # ToDo: would only make sense if the time would vary after planning,

        transport_order = self._transport_order_by_process_execution[
            planned_process_execution
        ]
        new_end_time = self.scheduler.check_delay(transport_order, current_time)

        return new_end_time

    def print_conclusions(self):
        self.scheduler.print_conclusions()

    def schedule_order(self, order: TransportOrder) -> bool:
        """
        Schedules and commits a single transport order using the underlying
        single-order scheduling core.

        The order is passed through `try_schedule_single_order`. On success,
        the order is stored internally and its metadata (trajectory, finished_at,
        delay, etc.) are updated.

        This function performs no retries or rescheduling on failure. It is the
        "online" counterpart to the batch-oriented `schedule_orders`.

        :param order: TransportOrder instance to be scheduled.
        :return: True if the order was successfully scheduled, False otherwise.
        """
        ok = try_schedule_single_order(
            order=order,
            agv_list=self.active_moving_resources,
            shop_floor=self.shop_floor_map,
            sim_parameter=self.simulation_parameters,
        )

        if ok:
            self._orders[order.id] = order

        return ok

    def create_and_schedule_order(
        self,
        source_xy: Tuple[float, float],
        target_xy: Tuple[float, float],
        earliest_start: int,
        priority: int = 0,
    ) -> TransportOrder:
        """
        Convenience API for the digital twin: create a TransportOrder from simple
        parameters and immediately try to schedule it.

        The actual construction of the TransportOrder object depends on the
        project-specific constructor and must be adapted accordingly. This method
        is therefore a structural placeholder.

        Typical usage pattern in a DT integration:
          - Map (source_xy, target_xy, earliest_start, priority) to a TransportOrder
            instance according to the project's data model.
          - Call `schedule_order(order)` to run the routing.

        :param source_xy: World coordinates of the source location (x, y).
        :param target_xy: World coordinates of the target location (x, y).
        :param earliest_start: Earliest start time for the order.
        :param priority: Optional order priority.
        :return: TransportOrder instance with its `success` flag set according to the scheduling result.
        """
        # ------------------------------------------------------------------
        # NOTE:
        #   The TransportOrder constructor and required fields are project-
        #   specific. The following block is intentionally left as a
        #   placeholder to be adapted to the actual TransportOrder signature.
        # ------------------------------------------------------------------
        raise NotImplementedError(
            "create_and_schedule_order must be adapted to the concrete "
            "TransportOrder constructor used in this project."
        )

    # ----------------------------------------------------------------------
    # ETA estimation / dry-run planning (Estimated Time of Arrival)
    # ----------------------------------------------------------------------
    def estimate_order_eta(self, order: TransportOrder) -> Dict[str, Optional[int]]:
        """
        Estimates the ETA and duration for a hypothetical order without
        changing the global state of the routing core.

        The method performs a dry-run scheduling on deep copies of the
        ShopFloorMap and AGV list. The original objects and internal state
        remain untouched.

        :param order: Hypothetical TransportOrder to evaluate.
        :return: Dictionary with fields:
                 - 'feasible': bool, whether a route could be planned.
                 - 'eta': int | None, estimated finish time if feasible.
                 - 'duration': int | None, planned duration if feasible.
        """
        # Create deep copies so that the global state is not modified.
        shop_floor_copy = deepcopy(self.shop_floor_map)
        active_moving_resources_copy = deepcopy(self.active_moving_resources)
        order_copy = deepcopy(order)

        ok = try_schedule_single_order(
            order=order_copy,
            agv_list=active_moving_resources_copy,
            shop_floor=shop_floor_copy,
            sim_parameter=self.simulation_parameters,
        )

        if not ok:
            return {"feasible": False, "eta": None, "duration": None}

        return {
            "feasible": True,
            "eta": order_copy.finished_at,
            "duration": order_copy.planned_duration,
        }

    # ----------------------------------------------------------------------
    # State accessors for the DT
    # ----------------------------------------------------------------------
    def get_agv_state(self, agv_id: int) -> Optional[Dict[str, Any]]:
        """
        Returns a lightweight snapshot of the current state of a single AGV.

        :param agv_id: Identifier of the AGV.
        :return: Dictionary with id, position, available_at and current_order,
                 or None if the AGV does not exist.
        """
        agv = next((a for a in self.active_moving_resources if a.id == agv_id), None)
        if agv is None:
            return None

        return {
            "id": agv.id,
            "position": (agv.position.x, agv.position.y, agv.position.step_time),
            "available_at": agv.available_at,
            "current_order": agv.current_order,
        }

    def get_order_status(self, order_id: str) -> Optional[Dict[str, Any]]:
        """
        Returns a lightweight status view of a previously scheduled order.

        :param order_id: Identifier of the order.
        :return: Dictionary with status information (id, success, start_time,
                 finished_at, delay, planned_duration) or None if the order
                 is unknown to this service.
        """
        order = self._orders.get(order_id)
        if order is None:
            return None

        return {
            "id": order.id,
            "success": order.success,
            "start_time": order.start_time,
            "finished_at": order.finished_at,
            "delay": order.delay,
            "planned_duration": order.planned_duration,
        }
