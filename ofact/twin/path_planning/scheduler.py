"""
ToDo
"""

from copy import deepcopy, copy
from collections import deque, defaultdict
from datetime import timedelta
from itertools import combinations

from ofact.twin.path_planning.planner import *
from ofact.twin.path_planning.classes import (
    State,
    TransportOrder,
    AGV,
    ShopFloorMap,
    SimulationParameters,
)


from ofact.twin.path_planning.evaluation import *  # DEBUG


def clean_duplicate_trajectory(traj: list[TrajectoryPoint]) -> list[TrajectoryPoint]:
    """
    Remove duplicate entries from a trajectory list based on (x, y, t).
    :param traj: List of TrajectoryPoint objects.
    :return: Deduplicated trajectory preserving original order.
    """
    seen = set()
    result = []
    for p in traj:
        key = (p.x, p.y, p.step_time)
        if key not in seen:
            result.append(p)
            seen.add(key)
    return result


class Scheduler:
    def __init__(
        self,
        shop_floor_map: ShopFloorMap,
        simulation_parameters: SimulationParameters,
        current_time: datetime,
    ):
        self.shop_floor_map: ShopFloorMap = shop_floor_map
        self.sim_parameter: SimulationParameters = simulation_parameters

        # Current time is maintained by the DT and can be used as reference.
        self.current_time: int | datetime = current_time

        self._transport_orders_requested: dict[datetime, list[TransportOrder]] = {}
        self._ready_to_release: list[TransportOrder] = []
        self._transport_orders_in_progress: list[TransportOrder] = []
        self._transport_orders_finished: list[TransportOrder] = []

        # min durations matrix
        dict1 = self.shop_floor_map.resource_entries_cache
        dict2 = self.shop_floor_map.resource_exits_cache
        positions_set = [(dict1[k1], dict2[k2]) for k1, k2 in product(dict1, dict2)]

        routes = list(combinations(positions_set, 2))

        self.route_min_duration_matrix = {}
        for start_pos, end_pos in routes:
            shortest_possible_duration = get_shortest_possible_time(
                sim_params=simulation_parameters,
                shop_floor=shop_floor_map,
                random_agv=self.shop_floor_map.vehicles[0],
                start_pos=start_pos,
                end_pos=end_pos,
            )
            self.route_min_duration_matrix[(start_pos, end_pos)] = (
                shortest_possible_duration
            )
            self.route_min_duration_matrix[(end_pos, start_pos)] = (
                shortest_possible_duration
            )

        # Ensure each AGV has an initial IDLE reservation at its current position
        for _agv in self.shop_floor_map.vehicles:  # ToDo: Add to shop_floor_map
            occ = self.shop_floor_map.get_reservation(_agv.position)
            if occ is None:
                self.shop_floor_map.register_reservation(
                    traj=_agv.position, agv_id=_agv.id, kind=State.IDLE
                )

        self._agv_order_occupation: dict[str, TransportOrder] = {}
        self.planned_orders_debug = []

        # ToDo: How to handle speed?

    def add_order(self, transport_order: TransportOrder):
        """Add order to queue"""
        self._transport_orders_requested.setdefault(
            transport_order.available_from, []
        ).append(transport_order)

        # ensure sequence - required by _activate_new_orders
        self._transport_orders_requested = dict(
            sorted(self._transport_orders_requested.items())
        )

    def execute_order(self, transport_order: TransportOrder, current_time):
        order_started = self._check_order_started(transport_order)
        print(
            f"Add order ID {transport_order.id} already start {transport_order.available_from} {order_started}, "
            f"{self.current_time}"
        )
        # if order_started:
        #     self._transport_orders_in_progress.append(transport_order)
        #     self._transport_orders_in_progress = sorted(self._transport_orders_in_progress,
        #                                                 key=lambda o: o.available_from)
        #     self._agv_order_occupation[transport_order.agv.id] = transport_order
        #
        #     self.schedule_order(transport_order)
        # else:
        #     raise Exception(f"Something went wrong {transport_order.available_from} {self.current_time}")
        self._transport_orders_in_progress.append(transport_order)
        self._transport_orders_in_progress = sorted(
            self._transport_orders_in_progress, key=lambda o: o.available_from
        )
        self._agv_order_occupation[transport_order.agv.id] = transport_order

        self.schedule_order(transport_order)

        self.current_time = current_time
        self.planned_orders_debug.append(transport_order)  # ToDo: Debug

        return transport_order.trajectory[0].step_time, transport_order.trajectory[
            -1
        ].step_time

    def check_delay(self, transport_order: TransportOrder, current_time):
        transport_order

        return current_time

    def _check_order_started(self, transport_order):
        if transport_order.available_from <= self.current_time:
            return True
        else:
            return False

    def _finish_order(self, transport_order: TransportOrder):
        print(f"Finish order ID {transport_order.id}")
        if self._agv_order_occupation[transport_order.agv.id].id != transport_order.id:
            raise Exception(
                transport_order.id,
                self._agv_order_occupation[transport_order.agv.id].id,
            )

        del self._agv_order_occupation[transport_order.agv.id]

        self._transport_orders_in_progress.remove(transport_order)
        self._transport_orders_finished.append(transport_order)

    def _activate_new_order(self, orders_queue, up_to_time: datetime):

        if not self._transport_orders_requested:
            return orders_queue

        # release orders
        released = False
        release_time = None
        for release_time, orders in self._transport_orders_requested.items():
            if release_time < up_to_time:
                break  # assumption sorted - ensured in add_order

            self._ready_to_release.extend(orders)
            released = True
            break

        if released:
            del self._transport_orders_requested[release_time]

        # check the availability of AGVs
        for possible_new_order in self._ready_to_release:
            # check also if the AGV of the new order is available
            if possible_new_order.agv.id in self._agv_order_occupation:
                continue

            print(f"Release order ID {possible_new_order.id}")
            self._agv_order_occupation[possible_new_order.agv.id] = possible_new_order
            self._transport_orders_in_progress.append(possible_new_order)
            orders_queue.append(possible_new_order)

        return orders_queue

    def schedule_until(self, new_current_time):
        """
        Schedule the orders until time_stamp

        Args:
            new_current_time: the new current time that has to be reached by scheduling the AGVs based on their orders.
        """
        print("Schedule until: ", new_current_time)
        orders_queue = deque(
            sorted(self._transport_orders_in_progress, key=lambda o: o.available_from)
        )

        orders_queue = self._activate_new_order(orders_queue, self.current_time)
        orders_current_time = {
            order.id: copy(self.current_time) for order in orders_queue
        }

        first_round = True
        round_ = 1
        if not orders_queue:
            orders_queue = self._activate_new_order(
                orders_queue, new_current_time
            )  # add all orders

        # Sequentially plan all orders until the (new) current time is reached
        while orders_queue:  # go through all orders
            round_ += 1

            if not first_round:
                orders_queue = self._activate_new_order(
                    orders_queue, new_current_time
                )  # add all orders

            first_round = False

            order: TransportOrder = orders_queue.popleft()
            print(
                f"Scheduling round {round_} "
                f"Order {order.id} {order.agv.id}: {order.source_trajectory} - {order.target_trajectory}"
            )
            orders_current_time[order.id] += timedelta(
                seconds=1
            )  # update the time of the order

            _, orders_queue = self.schedule_order(order, orders_queue)

        self.current_time = new_current_time

    def schedule_order(self, order: TransportOrder, orders_queue=None):
        # Abort order after exceeding retry limit
        # ToDo: maybe required later
        # if retry_counter[order.id] > max_retries_per_order:
        #     print(f"Skipping order {order.id} after {max_retries_per_order} failed attempts.")
        #     order.success = False
        #     continue

        agv = order.agv

        # ------------------------------------------------------
        # Step 1: Reposition the AGV to the order's source cell
        # ------------------------------------------------------
        src_i, src_j = self.shop_floor_map.get_cell_index(
            order.source_trajectory.x, order.source_trajectory.y
        )
        cur_i, cur_j = self.shop_floor_map.get_cell_index(
            agv.position.x, agv.position.y
        )

        # Only reposition if AGV is not already at the source
        if (cur_i, cur_j) != (src_i, src_j):
            print("Reposition", (cur_i, cur_j), (src_i, src_j))

            ok, time_out = plan_and_commit_leg(
                self.shop_floor_map,
                agv,
                self.sim_parameter,
                goal_i=src_i,
                goal_j=src_j,
                earliest_t=agv.available_at,
            )

            if not ok or time_out:
                print(f"Repositioning failed for AGV {agv.id} for order {order.id}")
                import os
                from datetime import datetime

                def write_timestamp(filepath: str = "timestamps.txt"):
                    with open(filepath, "a") as f:
                        f.write(
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            + " REPOSITION failed",
                            "\n",
                        )

                write_timestamp()

                print(
                    order.available_from,
                    order.source_trajectory,
                    order.target_trajectory,
                    agv.id,
                )
                validate(
                    self.shop_floor_map,
                    self.planned_orders_debug[
                        : -min(5, len(self.planned_orders_debug))
                    ],
                )

                order.start_time += timedelta(10)
                order.skips += timedelta(1)
                if orders_queue is not None:
                    orders_queue.append(order)
                return False, orders_queue

        # ------------------------------------------------------
        # Step 2: Wait if the AGV arrives before the start time
        # ------------------------------------------------------
        if agv.position.step_time < order.start_time:
            # Wait until just before the order starts to avoid target-cell preoccupation
            append_wait(self.shop_floor_map, agv, until_t=order.start_time)

        # ------------------------------------------------------
        # Step 3: Plan and commit the main transport route
        # ------------------------------------------------------
        route = order.source_trajectory.tuple()[:2], order.target_trajectory.tuple()[:2]
        if route in self.route_min_duration_matrix:
            minimal_time = self.route_min_duration_matrix[route]
        else:
            minimal_time = timedelta(
                seconds=1
            )  # origin or destination is no station ..
        traj, dur = plan_route(
            agv=agv,
            order=order,
            shop_floor=self.shop_floor_map,
            sim_params=self.sim_parameter,
            minimal_time=minimal_time,
        )

        if not traj:
            print(f"Planning failed for order {order.id} with AGV {agv.id}, requeue.")
            import os
            from datetime import datetime

            def write_timestamp(filepath: str = "timestamps.txt"):
                with open(filepath, "a") as f:
                    f.write(
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        + " Planning failed \n"
                    )

            write_timestamp()

            print(
                order.available_from,
                order.source_trajectory,
                order.target_trajectory,
                agv.id,
            )
            validate(
                self.shop_floor_map,
                self.planned_orders_debug[: -min(5, len(self.planned_orders_debug))],
            )

            order.start_time += timedelta(10)
            order.skips += timedelta(1)
            if orders_queue is not None:
                orders_queue.append(order)
            return False, orders_queue

        # ------------------------------------------------------
        # Step 4: Commit trajectory and update all records
        # ------------------------------------------------------
        if not hasattr(agv, "trajectory") or agv.trajectory is None:
            agv.trajectory = []

        # Append route and remove duplicates
        agv.trajectory.extend(traj)
        agv.trajectory = clean_duplicate_trajectory(agv.trajectory)

        # Register route in the reservation and occupation tables
        for p in traj:
            self.shop_floor_map.register_reservation(
                traj=p, agv_id=agv.id, kind=State.TRANSPORT
            )
            self.shop_floor_map.register_occupation(p, agv.id)

        # Update order metadata
        order.trajectory = traj
        order.planned_duration = dur
        order.delay = order.start_time - order.available_from
        order.finished_at = order.start_time + dur
        order.success = True

        # Update AGV metadata
        agv.position = traj[-1]
        agv.current_order = order.id
        agv.available_at = traj[-1].step_time + self.sim_parameter.unload_time

        # Mark order as successfully planned
        order.success = True
        self._finish_order(order)
        # print("Finish order", order.id)

        return True, orders_queue

    def print_conclusions(self):
        validate(self.shop_floor_map, self.planned_orders_debug)


def schedule_orders(
    orders: list[TransportOrder],
    agv_list: list[AGV],
    shop_floor: ShopFloorMap,
    sim_parameter: SimulationParameters,
) -> list[TransportOrder]:
    """
    Main sequential scheduler.
    Plans and commits routes for all transport orders using the ShopFloorMap API.
    The process includes:
      - Repositioning from current AGV position to order source.
      - Waiting (if AGV arrives early).
      - Main transport route planning from source to destination.

    Each step uses reservation and occupation tables to ensure conflict-free movement.
    :param orders: List of TransportOrder objects to be executed.
    :param agv_list: List of AGV instances operating on the shop floor.
    :param shop_floor: ShopFloorMap representing the environment.
    :param sim_parameter: SimulationParameters defining simulation and timing constraints.
    :return: List of successfully scheduled TransportOrder objects.
    """

    # Ensure each AGV has an initial IDLE reservation at its current position
    for _agv in agv_list:
        occ = shop_floor.get_reservation(_agv.position)
        if occ is None:
            shop_floor.register_reservation(
                traj=_agv.position, agv_id=_agv.id, kind=State.IDLE
            )

    # Prepare the order queue and retry logic
    scheduled: list[TransportOrder] = []
    queue = deque(sorted(orders, key=lambda o: o.available_from))
    retry_counter = defaultdict(int)
    max_retries_per_order = 15

    # Sequentially plan all orders
    while queue:
        order = queue.popleft()
        retry_counter[order.id] += 1

        # Abort order after exceeding retry limit
        if retry_counter[order.id] > max_retries_per_order:
            print(
                f"Skipping order {order.id} after {max_retries_per_order} failed attempts."
            )
            order.success = False
            continue

        # Find a free AGV available at or before the order's start time
        agv = next((a for a in agv_list if a.available_at <= order.start_time), None)
        if agv is None:
            # No available AGV → postpone and requeue
            order.start_time += 10
            order.skips += 1
            queue.append(order)
            continue

        # ------------------------------------------------------
        # Step 1: Reposition the AGV to the order's source cell
        # ------------------------------------------------------
        src_i, src_j = shop_floor.get_cell_index(
            order.source_trajectory.x, order.source_trajectory.y
        )
        cur_i, cur_j = shop_floor.get_cell_index(agv.position.x, agv.position.y)

        # Only reposition if AGV is not already at the source
        if (cur_i, cur_j) != (src_i, src_j):
            ok, time_out = plan_and_commit_leg(
                shop_floor,
                agv,
                sim_parameter,
                goal_i=src_i,
                goal_j=src_j,
                earliest_t=agv.available_at,
            )
            if not ok:
                print(f"Repositioning failed for AGV {agv.id} for order {order.id}")
                order.start_time += 10
                order.skips += 1
                queue.append(order)
                continue

        # ------------------------------------------------------
        # Step 2: Wait if the AGV arrives before the start time
        # ------------------------------------------------------
        if agv.position.step_time < order.start_time:
            # Wait until just before the order starts to avoid target-cell preoccupation
            append_wait(shop_floor, agv, until_t=order.start_time)

        # ------------------------------------------------------
        # Step 3: Plan and commit the main transport route
        # ------------------------------------------------------
        traj, dur = plan_route(
            agv=agv,
            order=order,
            shop_floor=shop_floor,
            sim_params=sim_parameter,
            minimal_time=0,
        )
        if not traj:
            print(f"Planning failed for order {order.id} with AGV {agv.id}, requeue.")
            order.start_time += 10
            order.skips += 1
            queue.append(order)
            continue

        # ------------------------------------------------------
        # Step 4: Commit trajectory and update all records
        # ------------------------------------------------------
        if not hasattr(agv, "trajectory") or agv.trajectory is None:
            agv.trajectory = []

        # Append route and remove duplicates
        agv.trajectory.extend(traj)
        agv.trajectory = clean_duplicate_trajectory(agv.trajectory)

        # Register route in the reservation and occupation tables
        for p in traj:
            shop_floor.register_reservation(traj=p, agv_id=agv.id, kind=State.TRANSPORT)
            shop_floor.register_occupation(p, agv.id)

        # Update order metadata
        order.trajectory = traj
        order.planned_duration = dur
        order.delay = order.start_time - order.available_from
        order.finished_at = order.start_time + dur
        order.success = True

        # Update AGV metadata
        agv.position = traj[-1]
        agv.current_order = order.id
        agv.available_at = traj[-1].step_time + sim_parameter.unload_time

        # Mark order as successfully planned
        order.success = True
        scheduled.append(order)

    return scheduled


def try_schedule_single_order(
    order: TransportOrder,
    agv_list: list[AGV],
    shop_floor: ShopFloorMap,
    sim_parameter: SimulationParameters,
) -> bool:
    """
    Single-order scheduling core.
    Plans and commits a route for a single transport order using the ShopFloorMap API.
    The process includes:
      - Repositioning from current AGV position to order source.
      - Waiting (if the AGV arrives early at the source).
      - Main transport route planning from source to destination.

    This function does not perform any retry or requeue logic. It represents the
    single-shot semantics of the main scheduler for exactly one order.

    Each step uses reservation and occupation tables to ensure conflict-free movement.
    :param order: TransportOrder object to be executed.
    :param agv_list: List of AGV instances operating on the shop floor.
    :param shop_floor: ShopFloorMap representing the environment.
    :param sim_parameter: SimulationParameters defining simulation and timing constraints.
    :return: True if the order was successfully scheduled and committed, False otherwise.
    """

    # Ensure each AGV has an initial IDLE reservation at its current position
    # (idempotent: only creates reservations if none exist at the current position)
    for _agv in agv_list:
        occ = shop_floor.get_reservation(_agv.position)
        if occ is None:
            shop_floor.register_reservation(
                traj=_agv.position, agv_id=_agv.id, kind=State.IDLE
            )

    # ------------------------------------------------------
    # Step 0: Find a free AGV available at or before start
    # ------------------------------------------------------
    agv = next((a for a in agv_list if a.available_at <= order.start_time), None)
    if agv is None:
        # No AGV can take this order at the requested start time
        return False

    # ------------------------------------------------------
    # Step 1: Reposition the AGV to the order's source cell
    # ------------------------------------------------------
    src_i, src_j = shop_floor.get_cell_index(
        order.source_trajectory.x, order.source_trajectory.y
    )
    cur_i, cur_j = shop_floor.get_cell_index(agv.position.x, agv.position.y)

    # Only reposition if AGV is not already at the source
    if (cur_i, cur_j) != (src_i, src_j):
        ok, time_out = plan_and_commit_leg(
            shop_floor=shop_floor,
            agv=agv,
            sim_params=sim_parameter,
            goal_i=src_i,
            goal_j=src_j,
            earliest_t=agv.available_at,
        )
        if not ok:
            # Repositioning not feasible under current constraints
            return False

    # ------------------------------------------------------
    # Step 2: Wait if the AGV arrives before the start time
    # ------------------------------------------------------
    if agv.position.step_time < order.start_time:
        # Wait until just before the order starts to avoid target-cell preoccupation
        append_wait(shop_floor=shop_floor, agv=agv, until_t=order.start_time)

    # ------------------------------------------------------
    # Step 3: Plan the main transport route (no commit yet)
    # ------------------------------------------------------
    traj, dur = plan_route(
        agv=agv, order=order, shop_floor=shop_floor, sim_params=sim_parameter
    )
    if not traj:
        # Main route is not feasible at the moment
        return False

    # ------------------------------------------------------
    # Step 4: Commit trajectory and update all records
    # ------------------------------------------------------
    if not hasattr(agv, "trajectory") or agv.trajectory is None:
        agv.trajectory = []

    # Append route and remove duplicates
    agv.trajectory.extend(traj)
    agv.trajectory = clean_duplicate_trajectory(agv.trajectory)

    # Register route in the reservation and occupation tables
    for p in traj:
        shop_floor.register_reservation(traj=p, agv_id=agv.id, kind=State.TRANSPORT)
        shop_floor.register_occupation(p, agv.id)

    # Update order metadata
    order.trajectory = traj
    order.planned_duration = dur
    order.delay = order.start_time - order.available_from
    order.finished_at = order.start_time + dur
    order.success = True

    # Update AGV metadata
    agv.position = traj[-1]
    agv.current_order = order.id
    agv.available_at = traj[-1].step_time + sim_parameter.unload_time

    # Mark order as successfully planned
    order.success = True

    return True


def validate(shop_floor, planned_orders):
    """Main function"""

    # Check trajectories
    cons = check_trajectory_consistency(shop_floor.vehicles)
    seg_hits = check_segment_obstacle_intersections(
        shop_floor.obstacles, shop_floor.vehicles
    )
    print(f"Consistency violations: {cons} | Obstacle segment hits: {seg_hits}")
    ok = check_trajectory_reservations_consistency(shop_floor=shop_floor)
    print(f"\nReservation Table Consistency: {'OK' if ok else 'INCONSISTENT'}")

    delays = [order.delay.seconds for order in planned_orders]
    sum_delay = sum(delays)
    avg_delay = sum_delay / len(planned_orders) if planned_orders else 0
    max_delay = max((delays), default=0)

    print(
        f"\nDelay Metrics for the run:\n"
        f"   Max: {max_delay},\n"
        f"   Total: {sum_delay},\n"
        f"   Average: {avg_delay:.2f}\n"
    )

    # Calculate and save heatmaps
    occ, wait, swap = compute_heatmaps(
        shop_floor, shop_floor.vehicles, max_time=shop_floor.sim_parameter.max_time
    )
    save_heatmaps(occ, wait, swap, out_dir="artifacts", scenario="scenario.name")
    print("Heatmaps saved at ./artifacts/")
    heatmaps = {
        "occupancy": occ,
        "wait": wait,
        "edgeswap": swap,
    }
    validate_agv_metrics(
        agv_list=shop_floor.vehicles,
        shop_floor=shop_floor,
        heatmaps=heatmaps,
        conflict_log=shop_floor.conflict_log,
    )

    # Generate KPIs
    order_completion_stats(planned_orders)
    summarize_skipped_orders(planned_orders)
    agv_utilization(shop_floor.vehicles)
    print_hot_cells(shop_floor=shop_floor, top_n=10)

    # print(shop_floor.cell_lookup)
    # print(shop_floor.vehicles)

    # Plot Trajectories
    plot_topdown_paths(
        agv_list=shop_floor.vehicles,
        scenario_name="scenario.name",
        obstacles=shop_floor.obstacles + shop_floor.zones,
    )
    plot_agv_trajectories(
        agv_list=shop_floor.vehicles, obstacles=shop_floor.obstacles + shop_floor.zones
    )
