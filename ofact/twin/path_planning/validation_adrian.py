from evaluation import *
from ofact.twin.state_model.entities import PhysicalBody
from scheduler import *
from dataclasses import dataclass


# ------------------------------------------------------
# --------------- Order Helper Functions ---------------
# ------------------------------------------------------


def _free_cells(shop_floor):
    return [
        (i, j)
        for (i, j), cell in shop_floor.cell_lookup.items()
        if not cell.is_obstacle
    ]


def _center(shop_floor, i, j):
    x, y = shop_floor.get_cell_center(i, j)
    return float(x), float(y)


def generate_random_orders(
    n: int,
    max_start_time: int,
    map_size: tuple[int, int],
    cells: dict[tuple[int, int], Cell],
) -> list[TransportOrder]:
    """
    Generates n random TransportOrders.
    :param n: Number of orders to generate
    :param map_size: (width, height) of the grid
    :param max_start_time: Maximum availability time
    :param cells: Set of (x,y) tuples that are blocked
    :return: A list of TransportOrder objects
    """
    width, height = map_size
    orders: list[TransportOrder] = []

    # Get a list of obstacle-free cells on the shop floor
    free_cells = [
        (x, y)
        for x in range(width)
        for y in range(height)
        if not cells[(x, y)].is_obstacle
    ]

    if len(free_cells) < 2:
        raise ValueError("Not enough free cells.")

    for i in range(n):
        # Choose two different cells
        sx, sy = random.choice(free_cells)
        tx, ty = random.choice(free_cells)
        while (tx, ty) == (sx, sy):
            tx, ty = random.choice(free_cells)

        # Start time for the TransportOrder
        t0 = random.randint(0, max_start_time)

        # Use the Manhattan-Distanz an estimate of the travel time
        travel_time = abs(sx - tx) + abs(sy - ty)
        t1 = t0 + travel_time

        # Construct the trajectories
        source_pt = TrajectoryPoint(x=sx, y=sy, step_time=t0)
        target_pt = TrajectoryPoint(x=tx, y=ty, step_time=t1)

        # Construct the final Order
        order = TransportOrder(
            id=f"T{i + 1}",
            source_trajectory=source_pt,
            target_trajectory=target_pt,
            available_from=t0,
            start_time=t0,
        )

        orders.append(order)

    # print(f"Generated {len(orders)} orders: {orders}")
    return orders


def make_orders_competition(shop_floor, n, bias=0.7, gap_col=4, jitter=2, seed=202):
    """
    Creates orders with high cross-traffic probability through the bottleneck:
    - Source left (i ≤ gap_col-1) → Destination right (i >= gap_col+1) with p=bias
    - or vice versa. The rest is random.
    """
    rnd = random.Random(seed)
    free = _free_cells(shop_floor)
    left = [(i, j) for (i, j) in free if i <= gap_col - 1]
    right = [(i, j) for (i, j) in free if i >= gap_col + 1]
    allc = free

    orders = []
    t = 0
    for k in range(n):
        cross = rnd.random() < bias
        if cross and left and right:
            if rnd.random() < 0.5:
                si, sj = rnd.choice(left)
                di, dj = rnd.choice(right)
            else:
                si, sj = rnd.choice(right)
                di, dj = rnd.choice(left)
        else:
            si, sj = rnd.choice(allc)
            di, dj = rnd.choice(allc)
            while (di, dj) == (si, sj):
                di, dj = rnd.choice(allc)

        sx, sy = _center(shop_floor, si, sj)
        dx, dy = _center(shop_floor, di, dj)
        start_t = t
        t += rnd.randint(1, jitter)
        orders.append(
            TransportOrder(
                id=f"T{k + 1}",
                source_trajectory=TrajectoryPoint(sx, sy, start_t),
                target_trajectory=TrajectoryPoint(dx, dy, start_t + 5),
                start_time=start_t,
                available_from=start_t,
            )
        )
    return orders


def build_shop_floor(state_model):

    active_moving_resources = state_model.get_active_moving_resources()
    stationary_resources = state_model.get_stationary_resources()
    plant = state_model.get_plant()
    corners = plant.corners

    agv_list = [
        AGV(
            id=str(active_moving_resource.identification)
            + "_"
            + active_moving_resource.name,
            agv_speed=active_moving_resource.speed,
            available_at=0,  # ToDo: when the resource is available?
            position=TrajectoryPoint(0, 0, 0),
        )  # ToDo: What is meant with one TrajectoryPoint?
        for active_moving_resource in active_moving_resources
    ]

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
    zones = [
        Zone(
            id=str(stationary_resource.identification) + "_" + stationary_resource.name,
            bounds=get_floor_area(stationary_resource.physical_body),
        )
        for stationary_resource in stationary_resources
    ]

    # obstacles
    obstacles = []

    map_size = (corners[1][0] - corners[0][0], corners[2][1] - corners[1][1])

    sim_params = SimulationParameters(
        load_time=1, unload_time=1, max_time=300, cell_size=1.0
    )

    shop_floor = ShopFloorMap(
        zones=zones,
        vehicles=agv_list,
        obstacles=obstacles,
        sim_parameter=sim_params,
        map_size=map_size,
    )  # ToDo: update required for the positions of the active moving resources
    for a in agv_list:
        if shop_floor.get_occupation(a.position) is None:
            shop_floor.register_occupation(a.position, a.id)

    return shop_floor, sim_params


def build_order_backlog(shop_floor):
    seed = 303
    # ToDo: next
    # Viele Fahrten zur Station S → Debounce-Trigger
    rnd = random.Random(seed)
    free = _free_cells(shop_floor)
    S_i0, S_j0 = shop_floor.get_cell_index(
        *_center(shop_floor, *shop_floor.get_cell_index(4.5, 3.5))
    )
    S_cell = (S_i0, S_j0)
    S_xy = _center(shop_floor, *S_cell)

    def to_station(n, start_t0):
        t = start_t0
        ls = []
        for k in range(n):
            si, sj = rnd.choice(free)
            while (si, sj) == S_cell:
                si, sj = rnd.choice(free)
            sx, sy = _center(shop_floor, si, sj)
            start_t = t
            t += rnd.randint(1, 2)
            ls.append(
                TransportOrder(
                    id=f"TS_{k + 1}_{start_t}",
                    source_trajectory=TrajectoryPoint(sx, sy, start_t),
                    target_trajectory=TrajectoryPoint(S_xy[0], S_xy[1], start_t + 5),
                    start_time=start_t,
                    available_from=start_t,
                )
            )
        return ls

    def from_station(n, start_t0):
        t = start_t0
        ls = []
        for k in range(n):
            di, dj = rnd.choice(free)
            while (di, dj) == S_cell:
                di, dj = rnd.choice(free)
            dx, dy = _center(shop_floor, di, dj)
            start_t = t
            t += rnd.randint(1, 3)
            ls.append(
                TransportOrder(
                    id=f"FS_{k + 1}_{start_t}",
                    source_trajectory=TrajectoryPoint(S_xy[0], S_xy[1], start_t),
                    target_trajectory=TrajectoryPoint(dx, dy, start_t + 5),
                    start_time=start_t,
                    available_from=start_t,
                )
            )
        return ls

    orders = []
    orders += to_station(16, start_t0=0)
    orders += from_station(6, start_t0=5)

    return orders


# ------------------------------------------------------
# ------------ Core Function of Validation -------------
# ------------------------------------------------------


def main(state_model):
    """Main function"""

    # --- Select scenario ---
    # scenario = ScenarioS1()
    # scenario = ScenarioS2()
    # scenario = ScenarioS3()
    # print(f"Running {scenario.name}")

    shop_floor, sim_params = build_shop_floor(state_model)
    orders = build_order_backlog(shop_floor)

    planned = schedule_orders(
        agv_list=shop_floor.vehicles,
        shop_floor=shop_floor,
        orders=orders,
        sim_parameter=sim_params,
    )

    # Check trajectories
    cons = check_trajectory_consistency(shop_floor.vehicles)
    seg_hits = check_segment_obstacle_intersections(
        shop_floor.obstacles, shop_floor.vehicles
    )
    print(f"Consistency violations: {cons} | Obstacle segment hits: {seg_hits}")
    ok = check_trajectory_reservations_consistency(shop_floor=shop_floor)
    print(f"\nReservation Table Consistency: {'OK' if ok else 'INCONSISTENT'}")

    sum_delay = sum(order.delay for order in planned)
    avg_delay = sum_delay / len(planned) if planned else 0
    max_delay = max((order.delay for order in planned), default=0)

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
    save_heatmaps(occ, wait, swap, out_dir="artifacts", scenario=scenario.name)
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
    order_completion_stats(planned)
    summarize_skipped_orders(planned)
    agv_utilization(shop_floor.vehicles)
    print_hot_cells(shop_floor=shop_floor, top_n=10)

    # print(shop_floor.cell_lookup)
    # print(shop_floor.vehicles)

    # Plot Trajectories
    plot_topdown_paths(
        agv_list=shop_floor.vehicles,
        scenario_name=scenario.name,
        obstacles=shop_floor.obstacles,
    )
    plot_agv_trajectories(agv_list=shop_floor.vehicles, obstacles=shop_floor.obstacles)


if __name__ == "__main__":
    main()
