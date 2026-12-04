from evaluation import *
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
            agv=None,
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
                agv=None,
            )
        )
    return orders


# ------------------------------------------------------
# ---------------- Validation Scenarios ----------------
# ------------------------------------------------------


@dataclass
class ScenarioBuild:
    agv_list: list
    zones: list
    obstacles: list
    sim_params: "SimulationParameters"
    orders: list


class ScenarioS1:
    """Open layout, low density. Baseline."""

    name = "S1_open_low_density"
    seed = 101

    def build(self) -> tuple[ScenarioBuild, ShopFloorMap]:
        random.seed(self.seed)

        agv_list = [
            AGV(id=1, agv_speed=1.0, available_at=0, position=TrajectoryPoint(0, 0, 0)),
            AGV(id=2, agv_speed=1.0, available_at=0, position=TrajectoryPoint(1, 1, 0)),
        ]

        zones = [
            Zone(id="A", bounds=(0, 1, 0, 1)),
            Zone(id="B", bounds=(4, 5, 0, 1)),
            Zone(id="C", bounds=(0, 1, 4, 5)),
            Zone(id="D", bounds=(4, 5, 4, 5)),
        ]

        # kleine Hindernisse
        obstacles = [
            Zone(id="O1", bounds=(2, 3, 2, 3)),
            Zone(id="O2", bounds=(7, 9, 5, 7)),
        ]

        sim = SimulationParameters(
            load_time=1, unload_time=1, max_time=200, cell_size=1.0
        )

        shop_floor = ShopFloorMap(
            zones=zones,
            vehicles=agv_list,
            obstacles=obstacles,
            sim_parameter=sim,
            map_size=(9, 9),
        )
        for a in agv_list:
            if shop_floor.get_occupation(a.position) is None:
                shop_floor.register_occupation(a.position, a.id)

        # zufällig, aber moderat
        orders = generate_random_orders(
            n=20,
            cells=shop_floor.cell_lookup,
            map_size=shop_floor.map_size,
            max_start_time=sim.max_time - 10,
        )
        return ScenarioBuild(agv_list, zones, obstacles, sim, orders), shop_floor


class ScenarioS2:
    """Corridor with bottleneck (1-cell gap). Forces competing routes (left-right axis)."""

    name = "S2_corridor_competition"
    seed = 202

    def build(self) -> tuple[ScenarioBuild, ShopFloorMap]:
        random.seed(self.seed)

        agv_list = [
            AGV(id=1, agv_speed=1.0, available_at=0, position=TrajectoryPoint(0, 0, 0)),
            AGV(id=2, agv_speed=1.0, available_at=0, position=TrajectoryPoint(1, 1, 0)),
            AGV(id=3, agv_speed=1.0, available_at=0, position=TrajectoryPoint(7, 5, 0)),
            AGV(id=4, agv_speed=1.0, available_at=0, position=TrajectoryPoint(8, 4, 0)),
        ]

        # Zonen links/rechts, zwingen Ost-West-Verkehr durch die Mitte
        zones = [
            Zone(id="L1", bounds=(0, 1, 1, 2)),  # linke Seite
            Zone(id="L2", bounds=(0, 1, 4, 5)),
            Zone(id="R1", bounds=(7, 8, 1, 2)),  # rechte Seite eine Spalte weiter links
            Zone(id="R2", bounds=(7, 8, 4, 5)),
        ]

        # Vertikale Wand bei x in [4,5], mit 1-Zellen-Gap bei y=3
        obstacles = [
            Zone(id="W1", bounds=(3, 4, 0, 2)),
            Zone(id="W2", bounds=(3, 4, 4, 7)),  # 1-Zellen-Gap bei y=3..4 bleibt
        ]

        sim = SimulationParameters(
            load_time=1, unload_time=1, max_time=200, cell_size=1.0
        )

        shop_floor = ShopFloorMap(
            zones=zones,
            vehicles=agv_list,
            obstacles=obstacles,
            sim_parameter=sim,
            map_size=(7, 7),
        )
        for a in agv_list:
            if shop_floor.get_occupation(a.position) is None:
                shop_floor.register_occupation(a.position, a.id)

        # Konkurrenz erzwingen: Quellen links, Ziele rechts und umgekehrt
        # Cross-Traffic durch 1-Zellen-Gap (Wand bei i=4/5 → gap_col=4)
        orders = make_orders_competition(
            shop_floor, n=40, bias=0.75, gap_col=4, jitter=2, seed=self.seed
        )

        return ScenarioBuild(agv_list, zones, obstacles, sim, orders), shop_floor


class ScenarioS3:
    """Debounce cases: Blocking AGV near station, many approaches to the same station."""

    name = "S3_debounce_station"
    seed = 303

    def build(self) -> tuple[ScenarioBuild, ShopFloorMap]:
        random.seed(self.seed)

        agv_list = [
            AGV(id=1, agv_speed=1.0, available_at=0, position=TrajectoryPoint(0, 0, 0)),
            AGV(id=2, agv_speed=1.0, available_at=0, position=TrajectoryPoint(1, 1, 0)),
            AGV(id=3, agv_speed=1.0, available_at=0, position=TrajectoryPoint(7, 6, 0)),
            AGV(
                id=4, agv_speed=1.0, available_at=0, position=TrajectoryPoint(4, 3, 0)
            ),  # Blocker vor Station S
        ]

        # Eine „Station“ S mit engem Vorfeld, plus Anfahrzonen
        zones = [
            Zone(id="S", bounds=(4, 5, 3, 4)),  # Station-Zelle bei (4,3)
            Zone(id="A1", bounds=(0, 1, 0, 1)),
            Zone(id="A2", bounds=(0, 1, 5, 6)),
            Zone(id="B1", bounds=(8, 9, 0, 1)),
            Zone(id="B2", bounds=(8, 9, 5, 6)),
        ]

        # Engstellen vor S: nur zwei valide Anfahrten; verhindert Diagonale durch Ecken
        obstacles = [
            Zone(id="O1", bounds=(2, 3, 1, 2)),
            Zone(id="O2", bounds=(5, 6, 2, 3)),
            Zone(id="O3", bounds=(3, 4, 4, 5)),
            Zone(id="O4", bounds=(5, 6, 6, 8)),
        ]

        sim = SimulationParameters(
            load_time=1, unload_time=1, max_time=300, cell_size=1.0
        )  #

        shop_floor = ShopFloorMap(
            zones=zones,
            vehicles=agv_list,
            obstacles=obstacles,
            sim_parameter=sim,
            map_size=(7, 7),
        )
        for a in agv_list:
            if shop_floor.get_occupation(a.position) is None:
                shop_floor.register_occupation(a.position, a.id)

        # Viele Fahrten zur Station S → Debounce-Trigger
        rnd = random.Random(self.seed)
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
                        target_trajectory=TrajectoryPoint(
                            S_xy[0], S_xy[1], start_t + 5
                        ),
                        start_time=start_t,
                        available_from=start_t,
                        agv=None,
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
                        agv=None,
                    )
                )
            return ls

        orders = []
        orders += to_station(16, start_t0=0)
        orders += from_station(6, start_t0=5)

        return ScenarioBuild(agv_list, zones, obstacles, sim, orders), shop_floor


# ------------------------------------------------------
# ------------ Core Function of Validation -------------
# ------------------------------------------------------


def main():
    """Main function"""

    # --- Select scenario ---
    scenario = ScenarioS1()
    # scenario = ScenarioS2()
    # scenario = ScenarioS3()
    print(f"Running {scenario.name}")

    build, shop_floor = scenario.build()

    planned = schedule_orders(
        agv_list=build.agv_list,
        shop_floor=shop_floor,
        orders=build.orders,
        sim_parameter=build.sim_params,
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
