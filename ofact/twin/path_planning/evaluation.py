import os
import csv
import matplotlib.pyplot as plt

from ofact.twin.path_planning.classes import *
from math import sqrt
from typing import Optional
from collections import Counter
from matplotlib.patches import Rectangle


# ------------------------------------------------------
# ------------------- Helper Functions -----------------
# ------------------------------------------------------


def _seg_intersects_rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> bool:
    """
    Determine whether the line (x0, y0) → (x1, y1) intersects a rectangle.
    Implements Cohen-Sutherland for axis-parallel rectangles.

    :param x0: Start X of the line.
    :param y0: Start Y of the line.
    :param x1: Destination X of the line.
    :param y1: Destination Y of the route.
    :param rx0: Min-X of the rectangle.
    :param ry0: Min-Y of the rectangle.
    :param rx1: Max-X of the rectangle.
    :param ry1: Max-Y of the rectangle.
    :return: True if intersection is present, otherwise False.
    """
    INS, L, R, B, T = 0, 1, 2, 4, 8

    def out(x: float, y: float) -> int:
        code = INS
        if x < rx0:
            code |= L
        elif x > rx1:
            code |= R
        if y < ry0:
            code |= B
        elif y > ry1:
            code |= T
        return code

    c0, c1 = out(x0, y0), out(x1, y1)
    while True:
        if not (c0 | c1):
            return True  # Triviale Annahme
        if c0 & c1:
            return False  # Triviale Ablehnung
        c = c0 or c1
        if c & T:
            x = x0 + (x1 - x0) * (ry1 - y0) / (y1 - y0)
            y = ry1
        elif c & B:
            x = x0 + (x1 - x0) * (ry0 - y0) / (y1 - y0)
            y = ry0
        elif c & R:
            y = y0 + (y1 - y0) * (rx1 - x0) / (x1 - x0)
            x = rx1
        else:  # L
            y = y0 + (y1 - y0) * (rx0 - x0) / (x1 - x0)
            x = rx0
        if c == c0:
            x0, y0 = x, y
            c0 = out(x, y)
        else:
            x1, y1 = x, y
            c1 = out(x, y)


# ------------------------------------------------------
# --------------- Consistency and Validation ------------
# ------------------------------------------------------


def check_trajectory_consistency(agv_list: list[AGV]) -> int:
    """
    Check trajectory consistency per AGV.

    Rules:
      - Time consistency: Δt == 1 between consecutive points.
      - Step size: max(|Δx|, |Δy|) ≤ 1 (one grid step per tick; 0 allowed for waiting).

    :param agv_list: List of AGVs.
    :return: Number of violations found.
    """
    violations = 0

    for agv in agv_list:
        traj = getattr(agv, "trajectory", None) or []
        for k in range(1, len(traj)):
            p0, p1 = traj[k - 1], traj[k]
            dt = _get_timedelta(p1.step_time - p0.step_time)
            dx = abs(p1.x - p0.x)
            dy = abs(p1.y - p0.y)
            step = max(round(dx), round(dy))
            if dt != 1 or step > 1:
                print(
                    f"[CONSISTENCY] AGV {agv.id} idx {k - 1}->{k}: "
                    f"dt={dt}, step={step} from ({p0.x},{p0.y},{p0.step_time}) to ({p1.x},{p1.y},{p1.step_time})"
                )
                violations += 1
    if violations == 0:
        print("[CONSISTENCY] OK: all trajectories consistent in time and space.")
    return violations


def _get_timedelta(timedelta_):
    if isinstance(timedelta_, timedelta):
        return timedelta_.total_seconds()
    elif isinstance(timedelta_, int | float):
        return timedelta_


def check_segment_obstacle_intersections(
    obstacles: list[Zone], agv_list: list[AGV]
) -> int:
    """
    Check whether trajectory segments intersect obstacle rectangles.

    Input uses zone bounds (x_min, x_max, y_min, y_max) and segment rectangle test.

    :param obstacles: List of obstacle zones.
    :param agv_list: List of AGVs.
    :return: Number of intersections found.
    """
    hits = 0
    rects = [(o.bounds[0], o.bounds[2], o.bounds[1], o.bounds[3]) for o in obstacles]
    for agv in agv_list:
        traj = getattr(agv, "trajectory", None) or []
        for k in range(1, len(traj)):
            p0, p1 = traj[k - 1], traj[k]
            if p0.x == p1.x and p0.y == p1.y:
                continue  # Warten ignorieren
            for rx0, ry0, rx1, ry1 in rects:
                if _seg_intersects_rect(p0.x, p0.y, p1.x, p1.y, rx0, ry0, rx1, ry1):
                    print(
                        f"[OBST-SEG] AGV {agv.id} segment {k - 1}->{k} intersects "
                        f"({rx0},{ry0})–({rx1},{ry1}) @t {p0.step_time}->{p1.step_time}"
                    )
                    hits += 1
                    break
    if hits == 0:
        print("[OBST-SEG] OK: no obstacle intersections found.")
    return hits


def check_trajectory_reservations_consistency(shop_floor: ShopFloorMap) -> bool:
    """
    Verify that all trajectory points of the AGVs are recorded as reservations.

    Reports missing entries with (AGV_ID, x, y, t).

    :param shop_floor: ShopFloorMap with reservation tables.
    :return: True if consistent, otherwise False.
    """
    missing: list[tuple[int, tuple[float, float, int]]] = []
    total_checked = 0
    total_found = 0

    for agv in shop_floor.vehicles:
        traj = getattr(agv, "trajectory", None) or []
        for point in traj:
            total_checked += 1
            res = shop_floor.get_reservation(point)
            if res is not None and res.agv_id == agv.id:
                total_found += 1
            else:
                missing.append((agv.id, (point.x, point.y, point.step_time)))

    print("\n[CONSISTENCY] Reservation Consistency Check:")
    print(f"  Checked points: {total_checked}")
    print(f"  Correctly reserved: {total_found}")
    print(f"  Missing entries: {len(missing)}")

    if missing:
        print("  Missing reservations (AGV_ID, x, y, t):")
        for m in missing:
            print("   ", m)

    return len(missing) == 0


# ------------------------------------------------------
# -------------------- Heatmap Analysis ----------------
# ------------------------------------------------------


def _grid_size(shop_floor: ShopFloorMap) -> tuple[int, int]:
    """
    Determine grid dimensions from the cell_lookup of the ShopFloorMap.

    :param shop_floor: ShopFloorMap instance.
    :return: Tuple (I, J) of the grid size.
    """
    is_ = [i for (i, j) in shop_floor.cell_lookup.keys()]
    js_ = [j for (i, j) in shop_floor.cell_lookup.keys()]
    return max(is_) + 1, max(js_) + 1


def compute_heatmaps(
    shop_floor: ShopFloorMap, agv_list: list[AGV], max_time: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate heat maps from AGV trajectories.

    Returns:
        occ[i,j] → Occupancy frequency
        wait[i,j] → Waiting frequency (stationary steps)
        swap[i,j] → Edge swap count (A→B and B→A in the same tick)

    :param shop_floor: ShopFloorMap with cell layout.
    :param agv_list: List of AGVs.
    :param max_time: Time limit for the evaluation.
    :return: Tuple (occ, wait, swap) as int32 arrays.
    """
    I, J = _grid_size(shop_floor)
    occ = np.zeros((I, J), dtype=np.int32)
    wait = np.zeros((I, J), dtype=np.int32)
    swap = np.zeros((I, J), dtype=np.int32)

    # (1) Belegung aus Trajektorienpunkten
    for agv in agv_list:
        traj = getattr(agv, "trajectory", None) or []
        for p in traj:
            if p.step_time <= max_time:
                i, j = shop_floor.get_cell_index(p.x, p.y)
                occ[i, j] += 1

    # (2) Warten + Kantenwechsel erfassen
    steps_by_t: dict[int, list[tuple[int, tuple[int, int], tuple[int, int]]]] = {}
    for agv in agv_list:
        traj = getattr(agv, "trajectory", None) or []
        for k in range(1, len(traj)):
            p0, p1 = traj[k - 1], traj[k]
            if _get_timedelta(p1.step_time - p0.step_time) != 1:
                continue
            i0, j0 = shop_floor.get_cell_index(p0.x, p0.y)
            i1, j1 = shop_floor.get_cell_index(p1.x, p1.y)
            if (i0, j0) == (i1, j1):
                wait[i0, j0] += 1
            steps_by_t.setdefault(p0.step_time, []).append((agv.id, (i0, j0), (i1, j1)))

    # Edge-Swap-Detektion über Bewegungen im gleichen Tick
    for _, moves in steps_by_t.items():
        seen: dict[tuple[int, int], list[tuple[int, tuple[int, int]]]] = {}
        for gid, src, dst in moves:
            seen.setdefault(dst, []).append((gid, src))
        for gid, src, dst in moves:
            back = seen.get(src, [])
            # Ein Back-Move liegt vor, wenn ein anderes AGV im selben Tick von dst→src geht
            if any(src == bsrc and gid != bgid for bgid, bsrc in back):
                swap[src] += 1
                swap[dst] += 1

    return occ, wait, swap


def save_heatmaps(
    occ: np.ndarray, wait: np.ndarray, swap: np.ndarray, out_dir: str, scenario: str
) -> None:
    """
    Save heatmaps as CSV and PNG.

    :param occ: Occupancy heatmap.
    :param wait: Wait heatmap.
    :param swap: Edge swap heatmap.
    :param out_dir: Target directory.
    :param scenario: Scenario identifier (file name suffix).
    """
    os.makedirs(out_dir, exist_ok=True)

    def _save_csv(file_name: str, data: np.ndarray) -> None:
        path = os.path.join(out_dir, f"{file_name}.csv")
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows(data)

    # CSV
    _save_csv(f"heatmap_occupancy_{scenario}", occ)
    _save_csv(f"heatmap_wait_{scenario}", wait)
    _save_csv(f"heatmap_edgeswap_{scenario}", swap)

    # PNG
    for name, arr, title in [
        ("heatmap_occupancy", occ, "Occupancy Heatmap"),
        ("heatmap_wait", wait, "Wait Heatmap"),
        ("heatmap_edgeswap", swap, "Edge-Swap Heatmap"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 6), dpi=140)
        im = ax.imshow(arr.T, origin="lower", interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("i")
        ax.set_ylabel("j")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{name}_{scenario}.png"))
        plt.close(fig)


# ------------------------------------------------------
# ---------------------- Visualization -----------------
# ------------------------------------------------------


def plot_agv_trajectories(
    agv_list: list[AGV],
    obstacles: Optional[list[Zone]] = None,
    figure_size: tuple[int, int] = (12, 8),
    resolution: int = 150,
) -> None:
    """
    Draw 3D trajectories (x, y, t) of several AGVs including obstacles.

    - AGV paths: lines (colour according to AGV ID)
    - Waiting points: black markers
    - Obstacles: semi-transparent 3D blocks

    :param agv_list: List of AGVs with trajectories.
    :param obstacles: Optional obstacle list.
    :param figure_size: Size of the figure.
    :param resolution: DPI of the figure.
    """
    plt.style.use("dark_background")
    fig = plt.figure(figsize=figure_size, dpi=resolution)
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("tab10")

    min_time = min([p.step_time for agv in agv_list for p in agv.trajectory])

    color_idx = 0
    for agv in agv_list:
        traj = getattr(agv, "trajectory", [])
        if not traj:
            continue
        color = cmap(color_idx % 10)
        color_idx += 1

        xs = [p.x for p in traj]
        ys = [p.y for p in traj]
        ts = [_get_timedelta(p.step_time - min_time) for p in traj]
        wait_idx = [
            i for i in range(1, len(traj)) if xs[i] == xs[i - 1] and ys[i] == ys[i - 1]
        ]

        ax.plot(xs, ys, ts, label=f"AGV {agv.id}", color=color)
        for i in wait_idx:
            ax.scatter(
                xs[i],
                ys[i],
                ts[i],
                marker="x",
                s=30,
                color="black",
                label="wait" if i == wait_idx[0] else "",
            )

    # Blockages
    if obstacles:
        max_t = (
            max(
                (
                    _get_timedelta(p.step_time - min_time)
                    for agv in agv_list
                    for p in agv.trajectory
                ),
                default=0,
            )
            + 2
        )
        for obs in obstacles:
            x0, x1, y0, y1 = obs.bounds
            ax.bar3d(
                x0,
                y0,
                0,
                x1 - x0,
                y1 - y0,
                max_t,
                alpha=0.3,
                color="gray",
                edgecolor="black",
            )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Time")
    ax.set_title("AGV Trajectories over Time")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


def plot_topdown_paths(
    agv_list: list[AGV],
    scenario_name: str,
    obstacles: Optional[list[Zone]] = None,
    figure_size: tuple[int, int] = (8, 8),
    resolution: int = 120,
) -> None:
    """
    2D top-down plot of the AGV trajectories.

    :param agv_list: List of AGVs.
    :param scenario_name: Scenario name for title and file name.
    :param obstacles: Optional list of obstacles.
    :param figure_size: Size of the figure.
    :param resolution: DPI.
    """
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=figure_size, dpi=resolution)

    # Blockages
    if obstacles:
        for obs in obstacles:
            x0, x1, y0, y1 = obs.bounds
            ax.add_patch(
                Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    facecolor="gray",
                    edgecolor="white",
                    alpha=0.35,
                    linewidth=1.0,
                )
            )

    # AGV-Trajectories
    cmap = plt.get_cmap("tab10")
    idx = 0
    for agv in agv_list:
        traj = getattr(agv, "trajectory", None) or []
        if len(traj) < 2:
            continue
        c = cmap(idx % 10)
        idx += 1
        xs = [p.x for p in traj]
        ys = [p.y for p in traj]
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=3,
            linewidth=1.5,
            color=c,
            label=f"AGV {agv.id}",
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"Top-Down Trajectories \n{scenario_name}")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"agv_trajectories_{scenario_name}.png")


# ------------------------------------------------------
# --------------------- Statistical Reports -------------
# ------------------------------------------------------


def order_completion_stats(orders: list[TransportOrder]) -> None:
    """
    Statistical evaluation of order run times.

    :param orders: List of planned transport orders.
    """
    times = [
        _get_timedelta(getattr(o, "finished_at", None) - o.start_time)
        for o in orders
        if getattr(o, "success", False) and getattr(o, "finished_at", None)
    ]
    if times:
        print(f"\n[ORDERS] Completion time (planned orders):")
        print(f"   Max: {max(times)}")
        print(f"   Min: {min(times)}")
        print(f"   Avg: {sum(times) / len(times):.2f}")
    else:
        print("[ORDERS] No completion times available.")


def summarize_skipped_orders(orders: list[TransportOrder]) -> None:
    """
    Summarise skipped or failed orders.

    :param orders: Order list.
    """
    skipped = [o for o in orders if not getattr(o, "success", True)]
    print(f"\n[ORDERS] Skipped: {len(skipped)} / {len(orders)}")
    if skipped:
        print("Skipped Order IDs:", [o.id for o in skipped])


def agv_utilization(agv_list: list[AGV]) -> None:
    """
    Output active periods per AGV.

    :param agv_list: List of AGVs.
    """
    for agv in agv_list:
        traj = getattr(agv, "trajectory", [])
        if traj:
            start_t = traj[0].step_time
            end_t = traj[-1].step_time
            print(
                f"[AGV {agv.id}] active from t={start_t} to t={end_t} ({_get_timedelta(end_t - start_t) + 1} ticks)"
            )
        else:
            print(f"[AGV {agv.id}] idle / no trajectory.")


def print_hot_cells(shop_floor: ShopFloorMap, top_n: int = 5) -> None:
    """
    Shows the most frequently used cells in the grid.

    :param shop_floor: ShopFloorMap instance.
    :param top_n: Number of top cells to be output.
    """
    cell_counter = Counter()

    for agv in shop_floor.vehicles:
        traj = getattr(agv, "trajectory", None) or []
        for p in traj:
            if p.step_time <= shop_floor.sim_parameter.max_time:
                i, j = shop_floor.get_cell_index(p.x, p.y)
                cell_counter[(i, j)] += 1

    top = cell_counter.most_common(top_n)
    print(f"\n[CELLS] Top {top_n} most occupied cells:")
    for (i, j), count in top:
        print(f"  Cell ({i},{j}) → {count}x occupied")


def validate_agv_metrics(
    agv_list: list[AGV],
    shop_floor: ShopFloorMap,
    heatmaps: Optional[dict[str, np.ndarray]] = None,
    conflict_log: Optional[list] = None,
) -> None:
    """
    Calculate and output additional AGV metrics.

    Key figures:
        - Total route length per AGV
        - Waiting percentage
        - Global grid utilisation
        - Edge swap rate (if heatmap available)
        - Number of conflicts (if log is transferred)

    :param agv_list: List of AGVs.
    :param shop_floor: ShopFloorMap instance.
    :param heatmaps: Dictionary of heatmaps.
    :param conflict_log: Logged conflicts as a list of strings.
    """
    print("\n[AGV METRICS]")

    total_cells = shop_floor.map_size[0] * shop_floor.map_size[1]
    trajectory_points = [
        p.step_time for agv in agv_list for p in agv.trajectory
    ]  # should be always the last one, or?
    if not trajectory_points:
        print("Failed because of empty trajectory.")
        return
    max_t = max(trajectory_points)
    min_t = min(trajectory_points)
    time_ = _get_timedelta(max_t - min_t)
    total_possible_slots = total_cells * (time_ + 1)
    total_occupied = sum(
        1
        for cell in shop_floor.cell_lookup.values()
        for t in cell.occupation
        if cell.occupation[t] is not None
    )
    grid_utilization = (
        (total_occupied / total_possible_slots) * 100 if total_possible_slots else 0
    )

    for agv in agv_list:
        traj = agv.trajectory
        if not traj or len(traj) < 2:
            continue

        path_length = sum(
            sqrt((traj[i + 1].x - traj[i].x) ** 2 + (traj[i + 1].y - traj[i].y) ** 2)
            for i in range(len(traj) - 1)
        )

        wait_steps = sum(
            1
            for i in range(len(traj) - 1)
            if traj[i + 1].x == traj[i].x and traj[i + 1].y == traj[i].y
        )

        wait_ratio = wait_steps / len(traj)
        print(f"  [AGV {agv.id}]")
        print(f"    Total path length: {path_length:.2f}")
        print(f"    Wait ratio: {wait_ratio:.3f}")

    print(f"\n  [GLOBAL]")
    print(f"    Grid utilization: {grid_utilization:.2f} %")

    if heatmaps and "edgeswap" in heatmaps:
        edge_hotspots = (heatmaps["edgeswap"] > 0).sum()
        total_cells = heatmaps["edgeswap"].size
        edge_swap_ratio = (edge_hotspots / total_cells) * 100 if total_cells else 0
        print(f"    Edge-swap ratio: {edge_swap_ratio:.2f} %")

    if conflict_log:
        print(f"    Conflict attempts: {len(conflict_log)}")
