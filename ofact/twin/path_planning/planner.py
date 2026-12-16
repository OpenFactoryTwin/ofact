# This file was developed with AI assistance.
import heapq
from datetime import timedelta
from typing import Optional, Iterable, Iterator

from ofact.twin.path_planning.classes import *


# ------------------------------------------------------
# ----------------- Basic Path Utilities ----------------
# ------------------------------------------------------

# Movement definition: 4-neighborhood (no diagonals)
_MOVES_4: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _in_bounds_and_free(shop: ShopFloorMap, i: int, j: int) -> bool:
    """
    Check whether the cell at index (i, j) exists and is not an obstacle.
    :param shop: The ShopFloorMap instance.
    :param i: Row index.
    :param j: Column index.
    :return: True if the cell exists and is free of obstacles, otherwise False.
    """
    cell: Optional[Cell] = shop.get_cell(i, j)
    return (cell is not None) and (getattr(cell, "is_obstacle", False) is False)


def _neighbors_4(shop: ShopFloorMap, i: int, j: int) -> Iterator[tuple[int, int]]:
    """
    Generate all valid 4-neighbor cells (up, down, left, right).
    :param shop: The ShopFloorMap instance.
    :param i: Row index of the current cell.
    :param j: Column index of the current cell.
    :return: Iterator over all valid neighboring cell indices.
    """
    for di, dj in _MOVES_4:
        ni, nj = i + di, j + dj
        if _in_bounds_and_free(shop, ni, nj):
            yield ni, nj


# ------------------------------------------------------
# ----------------- Blocking Conditions -----------------
# ------------------------------------------------------


def _slot_blocked(
    shop_floor_map: ShopFloorMap, agv_id: int, i: int, j: int, t: int, headway_k: int
) -> bool:
    """
    Determine if a space-time slot (i, j, t) is blocked for the given AGV.
    Includes checks for occupation, reservations, idling AGVs, and temporal headway.
    :param shop_floor_map: The ShopFloorMap instance.
    :param agv_id: The AGV attempting to occupy the slot.
    :param i: Cell row index.
    :param j: Cell column index.
    :param t: Time step to evaluate.
    :param headway_k: Minimum time headway to other AGVs.
    :return: True if the slot is blocked, otherwise False.
    """
    tp = TrajectoryPoint(i, j, t)

    # Hard block: occupied by another AGV
    occ_owner = shop_floor_map.get_occupation(tp)
    if occ_owner is not None and occ_owner != agv_id:
        return True

    # Check for reservations by others (ignore own or idle)
    try:
        res = shop_floor_map.get_reservation(tp)
        if res is not None:
            owner = getattr(res, "agv_id", None)
            kind = getattr(res, "kind", None)
            # Actively reserved by another AGV → blocked
            if owner is not None and owner != agv_id and kind != State.IDLE:
                return True
            # Reserved by idle AGV → try to debounce
            elif owner is not None and owner != agv_id and kind == State.IDLE:
                success = shop_floor_map.attempt_debounce(tp, owner)
                if not success:
                    return True
    except Exception as e:
        print(f"planner/_slot_blocked: {e}")
        pass

    # Check for idle AGV physically waiting in this cell
    if shop_floor_map.is_idle(tp):
        idle_info = shop_floor_map.get_idle(tp)
        if idle_info and idle_info[0] < t:
            success = shop_floor_map.attempt_debounce_idle(
                shop_floor_map.get_cell(i, j), t
            )
            if not success:
                return True

    # Temporal headway check
    if headway_k and headway_k > 0:
        for dt in range(-headway_k, headway_k + 1):
            if dt == 0:
                continue
            tp2 = TrajectoryPoint(i, j, t + dt)
            occ2 = shop_floor_map.get_occupation(tp2)
            if (occ2 is not None) and (occ2 != agv_id):
                return True

    return False


# ------------------------------------------------------
# ------------------- A* Pathfinding --------------------
# ------------------------------------------------------


def _h(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Heuristic function: Manhattan distance between cells a and b."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _reconstruct_path(parent: dict, cur: tuple[int, int, int]) -> list[TrajectoryPoint]:
    """
    Reconstruct the trajectory from the parent dictionary.
    :param parent: Dictionary mapping states to their predecessors.
    :param cur: Final goal state (i, j, t).
    :return: List of TrajectoryPoint objects forming the path.
    """
    seq: list[TrajectoryPoint] = []
    while True:
        i, j, t = cur
        seq.append(TrajectoryPoint(i, j, t))
        if cur not in parent:
            break
        cur = parent[cur]
    seq.reverse()
    return seq


def _time_astar(
    shop: ShopFloorMap,
    agv: AGV,
    start: TrajectoryPoint,
    goal: TrajectoryPoint,
    headway_k: int,
    max_time: int | datetime,
) -> list[TrajectoryPoint] | None:

    agv_id: int | str = agv.id
    speed: float = agv.agv_speed
    move_cost = max(1, round(1.0 / speed))  # z.B. 4 bei speed=0.25

    start_state = (int(start.x), int(start.y), start.step_time)
    goal_pos = (int(goal.x), int(goal.y))
    goal_earliest_t = goal.step_time

    open_heap: list[tuple[float, int, int, int, int]] = []
    # Heuristik mit move_cost skalieren → bleibt admissibel
    item = (_h(start_state[:2], goal_pos) * move_cost, 0, *start_state)
    heapq.heappush(open_heap, item)

    gscore = {start_state: 0}
    parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    visited: set[tuple[int, int, int]] = set()

    while open_heap:
        f, g, i, j, t = heapq.heappop(open_heap)
        state = (i, j, t)
        if state in visited:
            continue
        visited.add(state)

        if (i, j) == goal_pos and t >= goal_earliest_t:
            return _reconstruct_path(parent, state)

        if t >= max_time:
            continue

        # Warten: bleibt 1 Zeiteinheit
        wt = _add_timedelta_to_time(t, 1)
        if not _slot_blocked(shop, agv_id, i, j, wt, headway_k):
            ns = (i, j, wt)
            if ns not in gscore or g + 1 < gscore[ns]:
                gscore[ns] = g + 1
                parent[ns] = state
                heapq.heappush(
                    open_heap,
                    (
                        gscore[ns] + _h((i, j), goal_pos) * move_cost,
                        gscore[ns],
                        i,
                        j,
                        wt,
                    ),
                )

        # Räumliche Bewegung: kostet move_cost Zeiteinheiten
        for ni, nj in _neighbors_4(shop, i, j):
            nt = _add_timedelta_to_time(t, move_cost)

            # Alle Zwischenzeitstempel prüfen (Kollisionssicherheit)
            blocked = any(
                _slot_blocked(
                    shop, agv_id, ni, nj, _add_timedelta_to_time(t, dt), headway_k
                )
                for dt in range(1, move_cost + 1)
            )
            if blocked:
                continue

            ns = (ni, nj, nt)
            if ns not in gscore or g + move_cost < gscore[ns]:
                gscore[ns] = g + move_cost
                parent[ns] = state
                heapq.heappush(
                    open_heap,
                    (
                        gscore[ns] + _h((ni, nj), goal_pos) * move_cost,
                        gscore[ns],
                        ni,
                        nj,
                        nt,
                    ),
                )

    return None


# ------------------------------------------------------
# ---------------- Trajectory Post-Processing -----------
# ------------------------------------------------------


def _cells_to_centers(
    shop: ShopFloorMap, path: Iterable[TrajectoryPoint]
) -> list[TrajectoryPoint]:
    """
    Convert a list of cell indices to real-world center coordinates.
    :param shop: The ShopFloorMap instance.
    :param path: Iterable of TrajectoryPoint objects with integer coordinates.
    :return: List of TrajectoryPoint objects with float center coordinates.
    """
    out: list[TrajectoryPoint] = []
    for p in path:
        xc, yc = shop.get_cell_center(int(p.x), int(p.y))
        out.append(TrajectoryPoint(float(xc), float(yc), p.step_time))
    return out


def _ensure_monotone_t(path: list[TrajectoryPoint]) -> list[TrajectoryPoint]:
    """
    Ensure strictly increasing time values along the path.
    :param path: List of TrajectoryPoint objects.
    :return: Adjusted path with strictly increasing timestamps.
    """
    if not path:
        return path
    out = [TrajectoryPoint(p.x, p.y, p.step_time) for p in path]
    for k in range(1, len(out)):
        if out[k].step_time <= out[k - 1].step_time:
            out[k].step_time = _add_timedelta_to_time(out[k - 1].step_time, 1)
    return out


# ------------------------------------------------------
# ----------------- Planning Interface -----------------
# ------------------------------------------------------


def plan_route(
    agv: AGV,
    order: TransportOrder,
    shop_floor: ShopFloorMap,
    sim_params: SimulationParameters,
    minimal_time,
) -> tuple[list[TrajectoryPoint], int]:
    """
    Plan a route for a given transport order without committing it to the map.
    :param agv: AGV instance for which the route is planned.
    :param order: TransportOrder defining the task.
    :param shop_floor: ShopFloorMap containing the floor representation.
    :param sim_params: SimulationParameters defining constraints.
    :return: Tuple (trajectory, duration). Empty list if planning failed.
    """
    i0, j0 = shop_floor.get_cell_index(agv.position.x, agv.position.y)
    t0 = agv.position.step_time

    ig, jg = shop_floor.get_cell_index(
        order.target_trajectory.x, order.target_trajectory.y
    )
    tg_earliest = max(order.start_time, t0) + minimal_time

    start = TrajectoryPoint(i0, j0, t0)
    goal = TrajectoryPoint(ig, jg, tg_earliest)

    headway_k = getattr(sim_params, "headway_k", 0)
    horizon = getattr(sim_params, "horizon", 200)
    max_time = min(
        getattr(sim_params, "max_time", _add_timedelta_to_time(t0, 10000)),
        _add_timedelta_to_time(tg_earliest, horizon),
    )

    path_cells = _time_astar(shop_floor, agv, start, goal, headway_k, max_time)
    if not path_cells:
        return [], 0

    traj = _cells_to_centers(shop_floor, _ensure_monotone_t(path_cells))
    duration = traj[-1].step_time - traj[0].step_time
    return traj, duration


def append_wait(shop_floor, agv, until_t: int) -> None:
    """
    Extend the AGV’s trajectory with waiting steps until a given timestamp.
    :param shop_floor: ShopFloorMap instance.
    :param agv: AGV object whose trajectory is extended.
    :param until_t: End timestamp for waiting.
    """
    if until_t is None:
        return
    if not hasattr(agv, "trajectory") or agv.trajectory is None:
        agv.trajectory = []

    x, y = agv.position.x, agv.position.y
    t0 = agv.position.step_time

    # Add one step per tick until target time

    t = _add_timedelta_to_time(t0, 1)
    while t < until_t:
        wait_p = TrajectoryPoint(x, y, t)
        t = _add_timedelta_to_time(t, 1)
        owner = None

        # Skip already reserved by self
        try:
            res = shop_floor.get_reservation(wait_p)
            owner = getattr(res, "agv_id", None) if res is not None else None
        except Exception:
            if hasattr(shop_floor, "is_reserved") and shop_floor.is_reserved(wait_p):
                owner = agv.id

        if owner == agv.id:
            agv.trajectory.append(wait_p)
            continue

        shop_floor.register_reservation(wait_p, agv_id=agv.id, kind=State.TRANSPORT)
        agv.trajectory.append(wait_p)

    # Update AGV position
    if agv.trajectory:
        agv.position = agv.trajectory[-1]


def get_shortest_possible_time(
    sim_params, shop_floor, random_agv, start_pos: list[tuple], end_pos: list[tuple]
):
    """
    random_agv_id: could be a random but valid agv_id (note: could be differing if different agv fleets are used)
    """
    headway_k = getattr(sim_params, "headway_k", 0)
    tg_min = datetime(year=1, month=1, day=1, hour=0, minute=0, second=0)
    tg_max = datetime(
        year=1, month=1, day=1, hour=0, minute=2, second=0
    )  # use case dependent
    step = 1
    tg = tg_min
    start = TrajectoryPoint(start_pos[0], start_pos[1], tg)
    time_cap = tg_max  # one time step

    while tg < tg_max:
        tg = _add_timedelta_to_time(tg, step)
        cand = _time_astar(
            shop=shop_floor,
            agv=random_agv,
            start=start,
            goal=TrajectoryPoint(end_pos[0], end_pos[1], tg),
            headway_k=headway_k,
            max_time=time_cap,
        )

        if cand:
            break

    duration = cand[-1].step_time - tg_min

    return duration


def rollback_and_return_false(shop_floor, reserved: list[TrajectoryPoint]) -> bool:
    """
    Roll back all reserved trajectory points and return False.
    Used as a clean rollback mechanism during reservation failure.
    :param shop_floor: ShopFloorMap instance.
    :param reserved: List of reserved trajectory points.
    :return: False (always).
    """
    for p in reserved:
        try:
            shop_floor.unregister_reservation(p)
        except Exception as e:
            print(f"Exception occurred while trying to roll back reservations: {e}")
            pass
    return False


_Pos = tuple[float, float]
_PosInput = _Pos | list[_Pos]


def _normalize_positions(pos: _PosInput) -> list[_Pos]:
    """Normalize single or multiple position inputs to a list."""
    if isinstance(pos, list):
        return pos
    return [pos]


class SearchBudgetExceeded(Exception):
    """The space-time search examined more states than allowed."""


def _time_astar_multi_goal(
    shop: ShopFloorMap,
    agv: AGV,
    starts: list[TrajectoryPoint],
    goal_cells: list[TrajectoryPoint],  # step_time = früheste Ankunft je Ziel
    headway_k: int,
    max_time: int,
    max_expansions: Optional[int] = None,
) -> list[TrajectoryPoint] | None:
    """
    Space-time A* mit mehreren Starts und Zielen.
    Jedes Ziel-TrajectoryPoint trägt seine eigene früheste Ankunftszeit.

    ``max_expansions`` begrenzt die untersuchten Zustände; bei Überschreitung
    wird ``SearchBudgetExceeded`` ausgelöst (None: keine Grenze).
    """
    agv_id = agv.id
    move_cost = max(1, round(1.0 / agv.agv_speed))

    # Pro Zelle: früheste akzeptierte Ankunftszeit
    goal_earliest: dict[tuple[int, int], int] = {
        (int(g.x), int(g.y)): g.step_time for g in goal_cells
    }

    def h(pos: tuple[int, int]) -> float:
        return min(_h(pos, g) for g in goal_earliest)

    open_heap: list = []
    gscore: dict[tuple[int, int, int], int] = {}
    parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    visited: set[tuple[int, int, int]] = set()

    for s in starts:
        state = (int(s.x), int(s.y), s.step_time)
        gscore[state] = 0
        heapq.heappush(open_heap, (h(state[:2]) * move_cost, 0, *state))

    expansions = 0
    while open_heap:
        f, g, i, j, t = heapq.heappop(open_heap)
        expansions += 1
        if max_expansions is not None and expansions > max_expansions:
            raise SearchBudgetExceeded(expansions)
        state = (i, j, t)
        if state in visited:
            continue
        visited.add(state)

        # Zielprüfung: Zelle erreicht + individuelle Mindestankunftszeit erfüllt
        if (i, j) in goal_earliest and t >= goal_earliest[(i, j)]:
            return _reconstruct_path(parent, state)

        if t >= max_time:
            continue

        # --- Warten ---
        wt = _add_timedelta_to_time(t, 1)
        if not _slot_blocked(shop, agv_id, i, j, wt, headway_k):
            ns = (i, j, wt)
            new_g = g + 1
            if ns not in gscore or new_g < gscore[ns]:
                gscore[ns] = new_g
                parent[ns] = state
                heapq.heappush(open_heap, (new_g + h((i, j)) * move_cost, new_g, *ns))

        # --- Bewegen ---
        for ni, nj in _neighbors_4(shop, i, j):
            nt = _add_timedelta_to_time(t, move_cost)
            blocked = any(
                _slot_blocked(
                    shop, agv_id, ni, nj, _add_timedelta_to_time(t, dt), headway_k
                )
                for dt in range(1, move_cost + 1)
            )
            if blocked:
                continue
            ns = (ni, nj, nt)
            new_g = g + move_cost
            if ns not in gscore or new_g < gscore[ns]:
                gscore[ns] = new_g
                parent[ns] = state
                heapq.heappush(open_heap, (new_g + h((ni, nj)) * move_cost, new_g, *ns))

    return None


def plan_and_commit_leg(
    shop_floor: ShopFloorMap,
    agv: AGV,
    sim_params: SimulationParameters,
    destinations: _PosInput,
    earliest_t: int,
) -> tuple[bool, bool]:
    """
    Plant und reserviert ein Routensegment für ein AGV.
    Start: aktuelle AGV-Position.
    Ziele: eine oder mehrere Weltkoordinaten (destinations).
    """
    destination_list = _normalize_positions(destinations)

    # --- Start: aktuelle AGV-Position ---
    t0 = agv.position.step_time
    i0, j0 = shop_floor.get_cell_index(agv.position.x, agv.position.y)
    start_point = TrajectoryPoint(i0, j0, t0)

    # --- Planungsparameter ---
    headway_k = getattr(sim_params, "headway_k", 0)
    horizon = getattr(sim_params, "horizon", 200)
    tg_min = max(earliest_t, _add_timedelta_to_time(t0, 1))
    time_cap = min(
        getattr(sim_params, "max_time", _add_timedelta_to_time(t0, 10000)),
        _add_timedelta_to_time(tg_min, horizon),
    )

    # --- Ziele als TrajectoryPoints (früheste Ankunft = tg_min) ---
    goal_cells = [
        TrajectoryPoint(*shop_floor.get_cell_index(r, c), tg_min)
        for r, c in destination_list
    ]

    # --- Pfadsuche ---
    wall_start = datetime.now()
    path = _time_astar_multi_goal(
        shop=shop_floor,
        agv=agv,
        starts=[start_point],
        goal_cells=goal_cells,
        headway_k=headway_k,
        max_time=time_cap,
    )

    if datetime.now() - wall_start > timedelta(seconds=10):
        return False, True

    if not path:
        return False, False

    # --- Duplikate und veraltete Punkte entfernen ---
    unique_slots: list[TrajectoryPoint] = []
    seen: set[tuple[int, int, int]] = set()
    for p in path:
        key = (int(p.x), int(p.y), p.step_time)
        if key in seen or p.step_time <= t0:
            continue
        seen.add(key)
        unique_slots.append(TrajectoryPoint(*key))

    # --- Reservierungen eintragen ---
    reserved: list[TrajectoryPoint] = []
    try:
        for p in unique_slots:
            occ_owner = shop_floor.get_occupation(p)
            if occ_owner is not None and occ_owner != agv.id:
                return rollback_and_return_false(shop_floor, reserved), False

            owner = None
            try:
                res = shop_floor.get_reservation(p)
                owner = getattr(res, "agv_id", None) if res is not None else None
            except Exception as e:
                print(f"Reservation lookup failed for {p}: {e}")

            if owner == agv.id:
                continue  # bereits durch dieses AGV reserviert

            if (
                owner is None
                and hasattr(shop_floor, "is_reserved")
                and shop_floor.is_reserved(p)
            ):
                continue  # Legacy-Reservierung ohne Eigentümer

            if owner is not None and owner != agv.id:
                return rollback_and_return_false(shop_floor, reserved), False

            ok = shop_floor.register_reservation(
                p, agv_id=agv.id, kind=State.REPOSITION
            )
            if not ok:
                return rollback_and_return_false(shop_floor, reserved), False

            reserved.append(p)

    except Exception as e:
        print(f"Could not reserve leg for AGV {agv.id} at t={earliest_t}: {e}")
        for q in reserved:
            try:
                shop_floor.unregister_reservation(q)
            except Exception as inner:
                print(f"Rollback failed for AGV {agv.id}: {inner}")
        return False, False

    # --- Trajektorie aufbauen und anhängen ---
    if not hasattr(agv, "trajectory") or agv.trajectory is None:
        agv.trajectory = []

    leg_traj = _cells_to_centers(shop_floor, _ensure_monotone_t(path))

    if agv.trajectory and leg_traj and agv.trajectory[-1] == leg_traj[0]:
        leg_traj = leg_traj[1:]

    agv.trajectory.extend(leg_traj)
    agv.position = leg_traj[-1]
    return True, False


def _add_timedelta_to_time(t: int | datetime, td: int):
    if isinstance(t, datetime):
        return t + timedelta(seconds=td)
    else:
        return t + td
