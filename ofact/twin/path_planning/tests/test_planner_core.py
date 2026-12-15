# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file pins the current behaviour of the path planning core (T-0336).

Characterisation tests on small synthetic maps: reservation table, blocking of
space-time slots, space-time A* and committing a leg. Known defects are pinned as
they are, so that a later fix changes a test on purpose.

Example:
    pytest -q ofact/twin/path_planning/tests/test_planner_core.py
"""

from datetime import datetime

import pytest

from ofact.twin.path_planning.classes import (
    AGV,
    ShopFloorMap,
    SimulationParameters,
    State,
    TrajectoryPoint,
    Zone,
)
from ofact.twin.path_planning.planner import (
    _slot_blocked,
    _time_astar_multi_goal,
    plan_and_commit_leg,
)


def _map(obstacles=(), agvs=()):
    parameters = SimulationParameters(load_time=0, unload_time=0, max_time=100)
    shop_floor = ShopFloorMap(
        zones=[Zone("floor", (0, 4, 0, 4))],
        vehicles=list(agvs),
        obstacles=list(obstacles),
        map_size=(4, 4),
        sim_parameter=parameters,
    )
    return shop_floor, parameters


def _agv(agv_id, x, y, t=0):
    return AGV(agv_id, 1.0, 0, position=TrajectoryPoint(x, y, t))


def _cells(trajectory):
    return [p.tuple() for p in trajectory]


def test_grid_has_one_cell_per_index_including_the_upper_bound():
    shop_floor, _ = _map()

    assert len(shop_floor.cell_lookup) == 25
    assert (4, 4) in shop_floor.cell_lookup


def test_obstacle_marks_every_cell_whose_corner_lies_inside():
    shop_floor, _ = _map(obstacles=[Zone("wall", (3, 4, 0, 4))])

    blocked = sorted(k for k, c in shop_floor.cell_lookup.items() if c.is_obstacle)
    assert blocked == [(i, j) for i in (3, 4) for j in range(5)]


def test_reservation_of_a_free_slot_succeeds_and_a_second_one_fails():
    shop_floor, _ = _map()
    slot = TrajectoryPoint(1, 1, 3)

    assert shop_floor.register_reservation(slot, "a", State.TRANSPORT)
    assert not shop_floor.register_reservation(slot, "b", State.TRANSPORT)
    assert shop_floor.get_reservation(slot).agv_id == "a"
    assert len(shop_floor.conflict_log) == 1


def test_bound_reservation_overwrites_an_existing_one():
    shop_floor, _ = _map()
    slot = TrajectoryPoint(1, 1, 3)
    shop_floor.register_reservation(slot, "a", State.TRANSPORT)

    assert shop_floor.register_reservation(slot, "b", State.BOUND)
    assert shop_floor.get_reservation(slot).agv_id == "b"


def test_unregister_reservation_reports_a_missing_slot():
    shop_floor, _ = _map()
    slot = TrajectoryPoint(1, 1, 3)
    shop_floor.register_reservation(slot, "a", State.TRANSPORT)

    assert shop_floor.unregister_reservation(slot)
    assert not shop_floor.unregister_reservation(slot)


def test_reserve_path_rolls_back_on_the_first_conflict():
    shop_floor, _ = _map()
    shop_floor.register_reservation(TrajectoryPoint(2, 0, 2), "b", State.TRANSPORT)
    path = [TrajectoryPoint(i, 0, i) for i in range(4)]

    assert not shop_floor.reserve_path(path, "a")
    assert not shop_floor.is_reserved(TrajectoryPoint(0, 0, 0))
    assert not shop_floor.is_reserved(TrajectoryPoint(1, 0, 1))


def test_slot_reserved_by_another_agv_is_blocked_but_not_for_its_owner():
    shop_floor, _ = _map()
    shop_floor.register_reservation(TrajectoryPoint(1, 1, 3), "a", State.TRANSPORT)

    assert _slot_blocked(shop_floor, "b", 1, 1, 3, 0)
    assert not _slot_blocked(shop_floor, "a", 1, 1, 3, 0)


def test_slot_occupied_by_another_agv_is_blocked():
    shop_floor, _ = _map(agvs=[_agv("a", 1.5, 1.5)])

    assert _slot_blocked(shop_floor, "b", 1, 1, 0, 0)
    assert not _slot_blocked(shop_floor, "b", 1, 1, 1, 0)


def test_headway_blocks_neighbouring_time_steps_of_an_occupation():
    shop_floor, _ = _map(agvs=[_agv("a", 1.5, 1.5)])

    assert _slot_blocked(shop_floor, "b", 1, 1, 1, 1)
    assert not _slot_blocked(shop_floor, "b", 1, 1, 2, 1)


def test_idle_reservation_of_another_agv_blocks_because_debounce_always_fails():
    shop_floor, _ = _map()
    shop_floor.register_reservation(TrajectoryPoint(1, 1, 3), "x", State.IDLE)

    assert _slot_blocked(shop_floor, "y", 1, 1, 3, 0)
    assert shop_floor.get_reservation(TrajectoryPoint(1, 1, 3)).kind == State.IDLE


def test_idle_reservation_without_two_free_neighbours_is_ignored():
    shop_floor, _ = _map()
    for i, j in [(0, 1), (1, 0), (1, 1)]:
        shop_floor.register_reservation(TrajectoryPoint(i, j, 4), "z", State.TRANSPORT)
    shop_floor.register_reservation(TrajectoryPoint(0, 0, 3), "x", State.IDLE)

    assert not _slot_blocked(shop_floor, "y", 0, 0, 3, 0)


def test_idle_cell_raises_attribute_error_in_debounce_idle():
    shop_floor, _ = _map()
    shop_floor.register_idle(TrajectoryPoint(1, 1, 0), "x")

    with pytest.raises(AttributeError):
        _slot_blocked(shop_floor, "y", 1, 1, 3, 0)


def test_astar_on_a_free_map_moves_one_cell_per_tick():
    shop_floor, _ = _map()
    agv = _agv("a", 0.5, 2.5)

    path = _time_astar_multi_goal(
        shop_floor,
        agv,
        starts=[TrajectoryPoint(0, 2, 0)],
        goal_cells=[TrajectoryPoint(4, 2, 0)],
        headway_k=0,
        max_time=100,
    )

    assert _cells(path) == [(i, 2, i) for i in range(5)]


def test_astar_takes_the_nearest_of_several_goals():
    shop_floor, _ = _map()
    agv = _agv("a", 0.5, 0.5)

    path = _time_astar_multi_goal(
        shop_floor,
        agv,
        starts=[TrajectoryPoint(0, 0, 0)],
        goal_cells=[TrajectoryPoint(4, 4, 0), TrajectoryPoint(0, 2, 0)],
        headway_k=0,
        max_time=100,
    )

    assert path[-1].tuple()[:2] == (0, 2)


def test_astar_waits_until_the_earliest_arrival_of_the_goal():
    shop_floor, _ = _map()
    agv = _agv("a", 0.5, 0.5)

    path = _time_astar_multi_goal(
        shop_floor,
        agv,
        starts=[TrajectoryPoint(0, 0, 0)],
        goal_cells=[TrajectoryPoint(1, 0, 5)],
        headway_k=0,
        max_time=100,
    )

    assert path[-1].tuple() == (1, 0, 5)


def test_astar_works_with_datetime_steps_of_one_second():
    shop_floor, _ = _map()
    agv = _agv("a", 0.5, 2.5)
    start = datetime(2025, 7, 4, 7, 0, 0)

    path = _time_astar_multi_goal(
        shop_floor,
        agv,
        starts=[TrajectoryPoint(0, 2, start)],
        goal_cells=[TrajectoryPoint(2, 2, start)],
        headway_k=0,
        max_time=datetime(2025, 7, 4, 7, 1, 0),
    )

    assert [p.step_time.second for p in path] == [0, 1, 2]


def test_later_leg_waits_for_an_earlier_leg_at_a_crossing():
    first = _agv("a", 0.5, 2.5)
    second = _agv("b", 2.5, 0.5)
    shop_floor, parameters = _map(agvs=[first, second])

    assert plan_and_commit_leg(shop_floor, first, parameters, (4.5, 2.5), 0) == (
        True,
        False,
    )
    assert plan_and_commit_leg(shop_floor, second, parameters, (2.5, 4.5), 0) == (
        True,
        False,
    )

    assert _cells(first.trajectory) == [
        (0.5, 2.5, 0),
        (1.5, 2.5, 1),
        (2.5, 2.5, 2),
        (3.5, 2.5, 3),
        (4.5, 2.5, 4),
    ]
    assert _cells(second.trajectory) == [
        (2.5, 0.5, 0),
        (2.5, 1.5, 1),
        (2.5, 1.5, 2),
        (2.5, 2.5, 3),
        (2.5, 3.5, 4),
        (2.5, 4.5, 5),
    ]
    assert second.position.tuple() == (2.5, 4.5, 5)


def test_committed_leg_reserves_its_cells_as_reposition_except_the_start():
    agv = _agv("a", 0.5, 2.5)
    shop_floor, parameters = _map(agvs=[agv])

    plan_and_commit_leg(shop_floor, agv, parameters, (2.5, 2.5), 0)

    assert shop_floor.get_reservation(TrajectoryPoint(0, 2, 0)) is None
    for i in (1, 2):
        reservation = shop_floor.get_reservation(TrajectoryPoint(i, 2, i))
        assert (reservation.agv_id, reservation.kind) == ("a", State.REPOSITION)


def test_walled_in_goal_returns_no_route_and_reserves_nothing():
    agv = _agv("a", 0.5, 0.5)
    shop_floor, parameters = _map(obstacles=[Zone("wall", (3, 4, 0, 4))], agvs=[agv])

    assert plan_and_commit_leg(shop_floor, agv, parameters, (4.5, 0.5), 0) == (
        False,
        False,
    )
    assert not any(c.reservation for c in shop_floor.cell_lookup.values())
    assert agv.trajectory == []
