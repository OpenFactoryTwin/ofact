# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the capacity and station queue of route planning (T-0350, ADR 0063).

A 5 x 5 cell map with the real resources of ``mini_factory``: the warehouse exit
lies left (row 2), the printer has two entry cells right (rows 2 and 3), its exit
lies at the bottom and the warehouse entry at the top (column 2). Both active
moving resources count for the capacity of the printer (one at a time).

Example:
    pytest -q ofact/env/simulation/v2/tests/test_station_queue.py
"""

from datetime import datetime, timedelta

import pytest

import ofact.twin.state_model.entities as ent
from ofact.env.simulation.v2.claim import BlockingReason
from ofact.env.simulation.v2.engine import SimulationExecution
from ofact.env.simulation.v2.events import PlannedPart, PlanView
from ofact.env.simulation.v2.ledgers import Ledgers
from ofact.env.simulation.v2.routing import RoutePlanner, counted_resources
from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
from ofact.twin.path_planning.classes import (
    AGV,
    ShopFloorMap,
    SimulationParameters,
    TrajectoryPoint,
    Zone,
)

START = datetime(2025, 7, 4, 7, 0)
FAR = 45  # a tick after every arrival, inside the reserved part of a hold


def _planner(f, counted=None, entries=None, queue_depth=1):
    second = ent.ActiveMovingResource("agv_2", f.agv.entity_type, storage_places={})
    vehicles = {
        f.agv: AGV("a", 1.0, 0, position=TrajectoryPoint(0.5, 0.5, 0)),
        second: AGV("b", 1.0, 0, position=TrajectoryPoint(4.5, 4.5, 0)),
    }
    shop_floor_map = ShopFloorMap(
        zones=[Zone("floor", (0, 4, 0, 4))],
        vehicles=list(vehicles.values()),
        obstacles=[],
        map_size=(4, 4),
        sim_parameter=SimulationParameters(load_time=0, unload_time=0),
    )
    planner = RoutePlanner(
        shop_floor_map,
        vehicles,
        exit_spots={f.warehouse: [(0.5, 2.5)], f.workstation: [(2.5, 0.5)]},
        entry_spots={
            f.workstation: entries or [(4.5, 2.5), (4.5, 3.5)],
            f.warehouse: [(2.5, 4.5)],
        },
        horizon=50,
        counted={f.workstation: counted or [f.agv, second]},
        station_capacity=1,
        queue_depth=queue_depth,
    )
    return planner, shop_floor_map, second


def _holder(shop_floor_map, cell, tick):
    reservation = shop_floor_map.get_reservation(TrajectoryPoint(*cell, tick))
    return reservation.agv_id if reservation is not None else None


def _full_printer(f, **kw):
    """The agv is inside the printer, the second one holds an entry cell."""
    planner, shop_floor_map, second = _planner(f, **kw)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)
    planner.enter(f.agv, f.workstation, now=4)
    queued = planner.plan(second, f.warehouse, f.workstation, start_tick=5)
    return planner, shop_floor_map, second, queued


def test_counted_arrival_waits_in_front_of_a_free_printer(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f)

    route = planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)

    assert route.queued_at is f.workstation
    assert planner.inside(f.workstation) == set()


def test_counted_arrival_enters_the_free_printer_when_its_process_starts(
    mini_factory,
):
    f = mini_factory
    planner, _, _ = _planner(f)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)

    entering = planner.enter(f.agv, f.workstation, now=4)

    assert entering.site is f.workstation
    assert planner.inside(f.workstation) == {f.agv}


def test_arrival_at_a_full_printer_holds_its_entry_cell(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second, queued = _full_printer(f)

    assert queued.queued_at is f.workstation
    assert planner.waiting(f.workstation) == [second]
    assert _holder(shop_floor_map, queued.points[-1][:2], FAR) == "b"


def test_printer_full_keeps_the_held_resource_outside(mini_factory):
    f = mini_factory
    planner, _, second, _ = _full_printer(f)

    assert planner.enter(second, f.workstation, now=20) is None


def test_leaving_resource_frees_the_capacity(mini_factory):
    f = mini_factory
    planner, _, _, _ = _full_printer(f)

    leaving = planner.plan(f.agv, f.workstation, f.warehouse, start_tick=20)

    assert leaving.left is f.workstation
    assert planner.inside(f.workstation) == set()


def test_held_resource_enters_when_capacity_is_left(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second, queued = _full_printer(f)
    planner.plan(f.agv, f.workstation, f.warehouse, start_tick=20)

    entering = planner.enter(second, f.workstation, now=30)

    assert (entering.site, entering.ticks) == (f.workstation, 0)
    assert planner.inside(f.workstation) == {second}
    assert planner.waiting(f.workstation) == []
    assert _holder(shop_floor_map, queued.points[-1][:2], FAR) is None


def test_undo_enter_holds_the_cell_again(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second, queued = _full_printer(f)
    planner.plan(f.agv, f.workstation, f.warehouse, start_tick=20)
    entering = planner.enter(second, f.workstation, now=30)

    planner.undo_enter(entering)

    assert planner.inside(f.workstation) == set()
    assert planner.waiting(f.workstation) == [second]
    assert _holder(shop_floor_map, queued.points[-1][:2], FAR) == "b"


def test_resource_without_hold_enters_without_change(mini_factory):
    f = mini_factory
    planner, _, _, _ = _full_printer(f)

    entering = planner.enter(f.agv, f.workstation, now=10)

    assert entering.site is None
    assert planner.inside(f.workstation) == {f.agv}


def test_resource_inside_steps_out_when_another_waits(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second, queued = _full_printer(f)

    others_wait = planner.process_finished(f.agv, f.workstation, now=20)

    assert others_wait
    assert planner.inside(f.workstation) == set()
    assert planner.waiting(f.workstation) == [second, f.agv]
    assert _holder(shop_floor_map, planner.cell_of(f.agv), FAR) == "a"


def test_resource_inside_stays_when_nobody_waits(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)
    planner.enter(f.agv, f.workstation, now=4)

    assert not planner.process_finished(f.agv, f.workstation, now=20)
    assert planner.inside(f.workstation) == {f.agv}


def test_idle_resource_inside_makes_way_for_an_entering_one(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second, _ = _full_printer(f, entries=[(4.5, 2.5)])
    planner.process_finished(f.agv, f.workstation, now=8)  # no free cell: stays

    entering = planner.enter(second, f.workstation, now=20)

    assert entering.displaced is f.agv
    assert planner.inside(f.workstation) == {second}
    assert planner.waiting(f.workstation) == [f.agv]
    assert _holder(shop_floor_map, entering.cell, FAR) == "a"


def test_busy_resource_inside_keeps_the_printer_full(mini_factory):
    f = mini_factory
    planner, _, second, _ = _full_printer(f)

    assert planner.enter(second, f.workstation, now=20) is None


def test_undo_of_a_displacing_enter_restores_both(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second, _ = _full_printer(f, entries=[(4.5, 2.5)])
    planner.process_finished(f.agv, f.workstation, now=8)  # no free cell: stays
    entering = planner.enter(second, f.workstation, now=20)

    planner.undo_enter(entering)

    assert planner.inside(f.workstation) == {f.agv}
    assert planner.waiting(f.workstation) == [second]
    assert _holder(shop_floor_map, entering.cell, FAR) == "b"


def test_resource_inside_stays_idle_without_a_free_entry_cell(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f, entries=[(4.5, 2.5)])
    second = [r for r in planner._vehicles if r is not f.agv][0]
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)
    planner.enter(f.agv, f.workstation, now=4)
    planner.plan(second, f.warehouse, f.workstation, start_tick=5)

    assert planner.process_finished(f.agv, f.workstation, now=20)
    assert planner.inside(f.workstation) == {f.agv}


def test_release_of_a_queued_route_ends_the_hold(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second, queued = _full_printer(f)

    planner.release(queued)

    assert planner.waiting(f.workstation) == []
    assert _holder(shop_floor_map, queued.points[-1][:2], FAR) is None


def test_release_of_a_leaving_route_restores_the_capacity(mini_factory):
    f = mini_factory
    planner, _, _, _ = _full_printer(f)
    leaving = planner.plan(f.agv, f.workstation, f.warehouse, start_tick=20)

    planner.release(leaving)

    assert planner.inside(f.workstation) == {f.agv}


def test_held_resource_leaves_from_its_cell(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second, queued = _full_printer(f)

    leaving = planner.plan(second, f.workstation, f.warehouse, start_tick=20)

    held_cell = queued.points[-1][:2]
    assert leaving.points[0][:2] == held_cell
    assert planner.waiting(f.workstation) == []
    assert _holder(shop_floor_map, held_cell, FAR) is None


def test_release_of_a_route_from_the_hold_restores_the_hold(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second, queued = _full_printer(f)
    leaving = planner.plan(second, f.workstation, f.warehouse, start_tick=20)

    planner.release(leaving)

    assert planner.waiting(f.workstation) == [second]
    assert _holder(shop_floor_map, queued.points[-1][:2], FAR) == "b"


def test_resource_not_counted_enters_a_full_printer(mini_factory):
    f = mini_factory
    planner, _, second = _planner(f, counted=[f.agv])
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)

    route = planner.plan(second, f.warehouse, f.workstation, start_tick=1)

    assert route.queued_at is None
    assert planner.inside(f.workstation) == set()


def test_no_free_entry_cell_keeps_the_transport_at_its_origin(mini_factory):
    f = mini_factory
    planner, _, _, _ = _full_printer(f, entries=[(4.5, 2.5)])
    planner.plan(f.agv, f.workstation, f.warehouse, start_tick=20)

    assert planner.plan(f.agv, f.warehouse, f.workstation, start_tick=40) is None
    assert planner.full_site is f.workstation


def test_station_capacity_below_one_is_rejected(mini_factory):
    with pytest.raises(ValueError, match="station_capacity"):
        RoutePlanner(
            ShopFloorMap(
                zones=[Zone("floor", (0, 1, 0, 1))],
                vehicles=[],
                obstacles=[],
                map_size=(1, 1),
                sim_parameter=SimulationParameters(load_time=0, unload_time=0),
            ),
            {},
            {},
            {},
            station_capacity=0,
        )


# ---------- engine: the Process at the printer waits for the capacity ----------


class _Recorder:
    def __init__(self):
        self.events = []

    def on_started(self, process_execution, tick):
        self.events.append(("started", process_execution, tick))

    def on_finished(self, process_execution, actual, tick):
        self.events.append(("finished", process_execution, tick))

    def on_failed(self, process_execution, reason, tick):
        self.events.append(("failed", process_execution, tick))

    def on_deadlock(self, report, tick):
        self.events.append(("deadlock", None, tick))

    def started(self, plan):
        return next(t for e, p, t in self.events if p is plan and e == "started")


class _Expected:
    def ticks(self, plan):
        return 3


def _engine(f, routed=True, **kw):
    planner, _, second = _planner(f, **kw)
    feedback = _Recorder()
    engine = SimulationExecution(
        Ledgers.from_state_model(f.state_model),
        time=SimulationClock(START),
        feedback=feedback,
        duration_model=_Expected(),
        plan_reader=lambda plan: plan,
        route_planner=planner if routed else None,
    )
    return engine, feedback, second


def _transport(engine, resource, shirt, origin, destination, start_s):
    plan = PlanView(
        planned_start=START + timedelta(seconds=start_s),
        exclusive_resources=(resource,),
        parts=(PlannedPart(shirt),),
        origin=origin,
        destination=destination,
        is_transport=True,
    )
    engine.execute_process_execution(plan)
    return plan


def _at_printer(engine, f, resource, start_s):
    plan = PlanView(
        planned_start=START + timedelta(seconds=start_s),
        exclusive_resources=(f.workstation, resource),
        origin=f.workstation,
        destination=f.workstation,
    )
    engine.execute_process_execution(plan)
    return plan


def _held_process(f, routed):
    """The agv works at the printer and stays inside; the second one waits.

    The printer has one entry cell: the agv finds no free cell to step out.
    """
    engine, feedback, second = _engine(f, routed=routed, entries=[(4.5, 2.5)])
    shirts = sorted(f.shirts, key=lambda s: s.identification)
    _transport(engine, f.agv, shirts[0], f.warehouse, f.workstation, 0)
    _transport(engine, second, shirts[1], f.warehouse, f.workstation, 0)
    first = _at_printer(engine, f, f.agv, 5)
    process = _at_printer(engine, f, second, 15)
    engine.run_until(100)
    return feedback, first, process


def _finished(feedback, plan):
    return next(t for e, p, t in feedback.events if p is plan and e == "finished")


def test_held_resource_enters_after_the_process_inside_ended(mini_factory):
    feedback, first, process = _held_process(mini_factory, routed=True)

    assert feedback.started(process) >= _finished(feedback, first)


def test_interleaved_processes_at_the_printer_finish_by_stepping_out(mini_factory):
    f = mini_factory
    engine, feedback, second = _engine(f)
    shirts = sorted(f.shirts, key=lambda s: s.identification)
    _transport(engine, f.agv, shirts[0], f.warehouse, f.workstation, 0)
    _transport(engine, second, shirts[1], f.warehouse, f.workstation, 0)
    first = _at_printer(engine, f, f.agv, 5)
    other = _at_printer(engine, f, second, 15)
    again = _at_printer(engine, f, f.agv, 25)

    engine.run_until(100)

    assert feedback.started(first) < feedback.started(other) < feedback.started(again)


def test_transport_to_held_entry_cells_starts_when_a_cell_is_freed(mini_factory):
    f = mini_factory
    engine, feedback, second = _engine(f, entries=[(4.5, 2.5)])
    shirts = sorted(f.shirts, key=lambda s: s.identification)
    _transport(engine, f.agv, shirts[0], f.warehouse, f.workstation, 0)
    blocked = _transport(engine, second, shirts[1], f.warehouse, f.workstation, 1)
    engine.run_until(3)
    reason = engine.blocking_reason(blocked)
    working = _at_printer(engine, f, f.agv, 5)

    engine.run_until(100)

    assert reason is BlockingReason.ROUTE_BLOCKED
    assert feedback.started(blocked) == feedback.started(working)


def test_without_route_planning_the_process_does_not_wait_for_the_printer(
    mini_factory,
):
    feedback, first, process = _held_process(mini_factory, routed=False)

    assert feedback.started(process) < _finished(feedback, first) + 30


# ---------- counted active moving resources (decision 1 of ADR 0063) ----------


def test_resource_working_at_a_station_is_counted_there(agv_carrier_factory):
    f = agv_carrier_factory

    counted = counted_resources(f.state_model, [f.agv])

    assert counted == {f.workstation: {f.agv}}


def test_loading_and_unloading_do_not_count(mini_factory):
    f = mini_factory

    assert counted_resources(f.state_model, [f.agv]) == {}


# ---------- parking and call-off ----------


def test_resource_inside_parks_and_frees_the_printer(mini_factory):
    f = mini_factory
    planner, shop_floor_map, _ = _planner(f)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)
    planner.enter(f.agv, f.workstation, now=4)

    route = planner.park(f.agv, f.workstation, now=20)

    assert route.left is f.workstation
    assert planner.inside(f.workstation) == set()
    assert planner.parked(f.workstation) == [f.agv]
    assert _holder(shop_floor_map, planner.cell_of(f.agv), FAR) == "a"


def test_queued_resource_parks_and_frees_its_entry_cell(mini_factory):
    f = mini_factory
    planner, _, second, queued = _full_printer(f)
    cell = queued.points[-1][:2]

    route = planner.park(second, f.workstation, now=20)

    assert route.left_hold[1] == cell
    assert planner.waiting(f.workstation) == []
    assert planner.is_parked(second)


def test_parking_cell_lies_off_every_entry_and_exit(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)
    planner.enter(f.agv, f.workstation, now=4)

    planner.park(f.agv, f.workstation, now=20)

    assert planner.cell_of(f.agv) not in {(0, 2), (4, 2), (4, 3), (2, 0), (2, 4)}


def test_parked_resource_returns_to_a_free_entry_cell(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)
    planner.enter(f.agv, f.workstation, now=4)
    planner.park(f.agv, f.workstation, now=20)

    route = planner.return_parked(f.agv, f.workstation, now=40)

    assert route is not None
    assert planner.waiting(f.workstation) == [f.agv]
    assert not planner.is_parked(f.agv)


def test_parked_resource_stays_without_a_free_entry_cell(mini_factory):
    f = mini_factory
    planner, _, second, _ = _full_printer(f, entries=[(4.5, 2.5)])
    planner.park(f.agv, f.workstation, now=20)

    route = planner.return_parked(f.agv, f.workstation, now=30)

    assert route is None
    assert planner.is_parked(f.agv)
    assert planner.waiting(f.workstation) == [second]


def test_transport_waits_for_the_call_off_of_its_process(mini_factory):
    f = mini_factory
    engine, feedback, second = _engine(f, entries=[(4.5, 2.5)])
    shirts = sorted(f.shirts, key=lambda s: s.identification)
    called = _transport(engine, second, shirts[1], f.warehouse, f.workstation, 0)
    later = _transport(engine, f.agv, shirts[0], f.warehouse, f.workstation, 0)
    first = _at_printer(engine, f, second, 10)
    _at_printer(engine, f, f.agv, 50)
    engine.run_until(3)
    reason = engine.blocking_reason(later)

    engine.run_until(200)

    assert feedback.started(called) == 0
    assert reason is BlockingReason.PREDECESSOR_NOT_FINISHED
    assert feedback.started(later) == feedback.started(first)


# ---------- waiting area (T-0351) ----------


def test_waiting_area_has_a_back_row_away_from_the_printer(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f, queue_depth=2)

    assert planner.slots(f.workstation) == 4


def test_arrival_takes_a_free_slot_of_the_front_row(mini_factory):
    f = mini_factory
    planner, _, _ = _planner(f, queue_depth=2)

    route = planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)

    assert route.points[-1][:2] in {(4, 2), (4, 3)}


def test_arrival_takes_the_back_row_when_the_front_row_is_held(mini_factory):
    f = mini_factory
    planner, _, second = _planner(f, entries=[(4.5, 2.5)], queue_depth=2)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)

    route = planner.plan(second, f.warehouse, f.workstation, start_tick=1)

    assert planner.cell_of(f.agv) == (4, 2)
    assert route.points[-1][:2] == (3, 2)
    assert planner.waiting(f.workstation) == [f.agv, second]


def test_entering_from_the_back_row_takes_one_more_tick(mini_factory):
    f = mini_factory
    planner, _, second = _planner(f, entries=[(4.5, 2.5)], queue_depth=2)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)
    route = planner.plan(second, f.warehouse, f.workstation, start_tick=1)

    entering = planner.enter(second, f.workstation, now=route.arrival_tick + 1)

    assert entering.ticks == 1


def test_a_search_over_its_budget_is_aborted_with_a_note(mini_factory, monkeypatch):
    f = mini_factory
    monkeypatch.setattr("ofact.env.simulation.v2.routing.MAX_SEARCH_EXPANSIONS", 1)
    planner, shop_floor_map, _ = _planner(f)

    route = planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)

    assert route is None
    assert planner.aborted_searches == 1
    assert "aborted" in planner.warnings[-1]


def test_waiting_resource_moves_up_when_the_slot_in_front_is_freed(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second = _planner(f, entries=[(4.5, 2.5)], queue_depth=2)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)
    planner.plan(second, f.warehouse, f.workstation, start_tick=1)

    planner.enter(f.agv, f.workstation, now=20)

    assert planner.cell_of(second) == (4, 2)
    assert _holder(shop_floor_map, (4, 2), FAR) == "b"
    assert _holder(shop_floor_map, (3, 2), FAR) is None


# ---------- making way (T-0352) ----------

CORRIDOR = {(1, 2), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4)}


def _corridor_planner(f, pocket=True):
    """A cross of free cells: the printer's only slot (2, 2) lies on the corridor."""
    second = ent.ActiveMovingResource("agv_2", f.agv.entity_type, storage_places={})
    vehicles = {
        f.agv: AGV("a", 1.0, 0, position=TrajectoryPoint(2.5, 0.5, 0)),
        second: AGV("b", 1.0, 0, position=TrajectoryPoint(1.5, 2.5, 0)),
    }
    free = CORRIDOR | ({(3, 2)} if pocket else set())
    obstacles = [
        Zone(f"box_{i}_{j}", (i, i, j, j))
        for i in range(5)
        for j in range(5)
        if (i, j) not in free
    ]
    shop_floor_map = ShopFloorMap(
        zones=[Zone("floor", (0, 4, 0, 4))],
        vehicles=list(vehicles.values()),
        obstacles=obstacles,
        map_size=(4, 4),
        sim_parameter=SimulationParameters(load_time=0, unload_time=0),
    )
    planner = RoutePlanner(
        shop_floor_map,
        vehicles,
        exit_spots={f.warehouse: [(1.5, 2.5)], f.workstation: [(2.5, 0.5)]},
        entry_spots={f.workstation: [(2.5, 2.5)], f.warehouse: [(2.5, 4.5)]},
        horizon=50,
        counted={f.workstation: [second]},
        station_capacity=1,
        queue_depth=1,
    )
    planner.plan(second, f.warehouse, f.workstation, start_tick=0)
    return planner, shop_floor_map, second


def test_waiting_resource_on_the_only_path_moves_aside(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second = _corridor_planner(f)

    route = planner.plan(f.agv, f.workstation, f.warehouse, start_tick=10)

    assert route is not None
    assert planner.cell_of(second) == (3, 2)
    assert _holder(shop_floor_map, (3, 2), FAR) == "b"
    assert (2, 2) in {point[:2] for point in route.points}
    assert planner.waiting(f.workstation) == [second]


def test_without_a_cell_aside_nothing_moves_and_nothing_is_reserved(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second = _corridor_planner(f, pocket=False)

    route = planner.plan(f.agv, f.workstation, f.warehouse, start_tick=10)

    assert route is None
    assert planner.cell_of(second) == (2, 2)
    assert planner.full_site is None
    assert not [
        tick
        for cell in shop_floor_map.cell_lookup.values()
        for tick, reservation in cell.reservation.items()
        if reservation.agv_id == "a"
    ]


# ---------- order changes (T-0353) ----------


def test_a_resource_in_the_back_row_may_enter_first(mini_factory):
    f = mini_factory
    planner, _, second = _planner(f, entries=[(4.5, 2.5)], queue_depth=2)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)
    route = planner.plan(second, f.warehouse, f.workstation, start_tick=1)

    entering = planner.enter(second, f.workstation, now=route.arrival_tick + 1)

    assert entering.ticks == 1
    assert planner.waiting(f.workstation) == [f.agv]
    assert planner.cell_of(f.agv) == (4, 2)
    assert planner.enter(f.agv, f.workstation, now=30) is None


def test_a_waiting_resource_driving_elsewhere_leaves_its_hold(mini_factory):
    f = mini_factory
    planner, shop_floor_map, second = _planner(f, queue_depth=1)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)

    route = planner.plan(f.agv, f.warehouse, f.warehouse, start_tick=20)

    assert route is not None
    assert planner.waiting(f.workstation) == []
    assert _holder(shop_floor_map, route.previous_cell, FAR) is None


def test_a_resource_inside_driving_elsewhere_frees_the_capacity(mini_factory):
    f = mini_factory
    planner, _, second = _planner(f, queue_depth=1)
    planner.plan(f.agv, f.warehouse, f.workstation, start_tick=0)
    planner.enter(f.agv, f.workstation, now=4)

    planner.plan(f.agv, f.warehouse, f.warehouse, start_tick=20)
    planner.plan(second, f.warehouse, f.workstation, start_tick=21)

    assert planner.enter(second, f.workstation, now=40) is not None
