# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the optional route gate of the v2 simulation execution (T-0339).

Plan-PEs are ``PlanView`` objects of ``mini_factory`` transports on a 5 x 5 cell
map: the warehouse exit lies left (row 2), the printer entry right; the printer
exit lies at the bottom and the warehouse entry at the top (column 2).

Example:
    pytest -q ofact/env/simulation/v2/tests/test_route_gate.py
"""

from datetime import datetime, timedelta

import ofact.twin.state_model.entities as ent
from ofact.env.simulation.v2.claim import BlockingReason, RouteGate
from ofact.env.simulation.v2.engine import SimulationExecution
from ofact.env.simulation.v2.events import (
    DispatchedResource,
    ExecutionState,
    PlannedPart,
    PlanView,
)
from ofact.env.simulation.v2.failures import ResourceFailureClock
from ofact.env.simulation.v2.ledgers import Ledgers
from ofact.env.simulation.v2.routing import RoutePlanner
from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
from ofact.twin.path_planning.classes import (
    AGV,
    ShopFloorMap,
    SimulationParameters,
    TrajectoryPoint,
    Zone,
)
from ofact.twin.state_model.probabilities import SingleValueDistribution
from ofact.twin.state_model.resource_models import ResourceFailureModel

START = datetime(2025, 7, 4, 7, 0)
CLOCK = SimulationClock(START)
EXPECTED_TICKS = 30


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

    def on_resource_failed(self, failure, tick):
        self.events.append(("resource_failed", failure.resource, tick))

    def on_resource_repaired(self, failure, tick):
        self.events.append(("repaired", failure.resource, tick))

    def of(self, plan):
        return [(e, tick) for e, p, tick in self.events if p is plan]


class _Expected:
    def ticks(self, plan):
        return EXPECTED_TICKS


class _Run:
    def __init__(self, factory, routed=True, wall=False, failure_clock=None):
        self.factory = factory
        self.second = ent.ActiveMovingResource(
            "agv_2", factory.agv.entity_type, storage_places={}
        )
        vehicles = {
            factory.agv: AGV("a", 1.0, 0, position=TrajectoryPoint(0.5, 0.5, 0)),
            self.second: AGV("b", 1.0, 0, position=TrajectoryPoint(4.5, 4.5, 0)),
        }
        self.map = ShopFloorMap(
            zones=[Zone("floor", (0, 4, 0, 4))],
            vehicles=list(vehicles.values()),
            obstacles=[Zone("wall", (3, 3, 0, 4))] if wall else [],
            map_size=(4, 4),
            sim_parameter=SimulationParameters(load_time=0, unload_time=0),
        )
        self.planner = RoutePlanner(
            self.map,
            vehicles,
            exit_spots={
                factory.warehouse: [(0.5, 2.5)],
                factory.workstation: [(2.5, 0.5)],
            },
            entry_spots={
                factory.workstation: [(4.5, 2.5)],
                factory.warehouse: [(2.5, 4.5)],
            },
            horizon=20,
        )
        self.feedback = _Recorder()
        self.engine = SimulationExecution(
            Ledgers.from_state_model(factory.state_model),
            time=CLOCK,
            feedback=self.feedback,
            duration_model=_Expected(),
            plan_reader=lambda plan: plan,
            failure_clock=failure_clock,
            route_planner=self.planner if routed else None,
        )

    def transport(self, resource, shirt, start_s=0, reverse=False, **kw):
        f = self.factory
        origin, destination = f.warehouse, f.workstation
        if reverse:
            origin, destination = destination, origin
        plan = PlanView(
            planned_start=START + timedelta(seconds=start_s),
            exclusive_resources=(resource,) if resource is not None else (),
            parts=(PlannedPart(shirt),),
            origin=origin,
            destination=destination,
            is_transport=True,
            **kw,
        )
        self.engine.execute_process_execution(plan)
        return plan

    def reservations(self):
        return sum(len(c.reservation) for c in self.map.cell_lookup.values())


def _shirts(f):
    return sorted(f.shirts, key=lambda s: s.identification)


def test_routed_transport_takes_its_duration_from_the_route(mini_factory):
    run = _Run(mini_factory)
    plan = run.transport(mini_factory.agv, _shirts(mini_factory)[0])

    run.engine.run_until(40)

    assert run.feedback.of(plan) == [("started", 0), ("finished", 4)]


def test_without_route_planner_the_expected_duration_is_kept(mini_factory):
    run = _Run(mini_factory, routed=False)
    plan = run.transport(mini_factory.agv, _shirts(mini_factory)[0])

    run.engine.run_until(40)

    assert run.feedback.of(plan) == [("started", 0), ("finished", EXPECTED_TICKS)]
    assert run.reservations() == 0


def test_transport_that_is_no_shop_floor_transport_gets_no_route(mini_factory):
    run = _Run(mini_factory)
    plan = PlanView(
        planned_start=START,
        exclusive_resources=(mini_factory.agv,),
        parts=(PlannedPart(_shirts(mini_factory)[0]),),
        origin=mini_factory.warehouse,
        destination=mini_factory.workstation,
    )
    run.engine.execute_process_execution(plan)

    run.engine.run_until(40)

    assert run.feedback.of(plan) == [("started", 0), ("finished", EXPECTED_TICKS)]


def test_crossing_transport_waits_for_the_route_reserved_first(mini_factory):
    run = _Run(mini_factory)
    first, second = _shirts(mini_factory)
    plan_a = run.transport(mini_factory.agv, first)
    plan_b = run.transport(run.second, second, reverse=True)

    run.engine.run_until(40)

    assert run.feedback.of(plan_a) == [("started", 0), ("finished", 4)]
    assert run.feedback.of(plan_b) == [("started", 0), ("finished", 5)]


def test_transport_without_route_waits_route_blocked_and_retries(mini_factory):
    run = _Run(mini_factory)
    first, second = _shirts(mini_factory)
    run.transport(mini_factory.agv, first)
    plan = run.transport(run.second, second)

    run.engine.run_until(0)

    assert run.engine.state_of(plan) is ExecutionState.BLOCKED
    assert run.engine.blocking_reason(plan) is BlockingReason.ROUTE_BLOCKED
    run.engine.run_until(40)
    assert run.feedback.of(plan) == [("started", 5), ("finished", 9)]


def test_walled_in_destination_runs_without_route(mini_factory):
    run = _Run(mini_factory, wall=True)
    plan = run.transport(mini_factory.agv, _shirts(mini_factory)[0])

    run.engine.run_until(40)

    assert run.feedback.of(plan) == [("started", 0), ("finished", EXPECTED_TICKS)]
    assert run.reservations() == 0
    assert len(run.planner.warnings) == 1


def test_cancelled_blocked_transport_leaves_no_reservations(mini_factory):
    run = _Run(mini_factory)
    first, second = _shirts(mini_factory)
    run.transport(mini_factory.agv, first)
    run.engine.run_until(0)
    reserved_by_first = run.reservations()
    plan = run.transport(run.second, second)
    run.engine.run_until(0)

    assert run.engine.blocking_reason(plan) is BlockingReason.ROUTE_BLOCKED
    assert run.engine.cancel(plan)
    assert run.reservations() == reserved_by_first


def test_undo_of_a_claimed_route_gate_releases_its_reservations(mini_factory):
    run = _Run(mini_factory)
    gate = RouteGate(
        run.planner,
        mini_factory.warehouse,
        mini_factory.workstation,
        resource=mini_factory.agv,
    )

    assert gate.try_claim(None, now=3)
    assert run.reservations() == 5
    gate.undo(None)
    assert run.reservations() == 0
    assert gate.route is None


def test_dispatched_active_moving_resource_is_routed(mini_factory):
    run = _Run(mini_factory)
    plan = run.transport(
        None,
        _shirts(mini_factory)[0],
        dispatched_resources=(DispatchedResource(mini_factory.agv.entity_type),),
    )

    run.engine.run_until(40)

    assert run.feedback.of(plan) == [("started", 0), ("finished", 4)]
    assert run.reservations() == 5


def _failure_clock(f):
    model = ResourceFailureModel(
        SingleValueDistribution(2), SingleValueDistribution(10)
    )
    return ResourceFailureClock({f.agv: model}, seed=1, to_ticks=CLOCK.to_ticks)


def test_unrouted_transport_is_paused_by_the_failure(mini_factory):
    run = _Run(mini_factory, routed=False, failure_clock=_failure_clock(mini_factory))
    plan = run.transport(mini_factory.agv, _shirts(mini_factory)[0])

    run.engine.run_until(EXPECTED_TICKS)

    assert run.feedback.of(plan) == [("started", 0)]
    assert [e for e in run.feedback.events if e[0] == "resource_failed"]


def test_failure_due_on_the_route_happens_at_the_arrival(mini_factory):
    run = _Run(mini_factory, failure_clock=_failure_clock(mini_factory))
    plan = run.transport(mini_factory.agv, _shirts(mini_factory)[0])

    run.engine.run_until(40)

    assert run.feedback.of(plan) == [("started", 0), ("finished", 14)]
    assert [(e, t) for e, _, t in run.feedback.events if e != "started"] == [
        ("resource_failed", 4),
        ("repaired", 14),
        ("finished", 14),
    ]
