# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the v2 simulation execution engine core (T-0097).

Plan-PEs are given as ``PlanView`` objects (``plan_reader`` = identity) built from
real StateModel entities of the ``mini_factory`` fixture.

Example:
    pytest -q ofact/env/simulation/v2/tests/test_engine.py
"""

from datetime import datetime, timedelta

import pytest

from ofact.env.simulation.v2.claim import BlockingReason
from ofact.env.simulation.v2.engine import SimulationExecution
from ofact.env.simulation.v2.events import ExecutionState, PlannedPart, PlanView
from ofact.env.simulation.v2.failures import ResourceFailureClock
from ofact.env.simulation.v2.ledgers import Ledgers
from ofact.env.simulation.v2.policy import ExecutionPolicy, FailurePolicy, StartMode
from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
from ofact.twin.state_model.probabilities import SingleValueDistribution
from ofact.twin.state_model.resource_models import ResourceFailureModel

START = datetime(2025, 7, 4, 7, 0)
CLOCK = SimulationClock(START)  # 1 tick = 1 s


class _Recorder:
    """Records the engine feedback as (event, plan, detail, tick)."""

    def __init__(self):
        self.events = []

    def on_started(self, process_execution, tick):
        self.events.append(("started", process_execution, None, tick))

    def on_finished(self, process_execution, actual, tick):
        self.events.append(("finished", process_execution, None, tick))

    def on_failed(self, process_execution, reason, tick):
        self.events.append(("failed", process_execution, reason, tick))

    def on_deadlock(self, report, tick):
        self.events.append(("deadlock", None, report, tick))

    def on_resource_failed(self, failure, tick):
        self.events.append(("resource_failed", failure.resource, None, tick))

    def on_resource_repaired(self, failure, tick):
        self.events.append(("repaired", failure.resource, None, tick))

    def of(self, plan):
        return [(e, tick) for e, p, _, tick in self.events if p is plan]


class _Durations:
    """Duration per plan in ticks."""

    def __init__(self):
        self.ticks_by_plan = {}

    def ticks(self, plan):
        return self.ticks_by_plan[id(plan)]


class _Unavailable:
    """Resource availability source: given resources are unavailable until a tick."""

    def __init__(self, until_by_resource):
        self.until_by_resource = until_by_resource

    def unavailable_until(self, resource, tick):
        until = self.until_by_resource.get(resource)
        return until if until is not None and until > tick else None


class _Run:
    def __init__(self, factory, availability=None, failure_clock=None, **policy):
        self.factory = factory
        self.ledgers = Ledgers.from_state_model(factory.state_model)
        self.feedback = _Recorder()
        self.durations = _Durations()
        self.engine = SimulationExecution(
            self.ledgers,
            time=CLOCK,
            feedback=self.feedback,
            duration_model=self.durations,
            availability=availability,
            policy=ExecutionPolicy(**policy),
            plan_reader=lambda plan: plan,
            failure_clock=failure_clock,
        )

    def transport(self, shirt, start_s, duration, origin=None, destination=None, **kw):
        """AGV moves a shirt (default warehouse -> printer)."""
        f = self.factory
        plan = PlanView(
            planned_start=START + timedelta(seconds=start_s),
            exclusive_resources=(f.agv,),
            parts=(PlannedPart(shirt),),
            origin=origin or f.warehouse,
            destination=destination or f.workstation,
        )
        return self.submit(plan, duration, **kw)

    def load(self, shirt, start_s, duration, **kw):
        """The printer pulls a shirt from the warehouse into its buffer (no AGV)."""
        f = self.factory
        plan = PlanView(
            planned_start=START + timedelta(seconds=start_s),
            exclusive_resources=(f.workstation,),
            parts=(PlannedPart(shirt),),
            origin=f.warehouse,
            destination=f.workstation,
        )
        return self.submit(plan, duration, **kw)

    def unload(self, shirt, start_s, duration, **kw):
        """The printer puts a shirt back into the warehouse (no AGV)."""
        f = self.factory
        plan = PlanView(
            planned_start=START + timedelta(seconds=start_s),
            exclusive_resources=(f.workstation,),
            parts=(PlannedPart(shirt),),
            origin=f.workstation,
            destination=f.warehouse,
        )
        return self.submit(plan, duration, **kw)

    def print_(self, shirt, start_s, duration, **kw):
        """Printer prints a shirt that is at the printer (no move)."""
        f = self.factory
        plan = PlanView(
            planned_start=START + timedelta(seconds=start_s),
            exclusive_resources=(f.workstation,),
            parts=(PlannedPart(shirt),),
            origin=f.workstation,
            destination=f.workstation,
        )
        return self.submit(plan, duration, **kw)

    def submit(self, plan, duration, tolerance=None):
        self.durations.ticks_by_plan[id(plan)] = duration
        self.engine.execute_process_execution(
            plan, deviation_tolerance_time_delta=tolerance
        )
        return plan

    def run(self, until):
        self.engine.run_until(until)
        return self.feedback


@pytest.fixture
def run(mini_factory):
    return _Run(mini_factory)


def _shirts(run):
    return sorted(run.factory.shirts, key=lambda s: s.identification)


def _failed_reasons(run, plan):
    return [d for e, p, d, _ in run.feedback.events if p is plan and e == "failed"]


# ---------- start and finish ----------


def test_free_plan_starts_at_planned_start_and_finishes_after_duration(run):
    plan = run.transport(_shirts(run)[0], start_s=5, duration=3)
    assert run.run(20).of(plan) == [("started", 5), ("finished", 8)]


def test_plan_without_predecessor_never_starts_before_planned_start(run):
    plan = run.transport(_shirts(run)[0], start_s=5, duration=3)
    run.run(4)
    assert run.engine.state_of(plan) is ExecutionState.ADMITTED


def test_finished_transport_moves_part_to_destination(run):
    shirt = _shirts(run)[0]
    run.transport(shirt, start_s=0, duration=2)
    run.run(5)
    assert run.ledgers.material.location(shirt) is run.factory.workstation


def test_next_event_tick_is_the_next_planned_start(run):
    run.transport(_shirts(run)[0], start_s=7, duration=1)
    assert run.engine.next_event_tick() == 7


def test_queue_is_empty_after_all_plans_finished(run):
    run.transport(_shirts(run)[0], start_s=0, duration=2)
    run.run(10)
    assert run.engine.planned_events_queue_empty()


# ---------- planned order per entity ----------


def test_successor_on_resource_starts_when_predecessor_finished(run):
    first, second = _shirts(run)
    run.transport(first, start_s=0, duration=3)
    plan = run.transport(second, start_s=1, duration=1, destination=run.factory.agv)
    assert run.run(10).of(plan) == [("started", 3), ("finished", 4)]


def test_waiting_successor_names_predecessor_as_reason(run):
    first, second = _shirts(run)
    run.transport(first, start_s=0, duration=3)
    plan = run.transport(second, start_s=1, duration=1, destination=run.factory.agv)
    run.run(2)
    assert run.engine.blocking_reason(plan) is BlockingReason.PREDECESSOR_NOT_FINISHED


def test_later_planned_plan_does_not_overtake_on_free_resource(run):
    first, second = _shirts(run)
    run.load(first, start_s=0, duration=4)  # shirt reaches the printer at 4
    run.transport(  # AGV takes it back: waits for the shirt (planned 1)
        first,
        start_s=1,
        duration=1,
        origin=run.factory.workstation,
        destination=run.factory.warehouse,
    )
    later = run.transport(second, start_s=2, duration=1, destination=run.factory.agv)
    assert run.run(20).of(later) == [("started", 5), ("finished", 6)]


def test_part_follows_its_planned_processes_in_order(run):
    shirt = _shirts(run)[0]
    run.transport(shirt, start_s=0, duration=3)
    printing = run.print_(shirt, start_s=1, duration=2)
    assert run.run(10).of(printing) == [("started", 3), ("finished", 5)]


def test_plan_order_against_physical_flow_is_reported_as_deadlock(run):
    shirt = _shirts(run)[0]
    run.print_(shirt, start_s=0, duration=2)  # planned before its transport
    run.transport(shirt, start_s=1, duration=3)
    reasons = [e[2] for e in run.run(10).events if e[0] == "deadlock"][0]
    assert [r for _, r in reasons] == [
        BlockingReason.PART_NOT_AT_ORIGIN,
        BlockingReason.PREDECESSOR_NOT_FINISHED,
    ]


# ---------- start mode ----------


def test_successor_is_pulled_forward_when_predecessor_finishes_early(run):
    first, second = _shirts(run)
    run.transport(first, start_s=0, duration=2)
    plan = run.transport(second, start_s=10, duration=1, destination=run.factory.agv)
    assert run.run(20).of(plan)[0] == ("started", 2)


def test_as_planned_mode_waits_for_planned_start(mini_factory):
    run = _Run(mini_factory, start_mode=StartMode.AS_PLANNED)
    first, second = _shirts(run)
    run.transport(first, start_s=0, duration=2)
    plan = run.transport(second, start_s=10, duration=1, destination=mini_factory.agv)
    assert run.run(20).of(plan)[0] == ("started", 10)


def test_pull_forward_is_limited_by_max_pull_forward(mini_factory):
    run = _Run(mini_factory, max_pull_forward=timedelta(seconds=3))
    first, second = _shirts(run)
    run.transport(first, start_s=0, duration=2)
    plan = run.transport(second, start_s=10, duration=1, destination=mini_factory.agv)
    assert run.run(20).of(plan)[0] == ("started", 7)


# ---------- other unavailabilities ----------


def test_transport_into_full_buffer_waits_until_slot_is_freed(mini_factory):
    run = _Run(mini_factory, start_mode=StartMode.AS_PLANNED)  # no pull forward here
    first, second = _shirts(run)
    run.transport(first, start_s=0, duration=1)  # fills the 1-slot buffer at tick 1
    blocked = run.transport(second, start_s=2, duration=1)
    run.unload(first, start_s=5, duration=1)  # frees the slot at tick 5
    run.run(3)
    reason = run.engine.blocking_reason(blocked)
    assert (reason, run.run(20).of(blocked)) == (
        BlockingReason.STORAGE_FULL,
        [("started", 5), ("finished", 6)],
    )


def test_resource_outside_working_time_starts_when_available(mini_factory):
    run = _Run(mini_factory, availability=_Unavailable({mini_factory.agv: 7}))
    plan = run.transport(_shirts(run)[0], start_s=2, duration=1)
    assert run.run(20).of(plan) == [("started", 7), ("finished", 8)]


# ---------- failures ----------


def test_waiting_for_a_predecessor_does_not_use_up_the_tolerance(run):
    first, second = _shirts(run)
    run.transport(first, start_s=0, duration=5)
    plan = run.transport(
        second,
        start_s=1,
        duration=1,
        destination=run.factory.agv,
        tolerance=timedelta(seconds=2),
    )
    assert run.run(10).of(plan) == [("started", 5), ("finished", 6)]


def test_tolerance_counts_again_once_the_predecessor_is_finished(mini_factory):
    run = _Run(mini_factory, availability=_Unavailable({mini_factory.workstation: 20}))
    first, _ = _shirts(run)
    run.transport(first, start_s=0, duration=5)
    plan = run.print_(first, start_s=1, duration=1, tolerance=timedelta(seconds=2))
    run.run(30)
    assert (run.feedback.of(plan), _failed_reasons(run, plan)) == (
        [("failed", 7)],
        [BlockingReason.RESOURCE_NOT_AVAILABLE],
    )


def test_no_failure_by_delay_without_a_configured_limit(run):
    first, second = _shirts(run)
    run.transport(first, start_s=0, duration=500)
    plan = run.transport(second, start_s=1, duration=1, destination=run.factory.agv)
    assert run.run(1000).of(plan) == [("started", 500), ("finished", 501)]


def test_deadlock_is_reported_once_when_only_blocked_plans_remain(run):
    shirt = _shirts(run)[0]
    run.print_(shirt, start_s=0, duration=1)  # shirt never reaches the printer
    run.run(5)
    run.run(6)
    deadlocks = [e for e in run.feedback.events if e[0] == "deadlock"]
    assert len(deadlocks) == 1 and deadlocks[0][2][0][1] is (
        BlockingReason.PART_NOT_AT_ORIGIN
    )


def _failing_head_and_successor(run):
    """AGV order: a transport whose shirt is not at its origin, then a free one."""
    first, second = _shirts(run)
    failing = run.transport(
        first,
        start_s=0,
        duration=1,
        origin=run.factory.workstation,
        destination=run.factory.warehouse,
        tolerance=timedelta(seconds=2),
    )
    successor = run.transport(
        second, start_s=1, duration=1, destination=run.factory.agv
    )
    return failing, successor


def test_failed_predecessor_lets_successor_advance_by_default(run):
    _, successor = _failing_head_and_successor(run)
    assert run.run(10).of(successor) == [("started", 2), ("finished", 3)]


def test_hold_policy_keeps_successor_waiting_after_failure(mini_factory):
    run = _Run(mini_factory, failure_policy=FailurePolicy.HOLD)
    _, successor = _failing_head_and_successor(run)
    run.run(10)
    assert run.engine.blocking_reason(successor) is (
        BlockingReason.PREDECESSOR_NOT_FINISHED
    )


def test_replacement_takes_over_the_held_position(mini_factory):
    run = _Run(mini_factory, failure_policy=FailurePolicy.HOLD)
    failing, successor = _failing_head_and_successor(run)
    run.run(4)
    replacement = PlanView(
        planned_start=START + timedelta(seconds=5),
        exclusive_resources=(mini_factory.agv,),
        parts=(PlannedPart(_shirts(run)[0]),),
        origin=mini_factory.warehouse,
        destination=mini_factory.workstation,
    )
    run.durations.ticks_by_plan[id(replacement)] = 1
    run.engine.replace(failing, replacement)
    run.run(20)
    assert (run.feedback.of(replacement), run.feedback.of(successor)[0]) == (
        [("started", 5), ("finished", 6)],
        ("started", 6),
    )


def test_hold_override_applies_only_to_its_resource(mini_factory):
    run = _Run(
        mini_factory, failure_policy_overrides={mini_factory.agv: FailurePolicy.HOLD}
    )
    _, successor = _failing_head_and_successor(run)
    run.run(10)
    assert run.engine.state_of(successor) is ExecutionState.BLOCKED


def test_cancelling_a_failed_plan_releases_its_held_position(mini_factory):
    run = _Run(mini_factory, failure_policy=FailurePolicy.HOLD)
    failing, successor = _failing_head_and_successor(run)
    run.run(4)
    run.engine.cancel(failing)
    run.run(10)
    assert run.feedback.of(successor) == [("started", 4), ("finished", 5)]


# ---------- cancel and shift ----------


def test_cancelled_plan_never_starts(run):
    plan = run.transport(_shirts(run)[0], start_s=3, duration=1)
    run.engine.cancel(plan)
    assert run.run(10).of(plan) == []


def test_running_plan_cannot_be_cancelled(run):
    plan = run.transport(_shirts(run)[0], start_s=0, duration=5)
    run.run(1)
    assert run.engine.cancel(plan) is False


def test_shifted_plan_starts_at_new_planned_start(run):
    plan = run.transport(_shirts(run)[0], start_s=2, duration=1)
    run.engine.shift(plan, START + timedelta(seconds=6))
    assert run.run(20).of(plan) == [("started", 6), ("finished", 7)]


def test_shift_keeps_the_planned_order(run):
    first, second = _shirts(run)
    earlier = run.transport(first, start_s=0, duration=2)
    later = run.transport(second, start_s=1, duration=1, destination=run.factory.agv)
    run.engine.shift(earlier, START + timedelta(seconds=5))
    assert run.run(20).of(later)[0] == ("started", 7)


def test_running_plan_cannot_be_shifted(run):
    plan = run.transport(_shirts(run)[0], start_s=0, duration=5)
    run.run(1)
    assert run.engine.shift(plan, START + timedelta(seconds=9)) is False


# ---------- zero durations and order ----------


def test_zero_duration_plans_on_one_part_run_in_planned_order_within_one_tick(run):
    shirt = _shirts(run)[0]
    run.transport(shirt, start_s=4.7, duration=0)  # submitted first, planned later
    run.submit(  # switch decision at the warehouse, zero duration, planned earlier
        PlanView(
            planned_start=START + timedelta(seconds=4.2),
            exclusive_resources=(run.factory.warehouse,),
            parts=(PlannedPart(shirt),),
            origin=run.factory.warehouse,
        ),
        duration=0,
    )
    run.run(10)
    order = [
        (e, p.exclusive_resources[0].name, t) for e, p, _, t in run.feedback.events
    ]
    assert order == [
        ("started", "warehouse", 5),
        ("finished", "warehouse", 5),
        ("started", "agv", 5),
        ("finished", "agv", 5),
    ]


def test_zero_time_loop_guard_raises(mini_factory):
    run = _Run(mini_factory)
    run.engine._same_tick_factor = 0
    run.transport(_shirts(run)[0], start_s=0, duration=0)
    with pytest.raises(RuntimeError):
        run.run(1)


def test_same_input_gives_identical_event_log(mini_factory):
    def events():
        run = _Run(mini_factory)
        first, second = _shirts(run)
        run.transport(first, start_s=0, duration=2)
        run.transport(second, start_s=0, duration=2, destination=mini_factory.agv)
        return [(e, p.parts[0].part.name, t) for e, p, _, t in run.run(20).events]

    assert events() == events()


# ---------- resource failures (ADR 0036) ----------


def _failing(factory, *resources, time_to_failure=4, repair=10):
    """Run whose resources fail after ``time_to_failure`` s of operation."""
    model = ResourceFailureModel(
        SingleValueDistribution(time_to_failure), SingleValueDistribution(repair)
    )
    clock = ResourceFailureClock(
        {resource: model for resource in resources}, seed=1, to_ticks=CLOCK.to_ticks
    )
    return _Run(factory, failure_clock=clock)


def _store(run, shirt, start_s, duration):
    """The AGV moves a shirt within the warehouse (no buffer limit involved)."""
    f = run.factory
    return run.transport(
        shirt, start_s, duration, origin=f.warehouse, destination=f.warehouse
    )


def test_failure_pauses_the_running_process_execution(mini_factory):
    run = _failing(mini_factory, mini_factory.agv)
    plan = _store(run, _shirts(run)[0], start_s=0, duration=6)

    assert run.run(30).of(plan) == [("started", 0), ("finished", 16)]


def test_failure_and_repair_end_are_reported(mini_factory):
    run = _failing(mini_factory, mini_factory.agv)
    _store(run, _shirts(run)[0], start_s=0, duration=6)

    assert run.run(30).of(mini_factory.agv) == [
        ("resource_failed", 4),
        ("repaired", 14),
    ]


def test_paused_resource_starts_nothing_else(mini_factory):
    run = _failing(mini_factory, mini_factory.agv)
    shirts = _shirts(run)
    _store(run, shirts[0], start_s=0, duration=6)
    waiting = _store(run, shirts[1], start_s=5, duration=2)

    assert run.run(30).of(waiting)[0] == ("started", 16)


def test_failure_pauses_all_participating_resources(mini_factory):
    f = mini_factory
    run = _failing(f, f.workstation)
    joint = PlanView(
        planned_start=START,
        exclusive_resources=(f.workstation, f.agv),
        parts=(),
        origin=None,
        destination=None,
    )
    run.submit(joint, 6)
    waiting = _store(run, _shirts(run)[0], start_s=5, duration=1)

    assert run.run(30).of(waiting)[0] == ("started", 16)


def test_resource_without_failure_model_is_not_paused(mini_factory):
    run = _failing(mini_factory, mini_factory.workstation)
    plan = _store(run, _shirts(run)[0], start_s=0, duration=6)

    assert run.run(30).of(plan) == [("started", 0), ("finished", 6)]
