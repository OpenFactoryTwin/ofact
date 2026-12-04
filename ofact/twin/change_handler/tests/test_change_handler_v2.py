# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the ChangeHandlerSimulationV2 (T-0099).

Round trip with real objects: plan-PE -> change handler -> engine (driven by
the SimulationClock) -> actual-PE in the StateModel -> feedback to the
submitting agent.

Example:
    pytest -q ofact/twin/change_handler/tests/test_change_handler_v2.py
"""

import asyncio
from datetime import datetime, timedelta

import pytest

import ofact.twin.state_model.processes as pr
from ofact.env.simulation.v2.claim import BlockingReason
from ofact.env.simulation.v2.events import ExecutionState
from ofact.twin.agent_control_v2.utils.simulation_clock import (
    END_OF_SIMULATION,
    SimulationClock,
)
from ofact.twin.change_handler.change_handler_v2 import ChangeHandlerSimulationV2
from ofact.twin.change_handler.reactions import Action, ProcessExecutionAction

START = datetime(2025, 7, 4, 7, 0)


class _Agent:
    """Submitting agent: records the feedback it receives."""

    def __init__(self):
        self.events = []

    def on_started(self, process_execution, tick):
        self.events.append(("started", process_execution, tick))

    def on_finished(self, process_execution, actual, tick):
        self.events.append(("finished", actual, tick))

    def on_failed(self, process_execution, reason, tick):
        self.events.append(("failed", reason, tick))

    def on_deadlock(self, report, tick):
        self.events.append(("deadlock", len(report), tick))


def _transport(f, origin=None, start_s=0):
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    main_node = f.transport_process.transformation_controller.get_root_nodes()[0]
    start = START + timedelta(seconds=start_s)
    return pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        f.transport_process,
        executed_start_time=start,
        executed_end_time=start + timedelta(seconds=30),
        parts_involved=[(shirt, main_node)],
        resources_used=[(f.agv,)],
        main_resource=f.agv,
        origin=origin or f.warehouse,
        destination=f.workstation,
        resulting_quality=1.0,  # planned quality, required by the consistency check
    )


def _run_until_end(clock):
    """Let the clock advance until the simulation ends (passive observer client)."""

    async def scenario():
        clock.register("observer")
        assert await asyncio.wait_for(clock.wait("observer"), 5) == END_OF_SIMULATION

    asyncio.run(scenario())


@pytest.fixture
def setup(mini_factory):
    clock = SimulationClock(START)
    return (
        mini_factory,
        clock,
        ChangeHandlerSimulationV2(mini_factory.state_model, clock),
    )


def test_submit_stores_plan_and_admits_it_in_the_same_call(setup):
    f, _, change_handler = setup
    plan = _transport(f)
    change_handler.submit(plan, receiver=_Agent())
    assert (
        plan in f.state_model.get_process_executions_list(),
        change_handler.engine.state_of(plan),
    ) == (True, ExecutionState.ADMITTED)


def _printing_without_ink(f, resource=None):
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    main_node = f.print_process.transformation_controller.get_root_nodes()[0]
    return pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        f.print_process,
        executed_start_time=START,
        executed_end_time=START + timedelta(seconds=60),
        parts_involved=[(shirt, main_node)],
        resources_used=[(resource or f.workstation,)],
        main_resource=f.workstation,
        origin=f.workstation,
        destination=f.workstation,
        resulting_quality=1.0,
    )


def test_plan_with_open_dispatched_parts_is_admitted(setup):
    f, _, change_handler = setup
    plan = _printing_without_ink(f)  # the engine picks the ink at start
    change_handler.submit(plan)
    assert change_handler.engine.state_of(plan) is ExecutionState.ADMITTED


def test_plan_missing_more_than_dispatched_entities_is_rejected(setup):
    f, _, change_handler = setup
    plan = _printing_without_ink(f)
    plan._executed_end_time = None  # an attribute no dispatching can fill
    with pytest.raises(ValueError, match="executed_end_time"):
        change_handler.submit(plan)


def test_plan_with_an_open_further_resource_is_admitted(setup):
    f, _, change_handler = setup
    plan = _printing_without_ink(f, resource=f.agv)  # the group is incomplete
    change_handler.submit(plan)
    assert change_handler.engine.state_of(plan) is ExecutionState.ADMITTED


def test_round_trip_reports_start_and_finish_to_the_submitter(setup):
    f, clock, change_handler = setup
    agent = _Agent()
    plan = _transport(f)
    change_handler.submit(plan, receiver=agent)
    _run_until_end(clock)
    assert [(e, t) for e, _, t in agent.events] == [("started", 0), ("finished", 30)]


def test_finished_feedback_carries_the_stored_actual(setup):
    f, clock, change_handler = setup
    agent = _Agent()
    plan = _transport(f)
    change_handler.submit(plan, receiver=agent)
    _run_until_end(clock)
    actual = agent.events[-1][1]
    actuals = f.state_model.get_process_executions_list(
        event_type=pr.ProcessExecution.EventTypes.ACTUAL
    )
    assert (actual.get_plan_process_execution() is plan, actual in actuals) == (
        True,
        True,
    )


def test_failure_is_reported_with_reason(setup):
    f, clock, change_handler = setup
    agent = _Agent()
    plan = _transport(f, origin=f.workstation)  # the shirt is not at the printer
    change_handler.submit(
        plan, receiver=agent, deviation_tolerance_time_delta=timedelta(seconds=5)
    )
    _run_until_end(clock)
    # nothing can move the shirt: the deadlock fails it at once (E-025 F22b)
    assert ("failed", BlockingReason.PART_NOT_AT_ORIGIN, 0) in agent.events


def test_feedback_reaches_only_the_submitting_agent(setup):
    f, clock, change_handler = setup
    submitter, other = _Agent(), _Agent()
    change_handler.submit(_transport(f), receiver=submitter)
    _run_until_end(clock)
    assert (len(submitter.events), other.events) == (2, [])


def test_act_with_process_execution_action_uses_its_interface_behaviour(setup):
    f, clock, change_handler = setup
    agent = _Agent()
    action = ProcessExecutionAction(
        type_=Action.Types.PROCESS_EXECUTION,
        agent_name="agv_agent",
        planned_process_execution=_transport(f),
        env_interface_behaviour=agent,
        ape_subscription=True,
        deviation_tolerance_time_delta=timedelta(minutes=5),
    )
    change_handler.act(action)
    _run_until_end(clock)
    assert [e for e, _, _ in agent.events] == ["started", "finished"]


def test_current_time_follows_the_clock(setup):
    f, clock, change_handler = setup
    change_handler.submit(_transport(f, start_s=12), receiver=_Agent())
    _run_until_end(clock)
    assert change_handler.get_current_time() == START + timedelta(
        seconds=clock.current_tick
    )


def test_time_cannot_be_set_from_outside(setup):
    _, _, change_handler = setup
    with pytest.raises(NotImplementedError):
        change_handler.set_current_time(START)
