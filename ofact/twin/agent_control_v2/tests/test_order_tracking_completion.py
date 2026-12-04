# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of OA tracking, failure handling and completion (T-0108).

Request timing (depth N, anchor), retry on FAILED and the CompletionReport, as
unit tests of ``OrderProgress`` and as full-stack runs with real agents and the
v2 simulation execution on the ``mini_factory``.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_order_tracking_completion.py
"""

import asyncio
from datetime import datetime, timedelta
from itertools import count
from uuid import uuid4

import ofact.twin.agent_control_v2.agents.basic as basic
from ofact.env.simulation.v2.policy import ExecutionPolicy
from ofact.twin.agent_control_v2.agent_context.order import (
    OrderOutcome,
    OrderProgress,
    ValueAddedProcessState,
)
from ofact.twin.agent_control_v2.agents.basic import DigitalTwinAgent
from ofact.twin.agent_control_v2.agents.order import OrderAgent
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.config.agent_config import OrderAgentConfig
from ofact.twin.agent_control_v2.services.stock_provider import StockProvider
from ofact.twin.agent_control_v2.utils.contact_provider import InProcessDirectory
from ofact.twin.agent_control_v2.utils.messaging_models import (
    CompletionReport,
    PriorityChart,
    ValueAddedProcessNode,
)
from ofact.twin.agent_control_v2.utils.simulation_clock import (
    END_OF_SIMULATION,
    SimulationClock,
)
from ofact.twin.change_handler.change_handler_v2 import ChangeHandlerSimulationV2
from ofact.twin.state_model.processes import ProcessExecution
from ofact.twin.state_model.sales import Order

START = datetime(2025, 7, 4, 7, 0)
_ids = count()


def _two_prints() -> PriorityChart:
    return PriorityChart(
        product_configuration_id="print_twice",
        vaps={
            1: ValueAddedProcessNode(id=1, name="print_p", successors=[2]),
            2: ValueAddedProcessNode(id=2, name="print_p", predecessors=[1]),
        },
    )


# ---------- OrderProgress: request timing ----------


def _progress():
    progress = OrderProgress(owner_agent_id="order_agent")
    order_id = uuid4()
    progress.add_record(order_id=order_id, priority_chart=_two_prints(), current_tick=0)
    return progress, order_id


def _first_awarded(progress, order_id, end_tick=60):
    first = progress.get_possible_vaps(order_id, depth_n=1)[0]
    progress.mark_vaps_requested(order_id, {first.instance_id: uuid4()}, 0)
    progress.end_planning_cycle(
        order_id,
        [first.instance_id],
        0,
        expected_end_ticks={first.instance_id: end_tick},
    )
    return first


def _started(instance):
    return instance.started_tick is not None


def test_successor_is_not_requested_ahead_before_the_start(mini_factory):
    progress, order_id = _progress()
    _first_awarded(progress, order_id)
    assert progress.get_possible_vaps(order_id, depth_n=1, is_anchored=_started) == []


def test_start_of_the_predecessor_lets_the_successor_be_requested(mini_factory):
    progress, order_id = _progress()
    first = _first_awarded(progress, order_id)
    progress.mark_vap_started(first.connected_negotiation_id, 5)
    candidates = progress.get_possible_vaps(order_id, depth_n=1, is_anchored=_started)
    assert [c.vap_id for c in candidates] == [2]


def test_depth_zero_requests_only_after_completion(mini_factory):
    progress, order_id = _progress()
    first = _first_awarded(progress, order_id)
    progress.mark_vap_started(first.connected_negotiation_id, 5)
    assert progress.get_possible_vaps(order_id, depth_n=0, is_anchored=_started) == []


def test_window_of_a_request_ahead_starts_at_the_predecessor_end(mini_factory):
    progress, order_id = _progress()
    first = _first_awarded(progress, order_id, end_tick=60)
    progress.mark_vap_started(first.connected_negotiation_id, 5)
    successor = progress.get_possible_vaps(order_id, depth_n=1, is_anchored=_started)[0]
    record = progress.get_record(order_id)
    assert progress.earliest_start_tick(record, successor, now=5) == 60


def _successor_awarded_ahead(progress, order_id):
    first = _first_awarded(progress, order_id)
    progress.mark_vap_started(first.connected_negotiation_id, 5)
    successor = progress.get_possible_vaps(order_id, depth_n=1, is_anchored=_started)[0]
    negotiation_id = uuid4()
    progress.mark_vaps_requested(order_id, {successor.instance_id: negotiation_id}, 5)
    progress.end_planning_cycle(order_id, [successor.instance_id], 5)
    return first, successor, negotiation_id


def test_completed_predecessor_with_successor_in_flight_is_no_deadlock(mini_factory):
    progress, order_id = _progress()
    first, _, _ = _successor_awarded_ahead(progress, order_id)
    progress.set_vap_result(order_id, first.instance_id, True, 60)
    assert progress.get_possible_vaps(order_id, depth_n=1, is_anchored=_started) == []


def test_order_with_both_prints_completed_is_done(mini_factory):
    progress, order_id = _progress()
    first, successor, _ = _successor_awarded_ahead(progress, order_id)
    progress.set_vap_result(order_id, first.instance_id, True, 60)
    progress.set_vap_result(order_id, successor.instance_id, True, 120)
    assert progress.is_finished(order_id).value == "done"


def test_refused_request_ahead_waits_for_its_predecessor_again(mini_factory):
    progress, order_id = _progress()
    first = _first_awarded(progress, order_id)
    progress.mark_vap_started(first.connected_negotiation_id, 5)
    successor = progress.get_possible_vaps(order_id, depth_n=1, is_anchored=_started)[0]
    progress.mark_vaps_requested(order_id, {successor.instance_id: uuid4()}, 5)
    progress.end_planning_cycle(order_id, [], 6, retry_budget=3)
    assert successor.state is ValueAddedProcessState.PENDING


# ---------- OrderProgress: failure ----------


def test_failed_vap_is_eligible_again_within_the_retry_budget(mini_factory):
    progress, order_id = _progress()
    first = _first_awarded(progress, order_id)
    progress.set_vap_result(order_id, first.instance_id, False, 30, retry_budget=1)
    candidates = progress.get_possible_vaps(order_id, depth_n=1)
    assert (first.state, [c.vap_id for c in candidates]) == (
        ValueAddedProcessState.ELIGIBLE,
        [1],
    )


def test_failed_vap_beyond_the_retry_budget_fails_the_order(mini_factory):
    progress, order_id = _progress()
    first = _first_awarded(progress, order_id)
    progress.set_vap_result(order_id, first.instance_id, False, 30, retry_budget=0)
    assert progress.is_finished(order_id).value == "failed"


def test_failed_predecessor_withdraws_the_successor_requested_ahead(mini_factory):
    progress, order_id = _progress()
    first, successor, negotiation_id = _successor_awarded_ahead(progress, order_id)
    progress.set_vap_result(order_id, first.instance_id, False, 30, retry_budget=1)
    withdrawn = progress.withdraw_requested_ahead(
        progress.get_record(order_id), first, 30
    )
    assert (withdrawn, successor.state) == (
        [negotiation_id],
        ValueAddedProcessState.PENDING,
    )


# ---------- full stack: OA + printer RA + simulation execution ----------


class _Requester(DigitalTwinAgent):
    """Stands for the OPA: collects the CompletionReports it receives."""

    def __init__(self, name):
        super().__init__(name)
        self.reports: list[CompletionReport] = []
        self.time_provider.clock.deregister(self.time_provider.client_id)  # passive

    def copy(self):
        return self

    def dispatch(self, msg):
        self.reports.append(CompletionReport.model_validate_json(msg.body))
        return []

    async def stop(self):
        self._withdraw_capabilities()
        await super(DigitalTwinAgent, self).stop()


class _Run:
    def __init__(self, f, clock, requester, requests):
        self.f = f
        self.clock = clock
        self.requester = requester
        self.requests = requests

    def executed_prints(self):
        """(start tick, end tick) of the actual-PEs of print_p, in time order."""
        return sorted(
            (
                self.clock.to_tick(pe.executed_start_time),
                self.clock.to_tick(pe.executed_end_time),
            )
            for pe in self.f.state_model.get_process_executions_list()
            if pe.event_type == ProcessExecution.EventTypes.ACTUAL
            and pe.process.name == "print_p"
        )


def _execute(f, monkeypatch, chart, without_ink=False):
    monkeypatch.setattr(basic, "TIME_PROVIDER_KIND", "in-process")
    monkeypatch.setattr(basic, "CONTACT_PROVIDER_KIND", "in-process")
    clock = SimulationClock(START)
    clock.activate()
    InProcessDirectory().activate()
    StockProvider(f.state_model).activate()
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    f.warehouse.remove_entity(shirt)
    f.workstation.add_entity(shirt)  # main part already at the printer
    if without_ink:  # unavailability: the dispatched ink is missing
        for ink in f.inks:
            f.workstation.remove_entity(ink)
    change_handler = ChangeHandlerSimulationV2(
        f.state_model, clock, policy=ExecutionPolicy(max_delay=timedelta(seconds=60))
    )
    n = next(_ids)
    printer_agent = ResourceAgent(
        f"printer_agent_t0108_{n}",
        resources=[f.workstation],
        processes=[f.print_process],
        state_model=f.state_model,
        change_handler=change_handler,
    )
    requester = _Requester(f"order_pool_agent_t0108_{n}")
    order_agent = OrderAgent(
        f"order_agent_t0108_{n}",
        config=OrderAgentConfig(retry_budget=1, retry_shift=timedelta(seconds=30)),
    )
    order_agent.order = Order(identifier="o", features_requested=[], products=[shirt])
    progress = order_agent.order_progress
    progress.add_record(
        order_id=uuid4(),
        priority_chart=chart,
        current_tick=0,
        requester_id=str(requester.jid),
    )
    requests = []
    original = progress.mark_vaps_requested

    def record_requests(order_id, mapping, tick):
        requests.append(tick)
        original(order_id, mapping, tick)

    progress.mark_vaps_requested = record_requests

    async def scenario():
        clock.register("observer")
        end = clock.wait("observer")
        for agent in (requester, printer_agent, order_agent):
            await agent.start()
        assert await asyncio.wait_for(end, 10) == END_OF_SIMULATION
        for agent in (order_agent, printer_agent, requester):
            await agent.stop()

    try:
        asyncio.run(scenario())
    finally:
        SimulationClock.deactivate()
        InProcessDirectory.deactivate()
        StockProvider.deactivate()
    return _Run(f, clock, requester, requests)


def _print_once():
    return PriorityChart(
        product_configuration_id="print_only",
        vaps={1: ValueAddedProcessNode(id=1, name="print_p")},
    )


def test_executed_order_reports_done_to_the_requester(mini_factory, monkeypatch):
    run = _execute(mini_factory, monkeypatch, _two_prints())
    assert [r.outcome for r in run.requester.reports] == ["DONE"]


def test_successor_is_requested_when_the_first_print_starts(mini_factory, monkeypatch):
    run = _execute(mini_factory, monkeypatch, _two_prints())
    first_start = run.executed_prints()[0][0]
    assert (len(run.requests), run.requests[1]) == (2, first_start)


def test_second_print_is_executed_after_the_first(mini_factory, monkeypatch):
    run = _execute(mini_factory, monkeypatch, _two_prints())
    (_, first_end), (second_start, _) = run.executed_prints()
    assert second_start >= first_end


def test_missing_ink_is_retried_then_reported_failed(mini_factory, monkeypatch):
    run = _execute(mini_factory, monkeypatch, _print_once(), without_ink=True)
    report = run.requester.reports[0]
    assert (len(run.requests), report.outcome, report.reason) == (
        2,  # first request + one retry (retry budget 1)
        "FAILED",
        "print_p: part_not_available",
    )


def test_vap_failed_by_refusals_names_their_reasons():
    from ofact.twin.agent_control_v2.behaviours.order import _DecideState

    progress, order_id = _progress()
    record = progress.get_record(order_id)
    first = progress.get_possible_vaps(order_id, depth_n=1)[0]
    progress.mark_vaps_requested(order_id, {first.instance_id: uuid4()}, 0)
    progress.end_planning_cycle(order_id, [], 1, retry_budget=0)
    _DecideState._record_failure_reason(record, {first.instance_id: ["no_slot"]})
    assert record.failure_reason == "print_p: no_slot"


def test_order_with_a_failed_vap_requests_nothing_more():
    progress, order_id = _progress()
    first = _first_awarded(progress, order_id)
    progress.set_vap_result(order_id, first.instance_id, False, 30, retry_budget=0)
    assert progress.get_possible_vaps(order_id, depth_n=1) == []


# ---------- T-0148: every failed Order names its reason ----------


def _dropped_with_refusal(reason):
    from ofact.twin.agent_control_v2.agent_context.shared import NegotiationProgress
    from ofact.twin.agent_control_v2.utils.messaging_models import ProcessExecutionCFP

    negotiations = NegotiationProgress(owner_agent_id="order_agent")
    cfp = ProcessExecutionCFP(
        subject="print_p",
        cfp_id=uuid4(),
        sender_id="oa@localhost",
        deadline_tick=5,
        preferred_tick_window=(5, 50),
    )
    negotiations.add_record(cfp)
    negotiations.add_refusal(cfp.cfp_id, "ra@localhost", reason)
    negotiations.drop(cfp.cfp_id)
    return negotiations, cfp.cfp_id


def test_refusal_reasons_survive_a_dropped_negotiation():
    from ofact.twin.agent_control_v2.behaviours.order import _refusal_reasons

    negotiations, negotiation_id = _dropped_with_refusal("no_supply")
    assert _refusal_reasons(negotiations, negotiation_id) == ["no_supply"]


def test_dropped_refusal_reasons_are_read_once():
    from ofact.twin.agent_control_v2.behaviours.order import _refusal_reasons

    negotiations, negotiation_id = _dropped_with_refusal("no_supply")
    _refusal_reasons(negotiations, negotiation_id)
    assert _refusal_reasons(negotiations, negotiation_id) == []


def test_deadlocked_order_fails_with_a_reason():
    progress = OrderProgress(owner_agent_id="order_agent")
    order_id = uuid4()
    cyclic = PriorityChart(
        product_configuration_id="cycle",
        vaps={
            1: ValueAddedProcessNode(id=1, name="a", predecessors=[2], successors=[2]),
            2: ValueAddedProcessNode(id=2, name="b", predecessors=[1], successors=[1]),
        },
    )
    progress.add_record(order_id=order_id, priority_chart=cyclic, current_tick=0)
    record = progress.get_record(order_id)
    assert (progress.is_finished(order_id), bool(record.failure_reason)) == (
        OrderOutcome.FAILED,
        True,
    )


# ---------- ADR 0029: capacity refusals do not use the retry budget ----------


def _refused_once(waiting: bool):
    progress, order_id = _progress()
    first = progress.get_possible_vaps(order_id, depth_n=1)[0]
    progress.mark_vaps_requested(order_id, {first.instance_id: uuid4()}, 0)
    progress.end_planning_cycle(
        order_id,
        [],
        1,
        retry_budget=0,
        waiting_instance_ids={first.instance_id} if waiting else None,
    )
    return first


def test_capacity_refusal_keeps_the_vap_eligible_beyond_the_retry_budget():
    first = _refused_once(waiting=True)
    assert (first.state, first.postponed_attempts) == (
        ValueAddedProcessState.ELIGIBLE,
        0,
    )


def test_other_refusal_still_uses_the_retry_budget():
    assert _refused_once(waiting=False).state == ValueAddedProcessState.FAILED


# ---------- ADR 0029 rule 4: optimal estimate of the remaining order duration ----------


def test_remaining_duration_is_the_longest_path_of_the_open_vaps():
    progress, order_id = _progress()
    assert progress.remaining_duration_ticks(order_id, {"print_p": 10}, now=0) == 20


def test_remaining_duration_counts_an_executing_vap_until_its_expected_end():
    progress, order_id = _progress()
    _first_awarded(progress, order_id, end_tick=60)
    assert progress.remaining_duration_ticks(order_id, {"print_p": 10}, now=56) == 14


def test_a_waiting_order_counts_until_its_next_request():
    progress, order_id = _progress()
    progress.get_record(order_id).next_request_tick = 100
    assert progress.remaining_duration_ticks(order_id, {"print_p": 10}, now=0) == 120


def test_after_an_awarded_vap_the_next_waits_for_the_next_request():
    progress, order_id = _progress()
    _first_awarded(progress, order_id, end_tick=60)
    progress.get_record(order_id).next_request_tick = 100
    assert progress.remaining_duration_ticks(order_id, {"print_p": 10}, now=56) == 54


def test_remaining_duration_drops_completed_vaps():
    progress, order_id = _progress()
    first = _first_awarded(progress, order_id)
    progress.set_vap_result(order_id, first.instance_id, True, 30)
    assert progress.remaining_duration_ticks(order_id, {"print_p": 10}, now=30) == 10
