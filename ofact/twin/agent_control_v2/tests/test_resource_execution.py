# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of RA Block 5, execution through the simulation execution (T-0107).

A committed booking becomes plan-PE(s) (one per transport chain step), submitted to
``ChangeHandlerSimulationV2``; its ``ExecutionFeedback`` updates the local schedule
and is reported to the OrderAgent as STARTED / FINISHED / FAILED. Uses the real
``mini_factory`` and real agents.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_resource_execution.py
"""

import asyncio
from datetime import datetime, timedelta
from itertools import count
from uuid import uuid4

import pytest

import ofact.twin.agent_control_v2.agents.basic as basic
from ofact.env.simulation.v2.claim import BlockingReason
from ofact.env.simulation.v2.events import ExecutionState
from ofact.twin.agent_control_v2.agent_context.resource import (
    ScheduledProcessExecutionState,
)
from ofact.twin.agent_control_v2.agents.order import OrderAgent
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.behaviours.resource import (
    ResourceCFPResponder,
    ResourceProposalReaction,
)
from ofact.twin.agent_control_v2.config.agent_config import OrderAgentConfig
from ofact.twin.agent_control_v2.services.execution_planning import (
    build_plan_process_executions,
    plan_process_executions_of_commitment,
)
from ofact.twin.agent_control_v2.services.stock_provider import StockProvider
from ofact.twin.agent_control_v2.utils.contact_provider import InProcessDirectory
from ofact.twin.agent_control_v2.utils.messaging_models import (
    PriorityChart,
    ProcessExecutionCFP,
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


def _shirt(f):
    return sorted(f.shirts, key=lambda s: s.identification)[0]


@pytest.fixture
def clock():
    clock = SimulationClock(START)
    clock.activate()
    yield clock
    SimulationClock.deactivate()


def _agv_agent(f, change_handler=None):
    return ResourceAgent(
        f"agv_agent_t0107_{next(_ids)}",
        resources=[f.agv],
        processes=f.state_model.get_all_processes(),
        state_model=f.state_model,
        change_handler=change_handler,
    )


def _committed_transport(f, agent):
    cfp = ProcessExecutionCFP(
        subject="transport_p",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        preferred_tick_window=(5, 500),
        main_part_id=_shirt(f).identification,
        origin_id=f.warehouse.identification,
        destination_id=f.workstation.identification,
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder = ResourceCFPResponder()
    responder.agent = agent
    assert responder.eval_cfp_fn(cfp) is True
    responder.build_proposal_fn(cfp)
    reaction = ResourceProposalReaction()
    reaction.agent = agent
    reaction.handle_accepted(cfp, proposal=None)
    return cfp


def _plan_pes(f, agent, cfp):
    cfp_id = str(cfp.cfp_id)
    return build_plan_process_executions(
        agent.process_capabilities["transport_p"],
        agent.transport_chains[cfp_id],
        agent.local_schedule.find_process_execution_by_cfp(cfp_id),
        main_part=_shirt(f),
        origin=f.warehouse,
        destination=f.workstation,
        time=agent.time_provider,
    )


def _booking(agent, cfp):
    return agent.local_schedule.find_process_execution_by_cfp(str(cfp.cfp_id))


# ---------- plan_process_executions_of_commitment ----------


def _commitment_plan(f, agent, cfp, bound_order_id):
    cfp_id = str(cfp.cfp_id)
    return plan_process_executions_of_commitment(
        agent.process_capabilities["transport_p"],
        agent.transport_chains[cfp_id],
        _booking(agent, cfp),
        resource=f.agv,
        origin=f.warehouse,
        destination=f.workstation,
        carrier_location=None,
        chain_end=None,
        branch_carrier=None,
        order_carrier=None,
        main_part=_shirt(f),
        order=None,
        time=agent.time_provider,
        bound_order_id=bound_order_id,
        related_order_id="order_1",
    )


def test_chain_ending_in_drop_off_ends_the_binding_of_its_order(mini_factory, clock):
    agent = _agv_agent(mini_factory)
    cfp = _committed_transport(mini_factory, agent)
    plan = _commitment_plan(mini_factory, agent, cfp, bound_order_id="order_1")
    assert ([pe.process.name for pe in plan.plan_pes], plan.ends_binding) == (
        ["pick_up_at_warehouse_p", "transport_p", "drop_off_at_printer_p"],
        True,
    )


def test_chain_of_another_order_keeps_the_binding(mini_factory, clock):
    agent = _agv_agent(mini_factory)
    cfp = _committed_transport(mini_factory, agent)
    plan = _commitment_plan(mini_factory, agent, cfp, bound_order_id="order_2")
    assert plan.ends_binding is False


# ---------- build_plan_process_executions ----------


def test_transport_chain_becomes_one_plan_pe_per_step(mini_factory, clock):
    agent = _agv_agent(mini_factory)
    plan_pes = _plan_pes(mini_factory, agent, _committed_transport(mini_factory, agent))
    assert [pe.process.name for pe in plan_pes] == [
        "pick_up_at_warehouse_p",
        "transport_p",
        "drop_off_at_printer_p",
    ]


def test_chain_steps_start_one_after_the_other(mini_factory, clock):
    agent = _agv_agent(mini_factory)
    plan_pes = _plan_pes(mini_factory, agent, _committed_transport(mini_factory, agent))
    first = plan_pes[0].executed_start_time
    assert [(pe.executed_start_time - first).seconds for pe in plan_pes] == [0, 10, 40]


def test_step_locations_follow_the_transition_models(mini_factory, clock):
    f = mini_factory
    agent = _agv_agent(f)
    plan_pes = _plan_pes(f, agent, _committed_transport(f, agent))
    assert [(pe.origin, pe.destination) for pe in plan_pes] == [
        (f.warehouse, f.agv),
        (f.warehouse, f.workstation),
        (f.agv, f.workstation),
    ]


def test_plan_pes_are_plan_events_with_main_part_and_resource(mini_factory, clock):
    f = mini_factory
    agent = _agv_agent(f)
    plan_pe = _plan_pes(f, agent, _committed_transport(f, agent))[1]
    assert (
        plan_pe.event_type,
        [part for part, _ in plan_pe.parts_involved],
        plan_pe.main_resource,
    ) == (ProcessExecution.EventTypes.PLAN, [_shirt(f)], f.agv)


# ---------- ExecutionFeedback at the ResourceAgent ----------


def _submitted(f, clock):
    change_handler = ChangeHandlerSimulationV2(f.state_model, clock)
    agent = _agv_agent(f, change_handler)
    cfp = _committed_transport(f, agent)
    steps = sorted(agent._submitted.values(), key=lambda s: s.index)
    return agent, cfp, steps[0].plan_pes


def test_commit_submits_every_chain_step(mini_factory, clock):
    agent, _, plan_pes = _submitted(mini_factory, clock)
    assert len(agent._submitted) == len(plan_pes) == 3


def test_start_of_the_first_step_marks_the_booking_executing(mini_factory, clock):
    agent, cfp, plan_pes = _submitted(mini_factory, clock)
    agent.on_started(plan_pes[0], 5)
    assert _booking(agent, cfp).state is ScheduledProcessExecutionState.EXECUTING


def test_start_is_reported_to_the_requester(mini_factory, clock):
    agent, cfp, plan_pes = _submitted(mini_factory, clock)
    agent.on_started(plan_pes[0], 5)
    notices = agent.pop_start_notices()
    assert [
        (n.requester, n.result.kind, n.result.actual_start_tick) for n in notices
    ] == [(_booking(agent, cfp).requester_id, "STARTED", 5)]


def test_finish_of_an_inner_step_keeps_the_booking_executing(mini_factory, clock):
    agent, cfp, plan_pes = _submitted(mini_factory, clock)
    agent.on_started(plan_pes[0], 5)
    agent.on_finished(plan_pes[0], None, 15)
    assert _booking(agent, cfp).state is ScheduledProcessExecutionState.EXECUTING


def test_finish_of_the_last_step_completes_the_booking(mini_factory, clock):
    agent, cfp, plan_pes = _submitted(mini_factory, clock)
    agent.on_started(plan_pes[0], 5)
    for index, plan_pe in enumerate(plan_pes):
        agent.on_finished(plan_pe, None, 15 + index)
    booking = _booking(agent, cfp)
    assert (booking.successful, booking.actual_end) == (True, 17)


def test_failed_step_fails_the_booking_with_its_reason(mini_factory, clock):
    agent, cfp, plan_pes = _submitted(mini_factory, clock)
    agent.on_failed(plan_pes[0], BlockingReason.PART_NOT_AT_ORIGIN, 20)
    assert (
        _booking(agent, cfp).successful,
        agent.failure_reasons[str(cfp.cfp_id)],
    ) == (
        False,
        BlockingReason.PART_NOT_AT_ORIGIN.value,
    )


def test_failed_step_cancels_the_remaining_steps(mini_factory, clock):
    agent, _, plan_pes = _submitted(mini_factory, clock)
    agent.on_failed(plan_pes[0], BlockingReason.PART_NOT_AT_ORIGIN, 20)
    engine = agent.change_handler.engine
    assert [engine.state_of(pe) for pe in plan_pes[1:]] == [
        ExecutionState.CANCELLED
    ] * 2


# ---------- integration: OA + printer RA + AGV RA + simulation execution ----------


class _Run:
    def __init__(self, order_agent, printer_agent, agv_agent, change_handler, results):
        self.order_agent = order_agent
        self.printer_agent = printer_agent
        self.agv_agent = agv_agent
        self.change_handler = change_handler
        self.results = results


def _execute(f, monkeypatch, retry_budget=1, **engine_options):
    monkeypatch.setattr(basic, "TIME_PROVIDER_KIND", "in-process")
    monkeypatch.setattr(basic, "CONTACT_PROVIDER_KIND", "in-process")
    clock = SimulationClock(START)
    clock.activate()
    InProcessDirectory().activate()
    StockProvider(f.state_model).activate()
    f.workstation.position = (10, 0)  # apart from the warehouse: a real transport
    change_handler = ChangeHandlerSimulationV2(f.state_model, clock, **engine_options)
    n = next(_ids)
    printer_agent = ResourceAgent(
        f"printer_agent_t0107_{n}",
        resources=[f.workstation],
        processes=[f.print_process],
        state_model=f.state_model,
        change_handler=change_handler,
    )
    agv_agent = _agv_agent(f, change_handler)
    order_agent = OrderAgent(
        f"order_agent_t0107_{n}",
        config=OrderAgentConfig(
            retry_budget=retry_budget, retry_shift=timedelta(seconds=30)
        ),
    )
    order_agent.order = Order(
        identifier="o", features_requested=[], products=[_shirt(f)]
    )
    order_agent.order_progress.add_record(
        order_id=uuid4(),
        priority_chart=PriorityChart(
            product_configuration_id="print_only",
            vaps={1: ValueAddedProcessNode(id=1, name="print_p")},
        ),
        current_tick=0,
    )
    results = []
    original = printer_agent.pop_start_notices

    def record_notices():
        notices = original()
        results.extend(n.result.kind for n in notices)
        return notices

    printer_agent.pop_start_notices = record_notices

    async def scenario():
        clock.register("observer")
        end = clock.wait("observer")
        for agent in (printer_agent, agv_agent, order_agent):
            await agent.start()
        assert await asyncio.wait_for(end, 10) == END_OF_SIMULATION
        for agent in (order_agent, agv_agent, printer_agent):
            await agent.stop()

    try:
        asyncio.run(scenario())
    finally:
        SimulationClock.deactivate()
        InProcessDirectory.deactivate()
        StockProvider.deactivate()
    return _Run(order_agent, printer_agent, agv_agent, change_handler, results)


def _actual_names(f):
    return sorted(
        pe.process.name
        for pe in f.state_model.get_process_executions_list()
        if pe.event_type == ProcessExecution.EventTypes.ACTUAL
    )


def test_order_is_completed_after_the_simulation_executed_it(mini_factory, monkeypatch):
    run = _execute(mini_factory, monkeypatch)
    assert run.order_agent.completed is True


def test_transport_chain_and_print_are_executed_as_actual_pes(
    mini_factory, monkeypatch
):
    _execute(mini_factory, monkeypatch)
    assert _actual_names(mini_factory) == [
        "drop_off_at_printer_p",
        "pick_up_at_warehouse_p",
        "print_p",
        "transport_p",
    ]


def test_print_consumes_one_ink(mini_factory, monkeypatch):
    run = _execute(mini_factory, monkeypatch)
    ledger = run.change_handler.ledgers.material
    assert ledger.free_count(mini_factory.ink, mini_factory.workstation) == 1


def test_shirt_is_at_the_printer_after_the_transport(mini_factory, monkeypatch):
    run = _execute(mini_factory, monkeypatch)
    location = run.change_handler.ledgers.material.location(_shirt(mini_factory))
    assert location in (
        mini_factory.workstation,
        *mini_factory.workstation.get_storages(),
    )


def test_printer_reports_the_start_of_print(mini_factory, monkeypatch):
    run = _execute(mini_factory, monkeypatch)
    assert run.results == ["STARTED"]


def test_process_without_possible_destinations_gets_none(mini_factory, clock):
    from ofact.env.simulation.v2.tests.conftest import _main_entity_nodes, _process
    from ofact.twin.agent_control_v2.agent_context.resource import (
        ScheduledProcessExecution,
    )
    from ofact.twin.agent_control_v2.services.process_organisation import (
        derive_process_capabilities,
    )
    from ofact.twin.agent_control_v2.config.agent_config import ResourceAgentConfig

    f = mini_factory
    delivery = _process(
        "delivery_p",
        5,
        _main_entity_nodes(f.t_shirt),
        [f.warehouse],
        [],
        f.warehouse.entity_type,
    )
    capability = derive_process_capabilities(
        [f.warehouse],
        [delivery],
        timedelta(seconds=1),
        ResourceAgentConfig().allocation_mode,
    )["delivery_p"]
    booking = ScheduledProcessExecution(
        id=uuid4(), cfp_id="c", plan_start=0, plan_end=5
    )
    plan = build_plan_process_executions(
        capability, None, booking, _shirt(f), None, None, _agv_agent(f).time_provider
    )[0]
    assert (plan.origin, plan.destination) == (f.warehouse, None)


# ---------- failed transport: the order retries and finishes (E-015 open point) ----------


class _AgvDownUntil:
    """The AGV is not available before ``tick`` (e.g. a breakdown at the start)."""

    def __init__(self, agv, tick):
        self._agv, self._tick = agv, tick

    def unavailable_until(self, resource, tick):
        return self._tick if resource is self._agv and tick < self._tick else None


def _with_failed_transport(f, monkeypatch):
    from ofact.env.simulation.v2.policy import ExecutionPolicy

    failures = []
    original = ResourceAgent.on_failed

    def record_failure(self, process_execution, reason, tick):
        failures.append(
            (process_execution.process.name, getattr(reason, "value", reason))
        )
        return original(self, process_execution, reason, tick)

    monkeypatch.setattr(ResourceAgent, "on_failed", record_failure)
    run = _execute(
        f,
        monkeypatch,
        retry_budget=3,
        policy=ExecutionPolicy(max_delay=timedelta(seconds=60)),
        availability=_AgvDownUntil(f.agv, 300),
    )
    return run, failures


def test_failed_transport_is_reported_with_its_reason(mini_factory, monkeypatch):
    _, failures = _with_failed_transport(mini_factory, monkeypatch)
    assert ("pick_up_at_warehouse_p", "resource_not_available") in failures


def test_order_finishes_after_a_failed_transport(mini_factory, monkeypatch):
    run, _ = _with_failed_transport(mini_factory, monkeypatch)
    assert (
        run.order_agent.completed,
        _actual_names(mini_factory).count("print_p"),
    ) == (
        True,
        1,
    )


# ---------- E-018 Q13 (b): carrier location with overlapping stations ----------


def _overlapping_station(f):
    twin = f.workstation.duplicate(external_name=False)
    f.state_model.add_stationary_resource(twin)
    f.agv.position = f.workstation.position
    return twin


def test_finished_step_records_the_destination_of_the_carrier(mini_factory, clock):
    agent, _, plan_pes = _submitted(mini_factory, clock)
    agent.on_started(plan_pes[0], 5)
    for index, plan_pe in enumerate(plan_pes):
        agent.on_finished(plan_pe, None, 15 + index)
    assert agent.last_destination_of(mini_factory.agv) is plan_pes[-1].destination


def test_overlapping_stations_resolve_to_the_destination_resource(mini_factory):
    f = mini_factory
    twin = _overlapping_station(f)
    agent = _agv_agent(f)
    agent.note_destination(f.agv, twin)
    assert agent.carrier_location(f.agv) is twin


def test_overlapping_stations_without_known_destination_stay_unknown(mini_factory):
    f = mini_factory
    _overlapping_station(f)
    agent = _agv_agent(f)
    assert agent.carrier_location(f.agv) is None


def test_overlapping_stations_show_a_warning(mini_factory):
    f = mini_factory
    twin = _overlapping_station(f)
    agent = _agv_agent(f)
    agent.note_destination(f.agv, twin)
    with pytest.warns(RuntimeWarning, match="several stations"):
        agent.carrier_location(f.agv)


# ---------- ADR 0030: the booking names its actual process executions ----------


def test_finished_steps_name_their_actual_process_executions(mini_factory, clock):
    agent, cfp, plan_pes = _submitted(mini_factory, clock)
    agent.on_started(plan_pes[0], 5)
    for index, plan_pe in enumerate(plan_pes):
        agent.on_finished(plan_pe, plan_pe, 15 + index)
    assert _booking(agent, cfp).actual_process_execution_ids == [
        pe.identification for pe in plan_pes
    ]
