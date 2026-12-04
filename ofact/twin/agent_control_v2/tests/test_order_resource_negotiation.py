# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the integration test of OA Block 3b with a real ResourceAgent (T-0102).

A real OrderAgent requests the value added process ``print_p`` of its order from
a real ResourceAgent (the printer of the ``mini_factory``) on the in-process
runtime (SimulationClock, InProcessDirectory, no XMPP / REST).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_order_resource_negotiation.py
"""

import asyncio
from datetime import datetime, timedelta
from itertools import count
from uuid import uuid4


import ofact.twin.agent_control_v2.agents.basic as basic
from ofact.twin.agent_control_v2.agent_context.order import (
    SupportProcessState,
    ValueAddedProcessState,
)
from ofact.twin.agent_control_v2.agent_context.resource import BranchState, TimeWindow
from ofact.twin.agent_control_v2.agents.order import OrderAgent
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.config.agent_config import OrderAgentConfig
from ofact.twin.agent_control_v2.services.stock_provider import StockProvider
from ofact.twin.agent_control_v2.utils.contact_provider import InProcessDirectory
from ofact.twin.agent_control_v2.utils.messaging_models import (
    PriorityChart,
    ValueAddedProcessNode,
)
from ofact.twin.agent_control_v2.utils.simulation_clock import (
    END_OF_SIMULATION,
    SimulationClock,
)
from ofact.twin.state_model.sales import Order

START = datetime(2025, 7, 4, 7, 0)
_ids = count()


class _Run:
    def __init__(self, order_agent, resource_agent, events, agv_agent=None):
        self.order_agent = order_agent
        self.resource_agent = resource_agent
        self.events = events
        self.agv_agent = agv_agent


def _negotiate(f, monkeypatch, book_whole_schedule=False, shirt_at_printer=True):
    """Run OA + RA until the clock ends; return both agents and the OA's VAP states."""
    monkeypatch.setattr(basic, "TIME_PROVIDER_KIND", "in-process")
    monkeypatch.setattr(basic, "CONTACT_PROVIDER_KIND", "in-process")
    clock = SimulationClock(START)
    clock.activate()
    InProcessDirectory().activate()
    StockProvider(f.state_model).activate()
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    if shirt_at_printer:  # main part already at the printer (no supply needed)
        f.warehouse.remove_entity(shirt)
        f.workstation.add_entity(shirt)
    n = next(_ids)
    resource_agent = ResourceAgent(
        f"printer_agent_t0102_{n}",
        resources=[f.workstation],
        processes=[f.transport_process, f.print_process],
        state_model=f.state_model,
    )
    agv_agent = ResourceAgent(
        f"agv_agent_t0102_{n}",
        resources=[f.agv],
        processes=f.state_model.get_all_processes(),
        state_model=f.state_model,
    )
    if book_whole_schedule:
        resource_agent.local_schedule.book_time_window(
            "maintenance", TimeWindow(start=0, end=10**7)
        )
    order_agent = OrderAgent(
        f"order_agent_t0102_{n}",
        config=OrderAgentConfig(retry_budget=1, retry_shift=timedelta(seconds=30)),
    )
    order_agent.order = Order(identifier="o", features_requested=[], products=[shirt])
    order_id = uuid4()
    order_agent.order_progress.add_record(
        order_id=order_id,
        priority_chart=PriorityChart(
            product_configuration_id="print_only",
            vaps={1: ValueAddedProcessNode(id=1, name="print_p")},
        ),
        current_tick=0,
    )
    states = []
    original = order_agent.order_progress.end_planning_cycle

    def record_cycle(oid, awarded, tick, **options):
        original(oid, awarded, tick, **options)
        record = order_agent.order_progress.iter_records()[0]
        states.append((tick, record.vap_progress[1][0].state))

    order_agent.order_progress.end_planning_cycle = record_cycle

    async def scenario():
        clock.register("observer")
        end = clock.wait("observer")
        await resource_agent.start()
        await agv_agent.start()
        await order_agent.start()
        assert await asyncio.wait_for(end, 10) == END_OF_SIMULATION
        await order_agent.stop()
        await agv_agent.stop()
        await resource_agent.stop()

    try:
        asyncio.run(scenario())
    finally:
        SimulationClock.deactivate()
        InProcessDirectory.deactivate()
        StockProvider.deactivate()
    return _Run(order_agent, resource_agent, states, agv_agent)


def test_accepted_request_puts_the_vap_in_flight(mini_factory, monkeypatch):
    run = _negotiate(mini_factory, monkeypatch)
    assert run.events[0][1] is ValueAddedProcessState.EXECUTING


def test_accepted_request_is_awarded_in_the_same_tick(mini_factory, monkeypatch):
    run = _negotiate(mini_factory, monkeypatch)
    assert run.events[0][0] == 1  # requested at tick 1, decided at tick 1


def test_executed_vap_completes_the_order(mini_factory, monkeypatch):
    run = _negotiate(mini_factory, monkeypatch)
    assert (
        run.order_agent.completed,
        run.order_agent.order_progress.iter_records(),
    ) == (
        True,
        [],
    )


def test_refused_request_sleeps_until_the_booking_ends_then_executes(
    mini_factory, monkeypatch
):
    # ADR 0029: a busy printer names the end of its booking; the order waits
    run = _negotiate(mini_factory, monkeypatch, book_whole_schedule=True)
    (_, first_state), (second_tick, second_state) = run.events
    assert (
        first_state,
        second_state,
        second_tick >= 10**7,
        run.order_agent.completed,
    ) == (
        ValueAddedProcessState.ELIGIBLE,
        ValueAddedProcessState.EXECUTING,
        True,
        True,
    )


# ---------- RA Block 3: main part not at the printer (T-0103) ----------


def test_main_part_in_the_warehouse_is_requested_and_then_offered(
    mini_factory, monkeypatch
):
    run = _negotiate(mini_factory, monkeypatch, shirt_at_printer=False)
    branches = list(run.resource_agent.supply_branches.values())
    assert (
        [b.state for b in branches],
        run.events[0][1],
        run.order_agent.completed,
    ) == ([BranchState.COVERED], ValueAddedProcessState.EXECUTING, True)


def test_main_part_is_transported_by_the_agv_before_printing(mini_factory, monkeypatch):
    run = _negotiate(mini_factory, monkeypatch, shirt_at_printer=False)
    progress = run.order_agent.order_progress
    support = list(progress._support.values())
    branch = list(run.resource_agent.supply_branches.values())[0]
    assert (
        [(s.process_name, s.state) for s in support],
        branch.supply_tick,
    ) == (
        [("transport_p", SupportProcessState.COMPLETED)],
        51,
    )  # ticks 1..50 (10 + 30 + 10), there at 51
