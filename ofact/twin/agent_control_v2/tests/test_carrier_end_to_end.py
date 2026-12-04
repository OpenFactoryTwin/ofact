# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the end-to-end test of an order on a carrier (ADR 0022, E-017 T-0122).

Factory like t_shirt: the OA selects a t-shirt from stock, the AGV agent binds
its AGV to the order (access, loading, move), the printer prints with the AGV
as support resource, the AGV agent moves back and unloads; real agents on the
in-process runtime with the v2 simulation execution.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_carrier_end_to_end.py
"""

import asyncio
from datetime import datetime, timedelta
from itertools import count
from uuid import uuid4

import ofact.twin.agent_control_v2.agents.basic as basic
from ofact.twin.agent_control_v2.agents.order import OrderAgent
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.behaviours.order import OrderProposalReaction
from ofact.twin.agent_control_v2.config.agent_config import (
    AllocationMode,
    EntityGroup,
    OrderAgentConfig,
    ResourceAgentConfig,
)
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
from ofact.twin.change_handler.change_handler_v2 import ChangeHandlerSimulationV2
from ofact.twin.state_model.processes import ProcessExecution
from ofact.twin.state_model.sales import Order

START = datetime(2025, 7, 4, 7, 0)
_ids = count()


def _chart(vaps=("print_on_agv_p", "unloading_p")) -> PriorityChart:
    printing, unloading = vaps
    return PriorityChart(
        product_configuration_id=printing,
        vaps={
            1: ValueAddedProcessNode(id=1, name=printing, successors=[2]),
            2: ValueAddedProcessNode(id=2, name=unloading, predecessors=[1]),
        },
    )


BOX_VAPS = ("print_in_box_p", "unloading_box_p")
DISPATCHED_TRANSPORTER = ResourceAgentConfig(
    allocation_mode={
        **ResourceAgentConfig().allocation_mode,
        EntityGroup.FURTHER_RESOURCES: AllocationMode.DISPATCHED,
    }
)


class _Run:
    def __init__(self, f, clock, order_agents, agv_agent, main_parts):
        self.f = f
        self.clock = clock
        self.order_agents = order_agents
        self.agv_agent = agv_agent
        self.main_parts = main_parts

    def actuals(self):
        """(process, start tick, end tick, main resource, resources) in time order."""
        entries = [
            (
                pe.process.name,
                self.clock.to_tick(pe.executed_start_time),
                self.clock.to_tick(pe.executed_end_time),
                pe.main_resource.name,
                tuple(sorted(r.name for r in pe.get_resources())),
            )
            for pe in self.f.state_model.get_process_executions_list()
            if pe.event_type == ProcessExecution.EventTypes.ACTUAL
        ]
        return sorted(entries, key=lambda entry: (entry[1], entry[2]))


def _execute(
    f, monkeypatch, orders=1, carrier=None, vaps=None, carrier_config=None
) -> _Run:
    """Run orders with a printer agent and one carrier agent (AGV or box)."""
    carrier = carrier or f.agv
    chart = _chart(vaps) if vaps else _chart()
    monkeypatch.setattr(basic, "TIME_PROVIDER_KIND", "in-process")
    monkeypatch.setattr(basic, "CONTACT_PROVIDER_KIND", "in-process")
    clock = SimulationClock(START)
    clock.activate()
    InProcessDirectory().activate()
    StockProvider(f.state_model).activate()
    change_handler = ChangeHandlerSimulationV2(f.state_model, clock)
    n = next(_ids)
    processes = f.state_model.get_all_processes()
    printer_agent = ResourceAgent(
        f"printer_agent_t0122_{n}",
        resources=[f.workstation],
        processes=processes,
        state_model=f.state_model,
        change_handler=change_handler,
    )
    agv_agent = ResourceAgent(
        f"carrier_agent_t0122_{n}",
        config=carrier_config,
        resources=[carrier],
        processes=processes,
        state_model=f.state_model,
        change_handler=change_handler,
    )
    order_agents, main_parts = [], []
    for i in range(orders):
        order_agent = OrderAgent(
            f"order_agent_t0122_{n}_{i}",
            config=OrderAgentConfig(retry_budget=30, retry_shift=timedelta(minutes=1)),
        )
        order_agent.order = Order(identifier=f"o{i}", features_requested=[])
        order_id = uuid4()
        order_agent.order_progress.add_record(
            order_id=order_id, priority_chart=chart, current_tick=0
        )
        reaction = OrderProposalReaction()
        reaction.agent = order_agent
        assert reaction._select_main_part(order_id, chart) is None
        main_parts.append(order_agent.order_progress.get_record(order_id).main_part_id)
        order_agents.append(order_agent)

    async def scenario():
        clock.register("observer")
        end = clock.wait("observer")
        for agent in (printer_agent, agv_agent, *order_agents):
            await agent.start()
        assert await asyncio.wait_for(end, 20) == END_OF_SIMULATION
        for agent in (*order_agents, agv_agent, printer_agent):
            await agent.stop()

    try:
        asyncio.run(scenario())
    finally:
        SimulationClock.deactivate()
        InProcessDirectory.deactivate()
        StockProvider.deactivate()
    return _Run(f, clock, order_agents, agv_agent, main_parts)


def test_order_on_the_agv_is_completed(agv_carrier_factory, monkeypatch):
    run = _execute(agv_carrier_factory, monkeypatch)
    assert run.order_agents[0].completed is True


def test_processes_run_in_order_with_the_agv_as_support(
    agv_carrier_factory, monkeypatch
):
    run = _execute(agv_carrier_factory, monkeypatch)
    assert [
        (name, main, resources) for name, _, _, main, resources in run.actuals()
    ] == [
        ("access_p", "agv", ("agv",)),
        ("loading_p", "agv", ("agv",)),
        ("move_p", "agv", ("agv",)),
        ("print_on_agv_p", "printer", ("agv", "printer")),
        ("move_p", "agv", ("agv",)),
        ("unloading_p", "agv", ("agv",)),
    ]


def test_shirt_is_back_in_the_warehouse(agv_carrier_factory, monkeypatch):
    f = agv_carrier_factory
    run = _execute(f, monkeypatch)
    shirt = next(s for s in f.shirts if s.identification == run.main_parts[0])
    assert shirt.situated_in.situated_in is f.warehouse


def test_carrier_binding_ends_with_the_unloading(agv_carrier_factory, monkeypatch):
    run = _execute(agv_carrier_factory, monkeypatch)
    assert run.agv_agent.bound_order is None


def test_second_order_waits_for_the_binding_to_end(agv_carrier_factory, monkeypatch):
    run = _execute(agv_carrier_factory, monkeypatch, orders=2)
    unloadings = [a for a in run.actuals() if a[0] == "unloading_p"]
    loadings = [a for a in run.actuals() if a[0] == "loading_p"]
    assert (
        [agent.completed for agent in run.order_agents],
        loadings[1][1] >= unloadings[0][2],
    ) == ([True, True], True)


# ---------- the same workflow with a box as carrier ----------


def _box_run(f, monkeypatch, **options):
    return _execute(
        f,
        monkeypatch,
        carrier=f.box,
        vaps=BOX_VAPS,
        carrier_config=DISPATCHED_TRANSPORTER,
        **options,
    )


def test_order_in_the_box_is_completed(box_carrier_factory, monkeypatch):
    run = _box_run(box_carrier_factory, monkeypatch)
    assert run.order_agents[0].completed is True


def test_box_steps_run_in_order_with_the_box_as_support(
    box_carrier_factory, monkeypatch
):
    run = _box_run(box_carrier_factory, monkeypatch)
    assert [
        (name, main, resources) for name, _, _, main, resources in run.actuals()
    ] == [
        ("loading_box_p", "box", ("box",)),
        ("move_box_p", "box", ("agv", "box")),
        ("print_in_box_p", "printer", ("box", "printer")),
        ("move_box_p", "box", ("agv", "box")),
        ("unloading_box_p", "box", ("box",)),
    ]


def test_box_binding_ends_with_the_unloading(box_carrier_factory, monkeypatch):
    run = _box_run(box_carrier_factory, monkeypatch)
    assert run.agv_agent.bound_order is None


def test_lead_time_of_the_main_part_spans_its_processes(
    agv_carrier_factory, monkeypatch
):
    from ofact.twin.agent_control_v2.simulate import main_part_lead_times

    run = _execute(agv_carrier_factory, monkeypatch)
    actuals = run.actuals()
    with_shirt = [a for a in actuals if a[0] != "access_p"]  # access moves no shirt
    expected = with_shirt[-1][2] - with_shirt[0][1]
    lead_times = list(main_part_lead_times(agv_carrier_factory.state_model).values())
    assert [t.total_seconds() for t in lead_times] == [expected]
