# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the OA main part selection (ADR 0022, E-017 T-0117).

An order without main part gets a free part of the entry VAPs' main entity type
from stock, reserved through the StockProvider. Uses the real ``mini_factory``.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_main_part_selection.py
"""

import asyncio
from datetime import datetime, timedelta
from itertools import count
from uuid import uuid4

import pytest

import ofact.twin.agent_control_v2.agents.basic as basic
import ofact.twin.state_model.entities as ent
from ofact.twin.agent_control_v2.agents.order import OrderAgent
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.behaviours.order import OrderProposalReaction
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
from ofact.twin.change_handler.change_handler_v2 import ChangeHandlerSimulationV2
from ofact.twin.state_model.processes import ProcessExecution
from ofact.twin.state_model.sales import Order

START = datetime(2025, 7, 4, 7, 0)
_ids = count()


def _shirts(f):
    return sorted(f.shirts, key=lambda s: s.identification)


def _print_chart() -> PriorityChart:
    return PriorityChart(
        product_configuration_id="print_only",
        vaps={1: ValueAddedProcessNode(id=1, name="print_p")},
    )


# ---------- StockProvider ----------


def test_reserve_gives_the_free_part_with_the_lowest_identification(mini_factory):
    stock = StockProvider(mini_factory.state_model)
    assert stock.reserve_part(mini_factory.t_shirt, "o1") is _shirts(mini_factory)[0]


def test_reserved_part_is_not_given_to_a_second_order(mini_factory):
    stock = StockProvider(mini_factory.state_model)
    stock.reserve_part(mini_factory.t_shirt, "o1")
    assert stock.reserve_part(mini_factory.t_shirt, "o2") is _shirts(mini_factory)[1]


def test_released_part_can_be_reserved_again(mini_factory):
    stock = StockProvider(mini_factory.state_model)
    first = stock.reserve_part(mini_factory.t_shirt, "o1")
    stock.release_parts("o1")
    assert stock.reserve_part(mini_factory.t_shirt, "o2") is first


def test_no_free_part_gives_none(mini_factory):
    stock = StockProvider(mini_factory.state_model)
    for owner in ("o1", "o2"):
        stock.reserve_part(mini_factory.t_shirt, owner)
    assert stock.reserve_part(mini_factory.t_shirt, "o3") is None


def test_part_on_a_moving_resource_is_not_in_stock(mini_factory):
    f = mini_factory
    first, second = _shirts(f)
    f.warehouse.remove_entity(first)
    f.agv.add_entity(first)
    assert StockProvider(f.state_model).reserve_part(f.t_shirt, "o1") is second


def test_part_of_a_sub_type_matches_the_super_type(mini_factory):
    f = mini_factory
    black = ent.EntityType("black_t_shirt", super_entity_type=f.t_shirt)
    for shirt in _shirts(f):
        f.warehouse.remove_entity(shirt)
    black_shirt = ent.Part("black_shirt_0", black)
    f.warehouse.add_entity(black_shirt)
    f.state_model.add_parts([black_shirt])
    assert StockProvider(f.state_model).reserve_part(f.t_shirt, "o1") is black_shirt


# ---------- OrderAgent Block 3a ----------


def _order_agent(products=()):
    agent = OrderAgent(f"order_agent_t0117_{next(_ids)}")
    agent.order = Order(identifier="o", features_requested=[], products=list(products))
    return agent


def _select(agent, chart=None):
    order_id = uuid4()
    agent.order_progress.add_record(
        order_id=order_id, priority_chart=chart or _print_chart(), current_tick=0
    )
    reaction = OrderProposalReaction()
    reaction.agent = agent
    reason = reaction._select_main_part(order_id, chart or _print_chart())
    return agent.order_progress.get_record(order_id), reason


@pytest.fixture
def stock(mini_factory):
    provider = StockProvider(mini_factory.state_model)
    provider.activate()
    yield provider
    StockProvider.deactivate()


def test_order_without_main_part_gets_one_from_stock(mini_factory, stock):
    record, reason = _select(_order_agent())
    assert (record.main_part_id, reason) == (
        _shirts(mini_factory)[0].identification,
        None,
    )


def test_two_orders_get_different_main_parts(mini_factory, stock):
    first, _ = _select(_order_agent())
    second, _ = _select(_order_agent())
    assert first.main_part_id != second.main_part_id


def test_order_product_is_kept_as_main_part(mini_factory, stock):
    product = _shirts(mini_factory)[1]
    record, _ = _select(_order_agent(products=[product]))
    assert (record.main_part_id, stock.reserved_by(product)) == (
        product.identification,
        None,
    )


def test_no_free_main_part_fails_the_order_with_reason(mini_factory, stock):
    for owner in ("o1", "o2"):
        stock.reserve_part(mini_factory.t_shirt, owner)
    _, reason = _select(_order_agent())
    assert reason == "no_main_part_in_stock: t_shirt"


def test_entry_vap_without_main_entity_selects_nothing(mini_factory, stock):
    record, reason = _select(
        _order_agent(),
        PriorityChart(
            product_configuration_id="unknown",
            vaps={1: ValueAddedProcessNode(id=1, name="not_a_process")},
        ),
    )
    assert (record.main_part_id, reason) == (None, None)


# ---------- full stack: the selected shirt is transported and printed ----------


def test_selected_main_part_is_transported_and_printed(mini_factory, monkeypatch):
    f = mini_factory
    monkeypatch.setattr(basic, "TIME_PROVIDER_KIND", "in-process")
    monkeypatch.setattr(basic, "CONTACT_PROVIDER_KIND", "in-process")
    f.workstation.position = (10, 0)  # apart from the warehouse: a real transport
    clock = SimulationClock(START)
    clock.activate()
    InProcessDirectory().activate()
    StockProvider(f.state_model).activate()
    change_handler = ChangeHandlerSimulationV2(f.state_model, clock)
    n = next(_ids)
    agents = [
        ResourceAgent(
            f"printer_agent_t0117_{n}",
            resources=[f.workstation],
            processes=[f.print_process],
            state_model=f.state_model,
            change_handler=change_handler,
        ),
        ResourceAgent(
            f"agv_agent_t0117_{n}",
            resources=[f.agv],
            processes=f.state_model.get_all_processes(),
            state_model=f.state_model,
            change_handler=change_handler,
        ),
    ]
    order_agent = _order_agent()
    record, _ = _select(order_agent)
    order_agent.config = OrderAgentConfig(retry_shift=timedelta(seconds=30))

    async def scenario():
        clock.register("observer")
        end = clock.wait("observer")
        for agent in (*agents, order_agent):
            await agent.start()
        assert await asyncio.wait_for(end, 10) == END_OF_SIMULATION
        for agent in (order_agent, *agents):
            await agent.stop()

    try:
        asyncio.run(scenario())
    finally:
        SimulationClock.deactivate()
        InProcessDirectory.deactivate()
        StockProvider.deactivate()
    printed = [
        part.identification
        for pe in f.state_model.get_process_executions_list()
        if pe.event_type == ProcessExecution.EventTypes.ACTUAL
        and pe.process.name == "print_p"
        for part, *_ in pe.parts_involved
        if part.entity_type is f.t_shirt
    ]
    assert (order_agent.completed, printed) == (True, [record.main_part_id])
