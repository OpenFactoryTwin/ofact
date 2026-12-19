# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026
"""This file is the test suite of the fulfilment path of the Order Agent (T-0360, ADR 0064).

Every step of ``SalesOrderFulfilment`` and ``PartSupplyFulfilment`` is tested on the
real ``mini_factory`` without starting an agent.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/services/test_fulfilment.py
"""

from uuid import uuid4

import pytest

from ofact.twin.agent_control_v2.agent_context.order import OrderProgress
from ofact.twin.agent_control_v2.agent_context.shared import NegotiationProgress
from ofact.twin.agent_control_v2.config.agent_config import Strategy
from ofact.twin.agent_control_v2.services.fulfilment import (
    RELEASE_SUBJECT,
    FulfilmentContext,
    PartSupplyFulfilment,
    SalesOrderFulfilment,
    SupplyTransport,
    empty_priority_chart,
    fulfilment_for,
)
from ofact.twin.agent_control_v2.services.stock_provider import (
    StockProvider,
    SupplyRefuseReason,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (
    EntityRequestCFP,
    RequestedItem,
)


def _shirts(f):
    return sorted(f.shirts, key=lambda s: s.identification)


def _request(subject="supply_t_shirt", part_ids=(), destination=None, due_tick=-1):
    return EntityRequestCFP(
        subject=subject,
        cfp_id=uuid4(),
        sender_id="printer_agent@localhost",
        deadline_tick=50,
        items=[RequestedItem(part_id=part_id) for part_id in part_ids],
        target_location=destination.name if destination is not None else "",
        destination_ids=[destination.identification] if destination is not None else [],
        due_tick=due_tick,
    )


@pytest.fixture
def context(mini_factory):
    return FulfilmentContext(
        stock=StockProvider(mini_factory.state_model),
        order_progress=OrderProgress(owner_agent_id="order_agent_1"),
        negotiations=NegotiationProgress("order_agent_1"),
    )


def _record(context):
    order_id = uuid4()
    context.order_progress.add_record(
        order_id=order_id, priority_chart=empty_priority_chart(), current_tick=0
    )
    return order_id, context.order_progress.get_record(order_id)


# ---------- the strategy per kind ----------


def test_release_is_fulfilled_as_sales_order():
    assert isinstance(fulfilment_for(_request(RELEASE_SUBJECT)), SalesOrderFulfilment)


def test_supply_is_fulfilled_as_part_supply():
    assert isinstance(fulfilment_for(_request()), PartSupplyFulfilment)


# ---------- Order (sales) ----------


def test_sales_order_step_1_accepts_by_rule(context):
    assert SalesOrderFulfilment().answer(_request(RELEASE_SUBJECT), context).decision


def test_sales_order_step_1_other_strategies_are_not_built(context):
    context.feasibility_strategy = Strategy.ML
    with pytest.raises(NotImplementedError):
        SalesOrderFulfilment().answer(_request(RELEASE_SUBJECT), context)


def test_sales_order_step_2_unknown_order_has_no_work_order():
    chart, reason = SalesOrderFulfilment.produce(None, resolver=None)
    assert (chart.vaps, reason) == ({}, "order of the release request is unknown")


def test_sales_order_step_3_keeps_the_product_as_main_part(context):
    order_id, record = _record(context)
    reason = SalesOrderFulfilment.resolve(
        record, empty_priority_chart(), context.stock, 42, order_id
    )
    assert (reason, record.main_part_id) == (None, 42)


def test_sales_order_step_3_without_stock_view_needs_no_main_part(context):
    order_id, record = _record(context)
    reason = SalesOrderFulfilment.resolve(
        record, empty_priority_chart(), None, None, order_id
    )
    assert (reason, record.main_part_id) == (None, None)


def test_sales_order_promises_its_due_tick():
    request = _request(RELEASE_SUBJECT, due_tick=300)
    assert SalesOrderFulfilment.delivery_tick(request, now=10) == 300


def test_sales_order_without_due_tick_promises_now():
    assert SalesOrderFulfilment.delivery_tick(_request(RELEASE_SUBJECT), now=10) == 10


# ---------- part supply ----------


def test_part_supply_step_1_finds_the_part_in_stock(mini_factory, context):
    shirt = _shirts(mini_factory)[0]
    assert PartSupplyFulfilment.in_stock(context.stock, shirt, None) is (
        mini_factory.warehouse
    )


def test_part_supply_part_at_the_destination_is_accepted(mini_factory, context):
    request = _request(
        part_ids=[_shirts(mini_factory)[0].identification],
        destination=mini_factory.warehouse,
    )
    answer = PartSupplyFulfilment().answer(request, context)
    assert (answer.decision, answer.transports) == (True, ())


def test_part_supply_step_2_missing_part_is_refused(mini_factory, context):
    request = _request(part_ids=[-1], destination=mini_factory.workstation)
    answer = PartSupplyFulfilment().answer(request, context)
    assert (answer.decision, answer.refuse_reason) == (
        False,
        SupplyRefuseReason.NOT_IN_STOCK,
    )


def test_part_supply_step_2b_derives_the_transport_to_the_destination(
    mini_factory, context
):
    shirt = _shirts(mini_factory)[0]
    request = _request(
        part_ids=[shirt.identification], destination=mini_factory.workstation
    )
    answer = PartSupplyFulfilment().answer(request, context)
    (transport,) = answer.transports
    assert (
        answer.decision,
        transport.process,
        transport.origin,
        transport.destination,
    ) == (
        None,
        mini_factory.transport_process,
        mini_factory.warehouse,
        mini_factory.workstation,
    )


def test_part_supply_step_2b_without_way_is_refused(mini_factory, context):
    shirt = _shirts(mini_factory)[0]
    mini_factory.warehouse.remove_entity(shirt)
    mini_factory.workstation.add_entity(shirt)
    request = _request(
        part_ids=[shirt.identification], destination=mini_factory.warehouse
    )
    answer = PartSupplyFulfilment().answer(request, context)
    assert (answer.decision, answer.refuse_reason) == (
        False,
        SupplyRefuseReason.NO_TRANSPORT,
    )


def test_part_supply_step_3_has_one_transport_per_item():
    transports = [
        SupplyTransport(RequestedItem(part_id=i), None, None, None, None)
        for i in (1, 2)
    ]
    assert PartSupplyFulfilment.resolve(transports) == tuple(transports)


def test_part_supply_without_transport_promises_now(mini_factory, context):
    request = _request(destination=mini_factory.warehouse)
    assert PartSupplyFulfilment.delivery_tick(request, context, now=7) == 7


def test_part_supply_without_carrier_item_names_no_carrier(mini_factory, context):
    request = _request(part_ids=[1], destination=mini_factory.warehouse)
    assert PartSupplyFulfilment.carrier_id(request, context) is None
