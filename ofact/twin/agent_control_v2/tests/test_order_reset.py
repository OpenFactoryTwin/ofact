# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the order reset before a fresh simulation.

``reset_orders_for_release`` rolls Orders with their executed past back to
a release-able state: the execution attributes become ``None``,
``features_completed`` is emptied and the executed ProcessExecutions of the
Orders drop out of the model timeline, while the plan attributes (order
date, planned release / delivery dates) survive — they steer release
sequencing and planning.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_order_reset.py
"""

from datetime import datetime, timedelta

import ofact.twin.state_model.processes as pr
from ofact.twin.agent_control_v2.utils.order_reset import reset_orders_for_release
from ofact.twin.state_model.sales import Order

_NOW = datetime(2025, 7, 4, 7, 0)


def _executed_print(f, order):
    """One executed ProcessExecution of the printer, booked on *order*."""
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    node = f.print_process.transformation_controller.get_root_nodes()[0]
    return pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.ACTUAL,
        f.print_process,
        executed_start_time=_NOW,
        executed_end_time=_NOW + timedelta(minutes=10),
        parts_involved=[(shirt, node)],
        resources_used=[(f.workstation,)],
        main_resource=f.workstation,
        origin=f.workstation,
        destination=f.workstation,
        order=order,
    )


def _delivered_order(f, order_id=4711):
    """An Order with an executed past, integrated in the factory's model."""
    order = Order(
        identification=order_id,
        features_requested=[],
        order_date=_NOW,
        release_date_planned=_NOW,
        delivery_date_planned=_NOW + timedelta(days=7),
        release_date_actual=_NOW,
        start_time_actual=_NOW,
        end_time_actual=_NOW + timedelta(hours=1),
        delivery_date_actual=_NOW + timedelta(hours=1),
        features_completed=[],
    )
    order.features_completed.append(order.features_requested or [None])
    f.state_model.add_order(order)
    return order


def test_reset_restores_a_delivered_order(mini_factory):
    order = _delivered_order(mini_factory)

    reset_orders_for_release(mini_factory.state_model)

    assert order.delivery_date_actual is None
    assert order.end_time_actual is None
    assert order.start_time_actual is None
    assert order.release_date_actual is None
    assert order.features_completed == []
    assert order.is_finished() is False


def test_reset_keeps_the_plan_attributes(mini_factory):
    order = _delivered_order(mini_factory)

    reset_orders_for_release(mini_factory.state_model)

    assert order.order_date == _NOW
    assert order.release_date_planned == _NOW
    assert order.delivery_date_planned == _NOW + timedelta(days=7)


def test_reset_removes_the_executions_of_the_orders(mini_factory):
    order = _delivered_order(mini_factory)
    process_execution = _executed_print(mini_factory, order)
    mini_factory.state_model.add_process_execution(process_execution)

    reset_orders_for_release(mini_factory.state_model)

    assert (
        mini_factory.state_model.get_process_executions_list(
            event_type=pr.ProcessExecution.EventTypes.ACTUAL
        )
        == []
    )


def test_reset_keeps_executions_without_an_order(mini_factory):
    _delivered_order(mini_factory)
    orderless = _executed_print(mini_factory, None)
    mini_factory.state_model.add_process_execution(orderless)

    reset_orders_for_release(mini_factory.state_model)

    assert mini_factory.state_model.get_process_executions_list(
        event_type=pr.ProcessExecution.EventTypes.ACTUAL
    ) == [orderless]


def test_reset_returns_the_number_of_reset_orders(mini_factory):
    _delivered_order(mini_factory)

    assert reset_orders_for_release(mini_factory.state_model) == 1
