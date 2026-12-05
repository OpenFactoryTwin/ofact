# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the delivery reliability of finished and of relevant Orders (T-0326).

Usage example:
    pytest -q ofact/planning_services/scenario_analytics/test/test_delivery_reliabilities.py
"""

from datetime import datetime

from ofact.planning_services.scenario_analytics.scenario_kpis import (
    DeliveryReliabilities,
    count_delivery_reliabilities,
)
from ofact.twin.state_model.sales import Order

_START, _END = datetime(2026, 12, 7, 7), datetime(2026, 12, 8, 7)


def _order(released=None, delivered=None, due=datetime(2026, 12, 7, 12)):
    return Order(
        release_date_actual=released,
        delivery_date_planned=due,
        delivery_date_actual=delivered,
    )


def _count(*orders):
    return count_delivery_reliabilities(orders, _START, _END)


def test_an_on_time_order_counts_for_both():
    order = _order(datetime(2026, 12, 7, 8), datetime(2026, 12, 7, 11))
    assert _count(order) == DeliveryReliabilities(1, 1, 1, 1)


def test_a_late_order_counts_for_neither():
    order = _order(datetime(2026, 12, 7, 8), datetime(2026, 12, 7, 13))
    assert _count(order) == DeliveryReliabilities(0, 1, 0, 1)


def test_an_open_released_order_is_relevant_but_not_finished():
    order = _order(datetime(2026, 12, 7, 8), due=datetime(2026, 12, 9))
    assert _count(order) == DeliveryReliabilities(0, 0, 0, 1)


def test_an_order_due_in_the_period_but_never_released_is_relevant():
    assert _count(_order()) == DeliveryReliabilities(0, 0, 0, 1)


def test_an_order_neither_released_nor_due_in_the_period_is_not_relevant():
    assert _count(_order(due=datetime(2026, 12, 9))) == DeliveryReliabilities(
        0, 0, 0, 0
    )


def test_an_order_delivered_before_the_period_is_not_relevant():
    order = _order(datetime(2026, 12, 6, 8), datetime(2026, 12, 6, 11))
    assert _count(order) == DeliveryReliabilities(0, 0, 0, 0)


def test_a_delivered_order_without_planned_date_is_on_time():
    order = _order(datetime(2026, 12, 7, 8), datetime(2026, 12, 7, 11), due=None)
    assert _count(order) == DeliveryReliabilities(1, 1, 1, 1)


def test_shares_without_orders_are_zero():
    counts = _count()
    assert (counts.finished_share, counts.relevant_share) == (0.0, 0.0)
