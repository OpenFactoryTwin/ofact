# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Characterization tests for the `Order.urgent` urgency attribute.

This file locks the `Order.urgent` contract that the T-0051 urgency-based
release criterion (`UrgencyConfig`/`CompositeConfig`) will rely on. It
characterizes the existing attribute (default, settable, pickle round-trip);
no new `Order` attribute is added (E-008 T-0045, OQ-1 resolution: `Order`
already carries `urgent: Optional[int] = None`).

Example:
    >>> from ofact.twin.state_model.sales import Order
    >>> order = Order(urgent=2)
    >>> assert order.urgent == 2
"""

import pickle

from ofact.twin.state_model.sales import Order


def test_order_urgent_defaults_to_none():
    """Constructing an Order without `urgent` leaves it None (neutral)."""
    order = Order()

    assert order.urgent is None


def test_order_urgent_set_via_init():
    """`urgent` passed to __init__ is stored on the Order."""
    order = Order(urgent=2)

    assert order.urgent == 2


def test_order_urgent_settable_after_construction():
    """`urgent` is mutable after construction so setup code can assign it."""
    order = Order()

    order.urgent = 5

    assert order.urgent == 5


def test_order_urgent_pickle_round_trip():
    """`urgent` survives a pickle round-trip (the StateModel.from_pickle path)."""
    order = Order(urgent=3)

    restored = pickle.loads(pickle.dumps(order))

    assert restored.urgent == 3
