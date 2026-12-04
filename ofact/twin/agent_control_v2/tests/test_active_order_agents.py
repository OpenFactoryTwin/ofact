# tests/test_active_order_agents.py — tests for get_active_order_agents (T-0046)
# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the test module for the OrderPoolContext active-order-agent query (T-0046).

Covers the ``ACTIVE_ORDER_AGENTS`` WIP source: zero/one/many active agents,
completed exclusion, and not-yet-released (planned) exclusion.

Usage example:
    pytest ofact/twin/agent_control_v2/tests/test_active_order_agents.py -q
"""

from ofact.twin.agent_control_v2.agent_context.order_pool import OrderPoolContext


# ----------------------------
# Test helpers
# ----------------------------


class _FakeOrderAgent:
    """Lightweight stand-in for an order agent exposing its order's release and
    completion state (the contract documented on ``get_active_order_agents``).
    """

    def __init__(self, released: bool, completed: bool):
        """:param released: True once the order has been released by the OPA.
        :param completed: True once all of the order's ProcessExecutions are executed.
        """
        self.released = released
        self.completed = completed


# ----------------------------
# Tests — get_active_order_agents
# ----------------------------


def test_zero_active_when_empty():
    ctx = OrderPoolContext()
    assert ctx.get_active_order_agents([]) == []


def test_zero_active_when_all_completed():
    ctx = OrderPoolContext()
    done = _FakeOrderAgent(released=True, completed=True)
    assert ctx.get_active_order_agents([done]) == []


def test_one_active():
    ctx = OrderPoolContext()
    active = _FakeOrderAgent(released=True, completed=False)
    assert ctx.get_active_order_agents([active]) == [active]


def test_multiple_active():
    ctx = OrderPoolContext()
    a1 = _FakeOrderAgent(released=True, completed=False)
    a2 = _FakeOrderAgent(released=True, completed=False)
    result = ctx.get_active_order_agents([a1, a2])
    assert result == [a1, a2]
    assert len(result) == 2


def test_completed_excluded():
    ctx = OrderPoolContext()
    active = _FakeOrderAgent(released=True, completed=False)
    done = _FakeOrderAgent(released=True, completed=True)
    assert ctx.get_active_order_agents([active, done]) == [active]


def test_planned_not_released_excluded():
    ctx = OrderPoolContext()
    planned = _FakeOrderAgent(released=False, completed=False)
    active = _FakeOrderAgent(released=True, completed=False)
    assert ctx.get_active_order_agents([planned, active]) == [active]
