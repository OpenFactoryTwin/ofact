# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the pytest module for WipMeasure + WipState (T-0050).

Covers the three WIP measures, the default preserving ConWIP semantics, zero
WIP, completed-order exclusion, and OPEN_OPERATIONS summing remaining value-
added process executions. One behaviour per test.

Usage example:
    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control_v2/tests/test_wip_state.py -q
"""

import pytest

from ofact.twin.agent_control_v2.agent_context.order_pool import OrderPoolContext
from ofact.twin.agent_control_v2.config.release_config import WipMeasure
from ofact.twin.agent_control_v2.utils.release_strategies import WipState


# ----------------------------
# Test helpers
# ----------------------------


class _FakeEventType:
    """Stand-in for ``ProcessExecutionTypes`` -- only ``.name`` is read."""

    def __init__(self, name: str):
        self.name = name


class _FakePE:
    """Stand-in for a value-added ``ProcessExecution`` (only event_type read)."""

    def __init__(self, name: str):
        self.event_type = _FakeEventType(name)


class _FakeOrder:
    """Stand-in for an ``Order`` exposing only the VAP execution list."""

    def __init__(self, pe_names: list[str] | None = None):
        self._pes = [_FakePE(n) for n in (pe_names or [])]

    def get_value_added_process_executions(self):
        return self._pes


class _FakeStateModel:
    """Stand-in for ``StateModel`` -- returns a fixed in-progress order list."""

    def __init__(self, orders_in_progress: list | None = None):
        self._orders_in_progress = orders_in_progress or []

    def get_orders_in_progress(self):
        return self._orders_in_progress


class _FakeOrderAgent:
    """Order agent exposing its order's release + completion (T-0046 contract)."""

    def __init__(self, released: bool, completed: bool):
        self.released = released
        self.completed = completed


# ----------------------------
# Tests — RELEASED_ORDERS_IN_PROGRESS (default)
# ----------------------------


def test_released_in_progress_counts_orders():
    sm = _FakeStateModel([_FakeOrder(), _FakeOrder(), _FakeOrder()])
    assert WipState(WipMeasure.RELEASED_ORDERS_IN_PROGRESS).count(sm) == 3


def test_released_in_progress_zero_when_no_orders():
    sm = _FakeStateModel([])
    assert WipState(WipMeasure.RELEASED_ORDERS_IN_PROGRESS).count(sm) == 0


def test_default_measure_is_released_in_progress():
    # The default WipState must preserve existing ConWIP semantics (AC #3, #6).
    sm = _FakeStateModel([_FakeOrder(), _FakeOrder()])
    assert WipState().measure is WipMeasure.RELEASED_ORDERS_IN_PROGRESS
    assert WipState().count(sm) == len(sm.get_orders_in_progress())


def test_default_reproduces_conwip_count():
    # Characterisation: default measure returns the same count as the
    # StateModel released-in-progress helper the pre-refactor ConWIP intent used.
    sm = _FakeStateModel([_FakeOrder() for _ in range(5)])
    assert WipState().count(sm) == len(sm.get_orders_in_progress()) == 5


# ----------------------------
# Tests — ACTIVE_ORDER_AGENTS
# ----------------------------


def test_active_order_agents_counts_the_released_ledger():
    ctx = OrderPoolContext()
    for order in (1, 2, 3):
        ctx.register_release(order, f"order_agent_{order}@localhost", f"r{order}")
    ctx.complete_release("r2")
    sm = _FakeStateModel()
    assert WipState(WipMeasure.ACTIVE_ORDER_AGENTS).count(sm, ctx) == 2


def test_active_order_agents_zero_when_empty():
    ctx = OrderPoolContext()
    ctx.order_agents = []
    assert WipState(WipMeasure.ACTIVE_ORDER_AGENTS).count(_FakeStateModel(), ctx) == 0


def test_active_order_agents_requires_context():
    with pytest.raises(ValueError):
        WipState(WipMeasure.ACTIVE_ORDER_AGENTS).count(_FakeStateModel())


# ----------------------------
# Tests — OPEN_OPERATIONS
# ----------------------------


def test_open_operations_sums_remaining_plan_vaps():
    # Two released orders: one with 2 PLAN + 1 ACTUAL, one with 1 PLAN.
    sm = _FakeStateModel(
        [
            _FakeOrder(["PLAN", "PLAN", "ACTUAL"]),
            _FakeOrder(["PLAN"]),
        ]
    )
    assert WipState(WipMeasure.OPEN_OPERATIONS).count(sm) == 3


def test_open_operations_zero_when_all_executed():
    sm = _FakeStateModel([_FakeOrder(["ACTUAL", "ACTUAL"])])
    assert WipState(WipMeasure.OPEN_OPERATIONS).count(sm) == 0


def test_open_operations_zero_when_no_released_orders():
    sm = _FakeStateModel([])
    assert WipState(WipMeasure.OPEN_OPERATIONS).count(sm) == 0
