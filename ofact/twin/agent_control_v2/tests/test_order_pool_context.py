# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the pytest module for the OrderPoolContext release-FSM
extensions (T-0054).

Covers WIP accounting exposure (``wip_state`` + configured measure), the
``priority_sequence`` + ``cursor`` non-destructive advance / end-of-sequence /
reset, the ``rebuild_priority_sequence`` strategy dispatch (urgency /
due_date / fifo / unknown), and the ``in_negotiation`` add / remove / skip
behaviour, plus the anchored-order skip in ``next_candidate`` and the
released-partition characterisation of the sequencing functions (T-0081).
One behaviour per test; real ``OrderPoolContext`` and real ``Order``;
lightweight stubs only for the heavy ``StateModel`` and order-agent
collaborators (per ``agent_control_v2/AGENTS.md``).

Usage example:
    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control_v2/tests/test_order_pool_context.py -q
"""

import pytest
from datetime import datetime

from ofact.twin.agent_control_v2.agent_context.order_pool import OrderPoolContext
from ofact.twin.agent_control_v2.config.release_config import PriorityConfig, WipMeasure
from ofact.twin.agent_control_v2.utils.release_strategies import (
    WipState,
    delivery_date_based_sequence,
    get_order_pool,
)
from ofact.twin.state_model.sales import Order


# ----------------------------
# Test helpers (collaborator stubs only)
# ----------------------------


class _FakeStateModel:
    """Stand-in for ``StateModel`` -- returns a fixed in-progress order list."""

    def __init__(self, orders_in_progress=None):
        self._orders_in_progress = orders_in_progress or []

    def get_orders_in_progress(self):
        return self._orders_in_progress


class _FakeOrderAgent:
    """Order agent exposing its order's release + completion (T-0046 contract)."""

    def __init__(self, released: bool, completed: bool):
        self.released = released
        self.completed = completed


def _order(
    identification,
    urgent=None,
    delivery_date_planned=None,
    release_date_actual=None,
):
    """Build a real ``Order`` with only the fields the release FSM reads."""
    return Order(
        identification=identification,
        urgent=urgent,
        delivery_date_planned=delivery_date_planned,
        release_date_actual=release_date_actual,
    )


# ----------------------------
# WIP accounting (AC #1)
# ----------------------------


def test_wip_state_default_measure_is_released_in_progress():
    ctx = OrderPoolContext()
    assert ctx.wip_state.measure is WipMeasure.RELEASED_ORDERS_IN_PROGRESS


def test_wip_count_reads_through_state_model():
    ctx = OrderPoolContext()
    sm = _FakeStateModel([_order(1), _order(2), _order(3)])
    assert ctx.wip_state.count(sm) == 3


def test_wip_count_active_order_agents_reads_the_released_ledger():
    ctx = OrderPoolContext()
    ctx.wip_state = WipState(WipMeasure.ACTIVE_ORDER_AGENTS)
    ctx.register_release(1, "order_agent_1@localhost", "r1")
    ctx.register_release(2, "order_agent_2@localhost", "r2")
    ctx.complete_release("r1")
    assert ctx.wip_state.count(_FakeStateModel(), ctx) == 1


def test_release_writes_the_ledger_entry():
    ctx = OrderPoolContext()
    ctx.register_release(1, "order_agent_1@localhost", "r1")
    assert (ctx.released, ctx.released_requests) == (
        {1: "order_agent_1@localhost"},
        {"r1": 1},
    )


def test_completion_removes_the_ledger_entry():
    ctx = OrderPoolContext()
    ctx.register_release(1, "order_agent_1@localhost", "r1")
    assert (ctx.complete_release("r1"), ctx.released) == (1, {})


def test_duplicate_completion_changes_nothing():
    ctx = OrderPoolContext()
    ctx.register_release(1, "order_agent_1@localhost", "r1")
    ctx.register_release(2, "order_agent_2@localhost", "r2")
    ctx.complete_release("r1")
    assert (ctx.complete_release("r1"), ctx.released) == (
        None,
        {2: "order_agent_2@localhost"},
    )


# ----------------------------
# rebuild_priority_sequence -- strategy dispatch (AC #4)
# ----------------------------


def test_rebuild_urgency_sorts_descending_by_default():
    ctx = OrderPoolContext()
    ctx.order_queue = [
        _order(1, urgent=1),
        _order(2, urgent=3),
        _order(3, urgent=None),  # None treated as not urgent
    ]
    ctx.rebuild_priority_sequence(PriorityConfig())  # urgency, descending=True
    assert [o.identification for o in ctx.priority_sequence] == [2, 1, 3]
    assert ctx.cursor == 0


def test_rebuild_urgency_ascending_when_descending_false():
    ctx = OrderPoolContext()
    ctx.order_queue = [
        _order(1, urgent=1),
        _order(2, urgent=3),
        _order(3, urgent=None),
    ]
    ctx.rebuild_priority_sequence(PriorityConfig(strategy="urgency", descending=False))
    assert [o.identification for o in ctx.priority_sequence] == [3, 1, 2]


def test_rebuild_due_date_sorts_none_last_descending():
    ctx = OrderPoolContext()
    ctx.order_queue = [
        _order(1, delivery_date_planned=200),
        _order(2, delivery_date_planned=100),
        _order(3, delivery_date_planned=None),  # last regardless of direction
    ]
    ctx.rebuild_priority_sequence(PriorityConfig(strategy="due_date", descending=True))
    assert [o.identification for o in ctx.priority_sequence] == [1, 2, 3]


def test_rebuild_due_date_ascending_keeps_none_last():
    ctx = OrderPoolContext()
    ctx.order_queue = [
        _order(1, delivery_date_planned=200),
        _order(2, delivery_date_planned=100),
        _order(3, delivery_date_planned=None),
    ]
    ctx.rebuild_priority_sequence(PriorityConfig(strategy="due_date", descending=False))
    assert [o.identification for o in ctx.priority_sequence] == [2, 1, 3]


def test_rebuild_fifo_preserves_pool_order():
    ctx = OrderPoolContext()
    ctx.order_queue = [
        _order(1, urgent=3, delivery_date_planned=200),
        _order(2, urgent=1, delivery_date_planned=100),
    ]
    ctx.rebuild_priority_sequence(PriorityConfig(strategy="fifo", descending=True))
    assert [o.identification for o in ctx.priority_sequence] == [1, 2]


def test_rebuild_resets_cursor_to_zero():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1), _order(2)]
    ctx.cursor = 7
    ctx.rebuild_priority_sequence(PriorityConfig())
    assert ctx.cursor == 0


def test_rebuild_priority_sequence_is_a_permutation_of_pool():
    # rebuild prioritises only; it must not drop or duplicate orders
    # (UPDATE owns intake filtering, ADR 0011).
    ctx = OrderPoolContext()
    pool = [_order(1, urgent=2), _order(2, urgent=1), _order(3, urgent=3)]
    ctx.order_queue = pool
    ctx.rebuild_priority_sequence(PriorityConfig())
    assert set(ctx.priority_sequence) == set(pool)


def test_rebuild_unknown_strategy_raises():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    with pytest.raises(ValueError):
        ctx.rebuild_priority_sequence(PriorityConfig(strategy="bogus"))


# ----------------------------
# next_candidate -- non-destructive advance (AC #2)
# ----------------------------


def test_next_candidate_returns_first_and_advances_cursor():
    ctx = OrderPoolContext()
    ctx.priority_sequence = [_order(1), _order(2), _order(3)]
    candidate = ctx.next_candidate()
    assert candidate.identification == 1
    assert ctx.cursor == 1


def test_next_candidate_advances_through_sequence_in_order():
    ctx = OrderPoolContext()
    ctx.priority_sequence = [_order(1), _order(2), _order(3)]
    ids = [ctx.next_candidate().identification for _ in range(3)]
    assert ids == [1, 2, 3]
    assert ctx.cursor == 3


def test_next_candidate_does_not_mutate_priority_sequence():
    ctx = OrderPoolContext()
    seq = [_order(1), _order(2)]
    ctx.priority_sequence = seq
    ctx.next_candidate()
    assert ctx.priority_sequence is seq
    assert [o.identification for o in ctx.priority_sequence] == [1, 2]


def test_next_candidate_end_of_sequence_returns_none():
    ctx = OrderPoolContext()
    ctx.priority_sequence = [_order(1)]
    ctx.next_candidate()
    assert ctx.next_candidate() is None


def test_next_candidate_empty_sequence_returns_none():
    ctx = OrderPoolContext()
    assert ctx.next_candidate() is None


# ----------------------------
# in_negotiation -- add / remove / skip (AC #3)
# ----------------------------


def test_mark_in_negotiation_adds_order_identification():
    ctx = OrderPoolContext()
    ctx.mark_in_negotiation(_order(42))
    assert 42 in ctx.in_negotiation


def test_unmark_in_negotiation_removes_order_identification():
    ctx = OrderPoolContext()
    order = _order(42)
    ctx.mark_in_negotiation(order)
    ctx.unmark_in_negotiation(order)
    assert 42 not in ctx.in_negotiation


def test_unmark_in_negotiation_is_idempotent():
    ctx = OrderPoolContext()
    ctx.unmark_in_negotiation(_order(99))  # never reserved -> no error
    assert ctx.in_negotiation == set()


def test_next_candidate_skips_orders_in_negotiation():
    ctx = OrderPoolContext()
    ctx.priority_sequence = [_order(1), _order(2), _order(3)]
    ctx.mark_in_negotiation(_order(1))  # first candidate dispatched
    assert ctx.next_candidate().identification == 2
    assert ctx.cursor == 2


def test_next_candidate_all_in_negotiation_returns_none():
    ctx = OrderPoolContext()
    ctx.priority_sequence = [_order(1), _order(2)]
    ctx.mark_in_negotiation(_order(1))
    ctx.mark_in_negotiation(_order(2))
    assert ctx.next_candidate() is None


def test_unmark_makes_order_releasable_again_after_rebuild():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1), _order(2)]
    ctx.rebuild_priority_sequence(PriorityConfig())
    ctx.mark_in_negotiation(_order(1))  # dispatched -> skipped
    assert ctx.next_candidate().identification == 2
    ctx.unmark_in_negotiation(_order(1))  # proposal resolved
    ctx.rebuild_priority_sequence(PriorityConfig())  # fresh cycle, cursor reset
    assert ctx.next_candidate().identification == 1


# ----------------------------
# next_candidate -- anchored-order skip (T-0081)
# ----------------------------


def test_next_candidate_skips_anchored_order():
    ctx = OrderPoolContext()
    ctx.priority_sequence = [
        _order(1, release_date_actual=datetime(2026, 10, 24, 8, 0)),
        _order(2),
        _order(3),
    ]
    assert ctx.next_candidate().identification == 2  # O1 anchored -> skipped
    assert ctx.cursor == 2
    assert ctx.next_candidate().identification == 3  # unanchored O3 still offered


def test_next_candidate_all_anchored_returns_none():
    ctx = OrderPoolContext()
    ctx.priority_sequence = [
        _order(1, release_date_actual=datetime(2026, 10, 24, 8, 0)),
        _order(2, release_date_actual=datetime(2026, 10, 24, 9, 0)),
    ]
    assert ctx.next_candidate() is None  # pool exit: nothing dispatchable left
    assert ctx.cursor == 2


def test_next_candidate_skips_anchored_and_in_negotiation_independently():
    ctx = OrderPoolContext()
    anchored = _order(1, release_date_actual=datetime(2026, 10, 24, 8, 0))
    negotiating = _order(2)
    ctx.priority_sequence = [anchored, negotiating, _order(3)]
    ctx.mark_in_negotiation(negotiating)
    assert ctx.next_candidate().identification == 3


# ----------------------------
# Released-order partitioning in the sequencing functions (T-0081
# characterisation: released orders move to the front, never filtered)
# ----------------------------


def test_delivery_date_based_sequence_partitions_released_orders_to_front():
    anchored = _order(
        1, delivery_date_planned=200, release_date_actual=datetime(2026, 1, 1)
    )
    pending_early = _order(2, delivery_date_planned=100)
    pending_late = _order(3, delivery_date_planned=None)
    sequence = delivery_date_based_sequence([pending_early, anchored, pending_late])
    assert [o.identification for o in sequence] == [1, 2, 3]


def test_get_order_pool_orders_released_orders_first_not_filtered():
    released = _order(
        1, delivery_date_planned=100, release_date_actual=datetime(2026, 1, 1)
    )
    pending = _order(2, delivery_date_planned=200)
    count, pool, planned_release = get_order_pool(
        [pending, released], datetime(2026, 2, 1)
    )
    assert count == 2  # in progress + not started, both stay in the pool
    assert [o.identification for o in pool] == [1, 2]  # released first
    assert planned_release == []  # none has a planned release date


# ----------------------------
# reset (AC #6)
# ----------------------------


def test_reset_clears_release_fsm_state():
    ctx = OrderPoolContext()
    ctx.priority_sequence = [_order(1)]
    ctx.cursor = 5
    ctx.in_negotiation = {1, 2}
    ctx.order_agents = [_FakeOrderAgent(True, False)]
    ctx.release_requested = True
    ctx.released_orders_total = 7
    ctx.reset()
    assert ctx.priority_sequence == []
    assert ctx.cursor == 0
    assert ctx.in_negotiation == set()
    assert ctx.order_agents == []
    assert ctx.release_requested is False
    assert ctx.released_orders_total == 0


def test_reset_preserves_wip_state_measure():
    # wip_state holds no accumulated state (pure query) so reset must not
    # touch it; the configured measure survives a reset.
    ctx = OrderPoolContext()
    ctx.wip_state = WipState(WipMeasure.OPEN_OPERATIONS)
    ctx.reset()
    assert ctx.wip_state.measure is WipMeasure.OPEN_OPERATIONS
