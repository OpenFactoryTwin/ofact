# tests/test_release_strategies.py — tests for release strategies (Order Pool Agent v2)
# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the test module for release strategies (Order Pool Agent v2).

Usage example:
    pytest ofact/twin/agent_control_v2/tests/test_release_strategies.py -q
"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ofact.twin.agent_control_v2.agent_context.order_pool import OrderPoolContext
from ofact.twin.agent_control_v2.utils.release_strategies import (
    CapacityControl,
    ConWIPCapacityControl,
    NoCapacityControl,
    Release,
    UrgencyBasedRelease,
    _get_unfinished_orders,
    _make_release_plan,
    delivery_date_based_sequence,
    get_order_pool,
    update_order_pool,
)


# ----------------------------
# Test helpers
# ----------------------------


class _FakeOrder:
    """Lightweight stand-in for ``Order`` with the attributes the release
    strategies actually inspect."""

    def __hash__(self):
        return id(self)

    def __init__(self, **kwargs):
        self.delivery_date_actual = kwargs.pop("delivery_date_actual", None)
        self.delivery_date_planned = kwargs.pop("delivery_date_planned", None)
        self.release_date_planned = kwargs.pop("release_date_planned", None)
        self.release_date_actual = kwargs.pop("release_date_actual", None)
        self.order_date = kwargs.pop("order_date", None)
        self.features_requested = kwargs.pop("features_requested", [])


def _make_agents_organization(current_round_cycle=0, requester_names=None):
    """Build a minimal agents-organization stub."""
    return SimpleNamespace(
        current_round_cycle=current_round_cycle,
        get_responder_agent_names=lambda: (requester_names or [], []),
    )


def _make_change_handler():
    """Build a minimal change-handler stub."""
    return SimpleNamespace(set_current_time=MagicMock())


def _fake_get_orders_in_progress(order_pool, at=None):
    """Replacement for the state-model helper: an order is 'in progress'
    when it has a ``release_date_actual``."""
    return [o for o in order_pool if o.release_date_actual is not None]


class _DummyCapacityControl(CapacityControl):
    """Minimal concrete ``CapacityControl`` for context-reset tests."""

    def __init__(self):
        super().__init__()
        self.reset_called = False

    def set_capacity_control_settings(self, settings):
        pass

    def new_release_allowed(self, requester_agent_name):
        return True, None

    def reset(self):
        self.reset_called = True
        super().reset()


class _DummyRelease(Release):
    """Minimal concrete ``Release`` for context-reset tests."""

    def __init__(self):
        super().__init__()
        self.reset_called = False

    def get_new_order(
        self,
        requester_name,
        order_pool,
        current_time,
        agent_name,
        agents_organization,
        change_handler,
    ):
        return order_pool, None

    def reset(self):
        self.reset_called = True
        super().reset()


# ----------------------------
# Tests: _get_unfinished_orders
# ----------------------------


class TestGetUnfinishedOrders:
    def test_returns_only_undelivered_orders(self):
        order1 = _FakeOrder(delivery_date_actual=None)
        order2 = _FakeOrder(delivery_date_actual=datetime(2024, 1, 1))
        result = _get_unfinished_orders([order1, order2])
        assert result == [order1]

    def test_returns_empty_for_all_delivered(self):
        order = _FakeOrder(delivery_date_actual=datetime(2024, 1, 1))
        assert _get_unfinished_orders([order]) == []

    def test_returns_all_when_none_delivered(self):
        order1 = _FakeOrder()
        order2 = _FakeOrder()
        assert _get_unfinished_orders([order1, order2]) == [order1, order2]

    def test_empty_pool_returns_empty(self):
        assert _get_unfinished_orders([]) == []


# ----------------------------
# Tests: _make_release_plan
# ----------------------------


class TestMakeReleasePlan:
    def test_includes_future_planned_release(self):
        order = _FakeOrder(
            release_date_planned=datetime(2024, 12, 1),
            release_date_actual=None,
        )
        result = _make_release_plan([order], datetime(2024, 1, 1))
        assert result == [order]

    def test_excludes_past_planned_release(self):
        order = _FakeOrder(
            release_date_planned=datetime(2024, 1, 1),
            release_date_actual=None,
        )
        result = _make_release_plan([order], datetime(2024, 12, 1))
        assert result == []

    def test_excludes_already_released(self):
        order = _FakeOrder(
            release_date_planned=datetime(2024, 12, 1),
            release_date_actual=datetime(2024, 1, 1),
        )
        result = _make_release_plan([order], datetime(2024, 1, 1))
        assert result == []

    def test_empty_pool_returns_empty(self):
        assert _make_release_plan([], datetime(2024, 1, 1)) == []


# ----------------------------
# Tests: delivery_date_based_sequence
# ----------------------------


class TestDeliveryDateBasedSequence:
    def test_sorts_by_delivery_date_planned_ascending(self):
        o1 = _FakeOrder(delivery_date_planned=datetime(2024, 3, 1))
        o2 = _FakeOrder(delivery_date_planned=datetime(2024, 1, 1))
        o3 = _FakeOrder(delivery_date_planned=datetime(2024, 2, 1))
        result = delivery_date_based_sequence([o1, o2, o3])
        assert result == [o2, o3, o1]

    def test_none_delivery_date_placed_last(self):
        o1 = _FakeOrder(delivery_date_planned=datetime(2024, 1, 1))
        o2 = _FakeOrder(delivery_date_planned=None)
        result = delivery_date_based_sequence([o1, o2])
        assert result == [o1, o2]

    def test_released_orders_first(self):
        o1 = _FakeOrder(
            delivery_date_planned=datetime(2024, 1, 1),
            release_date_actual=None,
        )
        o2 = _FakeOrder(
            delivery_date_planned=datetime(2024, 1, 1),
            release_date_actual=datetime(2024, 1, 1),
        )
        result = delivery_date_based_sequence([o1, o2])
        assert result == [o2, o1]

    def test_combined_sorting(self):
        o1 = _FakeOrder(
            delivery_date_planned=datetime(2024, 3, 1),
            release_date_actual=None,
        )
        o2 = _FakeOrder(
            delivery_date_planned=datetime(2024, 1, 1),
            release_date_actual=None,
        )
        o3 = _FakeOrder(
            delivery_date_planned=datetime(2024, 2, 1),
            release_date_actual=datetime(2024, 1, 15),
        )
        o4 = _FakeOrder(
            delivery_date_planned=None,
            release_date_actual=datetime(2024, 1, 10),
        )
        result = delivery_date_based_sequence([o1, o2, o3, o4])
        assert result == [o3, o4, o2, o1]

    def test_empty_orders_returns_empty(self):
        assert delivery_date_based_sequence([]) == []


# ----------------------------
# Tests: get_order_pool
# ----------------------------


class TestGetOrderPool:
    """get_order_pool delegates to _get_orders_in_progress from the state
    model; we monkeypatch it with a lightweight stub."""

    @pytest.fixture(autouse=True)
    def _patch_get_orders_in_progress(self, monkeypatch):
        monkeypatch.setattr(
            "ofact.twin.agent_control_v2.utils.release_strategies."
            "_get_orders_in_progress",
            _fake_get_orders_in_progress,
        )

    def test_returns_count_pool_and_release_plan(self):
        order1 = _FakeOrder(
            release_date_actual=datetime(2024, 1, 1),
            delivery_date_planned=datetime(2024, 2, 1),
        )
        order2 = _FakeOrder(
            release_date_actual=None,
            release_date_planned=datetime(2024, 12, 1),
            delivery_date_planned=datetime(2024, 3, 1),
        )
        count, pool, release_plan = get_order_pool(
            [order1, order2], datetime(2024, 6, 1)
        )
        assert count == 2
        assert pool == [order1, order2]
        assert release_plan == [order2]

    def test_filters_delivered_orders(self):
        order1 = _FakeOrder(delivery_date_actual=datetime(2024, 1, 1))
        order2 = _FakeOrder(delivery_date_actual=None)
        count, pool, release_plan = get_order_pool(
            [order1, order2], datetime(2024, 6, 1)
        )
        assert count == 1
        assert pool == [order2]
        assert release_plan == []

    def test_deduplicates_orders(self):
        order1 = _FakeOrder()
        count, pool, release_plan = get_order_pool(
            [order1, order1], datetime(2024, 6, 1)
        )
        assert count == 1
        assert pool == [order1]
        assert release_plan == []

    def test_empty_pool(self):
        count, pool, release_plan = get_order_pool([], datetime(2024, 1, 1))
        assert count == 0
        assert pool == []
        assert release_plan == []

    def test_already_started_sorted_before_not_started(self):
        order1 = _FakeOrder(
            release_date_actual=datetime(2024, 1, 1),
            delivery_date_planned=datetime(2024, 1, 15),
        )
        order2 = _FakeOrder(
            release_date_actual=None,
            delivery_date_planned=datetime(2024, 1, 10),
        )
        count, pool, _ = get_order_pool([order1, order2], datetime(2024, 6, 1))
        assert count == 2
        assert pool == [order1, order2]


# ----------------------------
# Tests: update_order_pool
# ----------------------------


class TestUpdateOrderPool:
    def test_merges_new_orders(self):
        order1 = _FakeOrder()
        order2 = _FakeOrder()
        pool, _ = update_order_pool([order1], [order2])
        assert pool == [order1, order2]

    def test_filters_delivered_after_merge(self):
        order1 = _FakeOrder(delivery_date_actual=None)
        order2 = _FakeOrder(delivery_date_actual=datetime(2024, 1, 1))
        pool, _ = update_order_pool([order1], [order2])
        assert pool == [order1]

    def test_no_new_orders(self):
        order = _FakeOrder()
        pool, trailing = update_order_pool([order], None)
        assert pool == [order]
        assert trailing is None


# ----------------------------
# Tests: CapacityControl (ABC)
# ----------------------------


class TestCapacityControlABC:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            CapacityControl()


# ----------------------------
# Tests: ConWIPCapacityControl
# ----------------------------


class TestConWIPCapacityControl:
    def test_allows_new_agent_under_limit(self):
        cc = ConWIPCapacityControl()
        cc.set_capacity_control_settings({"target_con_wip": 5})
        allowed, msg = cc.new_release_allowed("agent1")
        assert allowed is True
        assert msg == "REQUIRED"
        assert "agent1" in cc.active_oder_agents

    def test_allows_known_agent_when_not_over_limit(self):
        cc = ConWIPCapacityControl()
        cc.set_capacity_control_settings({"target_con_wip": 5})
        cc.new_release_allowed("agent1")
        allowed, msg = cc.new_release_allowed("agent1")
        assert allowed is True
        assert msg == "REQUIRED"

    def test_blocks_when_over_limit(self):
        cc = ConWIPCapacityControl()
        cc.set_capacity_control_settings({"target_con_wip": 1})
        cc.new_release_allowed("a1")
        cc.new_release_allowed("a2")
        allowed, msg = cc.new_release_allowed("a1")
        assert allowed is False
        assert msg is None
        assert "a1" not in cc.active_oder_agents

    def test_reset_clears_active_agents(self):
        cc = ConWIPCapacityControl()
        cc.new_release_allowed("a1")
        cc.new_release_allowed("a2")
        cc.reset()
        assert cc.active_oder_agents == set()

    def test_set_capacity_control_settings(self):
        cc = ConWIPCapacityControl()
        cc.set_capacity_control_settings({"target_con_wip": 3})
        assert cc.target_con_wip == 3

    def test_default_target_con_wip_is_none(self):
        cc = ConWIPCapacityControl()
        assert cc.target_con_wip is None


# ----------------------------
# Tests: NoCapacityControl
# ----------------------------


class TestNoCapacityControl:
    def test_always_allows(self):
        cc = NoCapacityControl()
        allowed, msg = cc.new_release_allowed("any_agent")
        assert allowed is True
        assert msg is None

    def test_settings_are_noop(self):
        cc = NoCapacityControl()
        cc.set_capacity_control_settings({"foo": "bar"})

    def test_inherits_capacity_control(self):
        assert isinstance(NoCapacityControl(), CapacityControl)


# ----------------------------
# Tests: Release (ABC)
# ----------------------------


class TestReleaseABC:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            Release()


# ----------------------------
# Tests: UrgencyBasedRelease
# ----------------------------


class TestUrgencyBasedRelease:
    def test_pops_first_order_with_features(self):
        order1 = _FakeOrder(features_requested=["f1"])
        order2 = _FakeOrder(features_requested=["f2"])
        release = UrgencyBasedRelease()
        pool, next_order = release.get_new_order(
            "req",
            [order1, order2],
            datetime(2024, 6, 1),
            "opa",
            _make_agents_organization(),
            _make_change_handler(),
        )
        assert pool == [order2]
        assert next_order is order1

    def test_continues_past_order_without_features(self):
        order1 = _FakeOrder(features_requested=[])
        order2 = _FakeOrder(features_requested=["f2"])
        release = UrgencyBasedRelease()
        pool, next_order = release.get_new_order(
            "req",
            [order1, order2],
            datetime(2024, 6, 1),
            "opa",
            _make_agents_organization(),
            _make_change_handler(),
        )
        assert pool == []
        assert next_order is order2

    def test_skips_order_with_future_release_date(self):
        order = _FakeOrder(
            release_date_planned=datetime(2024, 12, 1),
            features_requested=["f1"],
        )
        release = UrgencyBasedRelease()
        pool, next_order = release.get_new_order(
            "req",
            [order],
            datetime(2024, 6, 1),
            "opa",
            _make_agents_organization(),
            _make_change_handler(),
        )
        assert pool == [order]
        assert next_order is None

    def test_skips_order_with_future_order_date(self):
        order = _FakeOrder(
            order_date=datetime(2024, 7, 1),
            features_requested=["f1"],
        )
        release = UrgencyBasedRelease()
        pool, next_order = release.get_new_order(
            "req",
            [order],
            datetime(2024, 6, 1),
            "opa",
            _make_agents_organization(),
            _make_change_handler(),
        )
        assert pool == [order]
        assert next_order == datetime(2024, 7, 1)

    def test_empty_pool_returns_none(self):
        release = UrgencyBasedRelease()
        pool, next_order = release.get_new_order(
            "req",
            [],
            datetime(2024, 6, 1),
            "opa",
            _make_agents_organization(),
            _make_change_handler(),
        )
        assert pool == []
        assert next_order is None

    def test_last_request_tracking(self):
        order = _FakeOrder(release_date_planned=datetime(2024, 12, 1))
        release = UrgencyBasedRelease()
        org = _make_agents_organization(current_round_cycle=0)
        release.get_new_order(
            "agent1",
            [order],
            datetime(2024, 6, 1),
            "opa",
            org,
            _make_change_handler(),
        )
        assert release.last_request["round"] == 0
        assert release.last_request["requesters"] == ["agent1"]

    def test_time_advancement_when_all_requesters_seen(self):
        order = _FakeOrder(
            order_date=datetime(2024, 7, 1),
            features_requested=["f1"],
        )
        release = UrgencyBasedRelease()
        release.last_request = {"round": 0, "requesters": ["a1"]}
        ch = _make_change_handler()
        org = _make_agents_organization(current_round_cycle=1, requester_names=["a1"])
        release.get_new_order(
            "req",
            [order],
            datetime(2024, 6, 1),
            "opa",
            org,
            ch,
        )
        ch.set_current_time.assert_called_once_with(datetime(2024, 7, 1))
        assert release.last_request["round"] == 1
        assert release.last_request["requesters"] == ["req"]

    def test_no_time_advancement_without_all_requesters(self):
        order = _FakeOrder(
            order_date=datetime(2024, 7, 1),
            features_requested=["f1"],
        )
        release = UrgencyBasedRelease()
        release.last_request = {"round": 0, "requesters": ["a1"]}
        ch = _make_change_handler()
        org = _make_agents_organization(
            current_round_cycle=1, requester_names=["a1", "a2"]
        )
        release.get_new_order(
            "req",
            [order],
            datetime(2024, 6, 1),
            "opa",
            org,
            ch,
        )
        ch.set_current_time.assert_not_called()
        assert release.last_request["round"] == 1
        assert release.last_request["requesters"] == ["req"]

    def test_reset_clears_last_request(self):
        release = UrgencyBasedRelease()
        release.last_request = {"round": 5, "requesters": ["a", "b"]}
        release.reset()
        assert release.last_request == {"round": 0, "requesters": []}


# ----------------------------
# Tests: OrderPoolContext
# ----------------------------


class TestOrderPoolContext:
    def test_default_values(self):
        ctx = OrderPoolContext()
        assert ctx.order_queue == []
        assert isinstance(ctx.capacity_control, NoCapacityControl)
        assert isinstance(ctx.release_strategy, UrgencyBasedRelease)
        assert ctx.sequence_creation is get_order_pool
        assert ctx.orders_limit is None
        assert ctx.target_con_wip is None

    def test_custom_values(self):
        cc = ConWIPCapacityControl()
        rel = UrgencyBasedRelease()
        ctx = OrderPoolContext(
            order_queue=[1, 2],
            capacity_control=cc,
            release_strategy=rel,
            orders_limit=10,
            target_con_wip=5,
        )
        assert ctx.order_queue == [1, 2]
        assert ctx.capacity_control is cc
        assert ctx.release_strategy is rel
        assert ctx.orders_limit == 10
        assert ctx.target_con_wip == 5

    def test_reset_clears_order_queue(self):
        ctx = OrderPoolContext(order_queue=[1, 2, 3])
        ctx.reset()
        assert ctx.order_queue == []

    def test_reset_calls_capacity_control_reset(self):
        cc = _DummyCapacityControl()
        ctx = OrderPoolContext(capacity_control=cc)
        ctx.reset()
        assert cc.reset_called is True

    def test_reset_calls_release_strategy_reset(self):
        rel = _DummyRelease()
        ctx = OrderPoolContext(release_strategy=rel)
        ctx.reset()
        assert rel.reset_called is True

    def test_reset_propagates_to_all(self):
        cc = _DummyCapacityControl()
        rel = _DummyRelease()
        ctx = OrderPoolContext(
            order_queue=[1, 2],
            capacity_control=cc,
            release_strategy=rel,
        )
        ctx.reset()
        assert ctx.order_queue == []
        assert cc.reset_called is True
        assert rel.reset_called is True
