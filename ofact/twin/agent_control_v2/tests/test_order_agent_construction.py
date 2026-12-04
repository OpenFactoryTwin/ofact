# tests/test_order_agent_construction.py — tests for OrderAgentFactory (T-0057)
# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the test module for the Order Agent factory (T-0057).

Covers the SPADE ``OrderAgentFactory``: the factory creates an Order Agent named
``order_agent_<identification>`` and awaits ``agent.start()`` before returning
the handle (F-3 readiness gate: SPADE's ``start()`` resolves only after
``setup()`` and all behaviours are running, so a directly addressed CFP cannot
arrive before the Order Agent can match it); it is idempotent (existing handle
returned, no duplicate); and the ``ENSURE_ORDER_AGENT`` release state delegates
to the real factory. The SPADE platform cannot run in the test env, so the
spawn path is characterised with a fake agent class (an external-boundary stub,
not a domain mock). End-to-end SPADE verification is deferred to T-0052 (M7).

Usage example::

    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control_v2/tests/test_order_agent_construction.py -q
"""

import asyncio

import ofact.settings

# Pre-existing env import block: v2's time_provider and contact_provider read
# TIME_PROVIDER_* / CONTACT_PROVIDER_* from ofact.settings at import time.
# conftest patches setup_dual_logger but not these; stub them here BEFORE
# importing states.release (-> states.basic -> time_provider).
for _n in (
    "TIME_PROVIDER_PORT",
    "TIME_PROVIDER_URL",
    "TIME_PROVIDER_TIMEOUT",
    "CONTACT_PROVIDER_PORT",
    "CONTACT_PROVIDER_URL",
):
    setattr(ofact.settings, _n, 0)

from ofact.twin.agent_control_v2.states.release import (  # noqa: E402
    DISPATCH,
    EnsureOrderAgentState,
)
from ofact.twin.agent_control_v2.agent_context.order_pool import (  # noqa: E402
    OrderPoolContext,
)
from ofact.twin.agent_control_v2.utils.order_agent_factory import (  # noqa: E402
    OrderAgentFactory,
    SpadeOrderAgentFactory,
)
from ofact.twin.state_model.sales import Order  # noqa: E402


# ----------------------------
# Test helpers (collaborator stubs only)
# ----------------------------


def _fake_agent_class():
    """Return a fresh fake ``OrderAgent``-shaped class with its own instance list.

    The real ``OrderAgent`` connects to XMPP in ``start()``; this fake records
    construction + start so the factory's spawn path is testable without SPADE.
    A fresh class per test avoids shared mutable state across tests.
    """

    class _FakeOrderAgent:
        instances = []

        def __init__(self, name):
            self.name = name
            self.start_called = False
            _FakeOrderAgent.instances.append(self)

        async def start(self):
            await asyncio.sleep(0)  # force a real scheduling point in start()
            self.start_called = True  # set only once start() has completed

    return _FakeOrderAgent


def _order(identification):
    """Build a real ``Order`` with only an identification (the factory reads only that)."""
    return Order(identification=identification)


class _FakeReleaseAgent:
    """Minimal agent stand-in: shared KB + context (mirrors test_release_states)."""

    def __init__(self, context):
        self.context = context
        self._kb = {}

    def set(self, key, value):
        self._kb[key] = value

    def get(self, key):
        return self._kb.get(key)


async def _ensure(factory, order):
    """Call the async factory inside a running loop; the returned handle's
    ``start()`` must have completed (F-3 readiness gate)."""
    handle = await factory.ensure_order_agent(order)
    assert handle.start_called is True  # start() completed before return
    return handle


async def _run_state(state, agent):
    """Drive a release state once; the factory await makes the fake ``start()``
    complete inside ``state.run()`` (F-3 readiness gate)."""
    state.agent = agent
    await state.run()
    return state


# =============================
# Tests
# =============================


def test_spade_factory_satisfies_order_agent_factory_protocol():
    # AC#1: a concrete implementation exists and conforms to the interface.
    assert isinstance(SpadeOrderAgentFactory(), OrderAgentFactory)


def test_factory_creates_order_agent_with_correct_name_and_awaits_start():
    fake = _fake_agent_class()
    factory = SpadeOrderAgentFactory(agent_class=fake)
    handle = asyncio.run(_ensure(factory, _order(42)))
    assert isinstance(handle, fake)
    assert handle.name == "order_agent_42"
    assert handle.start_called is True  # agent.start() was awaited and completed
    assert len(fake.instances) == 1


def test_factory_is_idempotent_returns_existing_no_duplicate():
    fake = _fake_agent_class()
    factory = SpadeOrderAgentFactory(agent_class=fake)
    order = _order(7)

    async def _twice():
        first = await factory.ensure_order_agent(order)
        second = await factory.ensure_order_agent(order)
        return first, second

    first, second = asyncio.run(_twice())
    assert first is second  # AC#3: existing handle returned
    assert first.start_called is True
    assert len(fake.instances) == 1  # no duplicate construction


def test_factory_creates_distinct_agents_for_distinct_orders():
    fake = _fake_agent_class()
    factory = SpadeOrderAgentFactory(agent_class=fake)

    async def _both():
        a = await factory.ensure_order_agent(_order(1))
        b = await factory.ensure_order_agent(_order(2))
        return a, b

    a, b = asyncio.run(_both())
    assert a is not b
    assert a.name == "order_agent_1"
    assert b.name == "order_agent_2"
    assert a.start_called and b.start_called
    assert len(fake.instances) == 2


def test_ensure_order_agent_state_delegates_to_real_factory():
    # AC#6: the ENSURE_ORDER_AGENT state calls the real factory (not a fake).
    fake = _fake_agent_class()
    factory = SpadeOrderAgentFactory(agent_class=fake)
    order = _order(99)
    agent = _FakeReleaseAgent(OrderPoolContext())
    agent.set("current_candidate", order)
    state = asyncio.run(_run_state(EnsureOrderAgentState(factory), agent))
    assert state.next_state == DISPATCH
    assert len(fake.instances) == 1  # factory called once for the candidate
    assert fake.instances[0].name == "order_agent_99"
    assert fake.instances[0].start_called is True
