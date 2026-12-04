# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the Order Agent factory module.

Provides the ``OrderAgentFactory`` interface and its SPADE-platform
implementation ``SpadeOrderAgentFactory``: the mechanism by which the OPA
creates an Order Agent on release when none exists for the order (ADR 0011
Decision 5, T-0057). The ``ENSURE_ORDER_AGENT`` release state delegates to it.
Creating a live SPADE agent means instantiating ``OrderAgent`` and awaiting
``agent.start()`` (F-3 readiness gate, E-011): a running ``DigitalTwinAgent``
exposes no direct spawn-from-agent API, so SPADE's ``Agent.start()`` is the
established workaround (OQ-5 resolution, recorded in ADR 0011's Consequences),
and since the 2026-10-25 live run proved the fire-and-forget variant loses
directly addressed CFPs in the startup window, the factory now awaits
``start()``: SPADE resolves it only after ``setup()`` and all behaviours are
running, so a directly addressed CFP cannot arrive before the Order Agent can
match it. End-to-end SPADE verification is deferred to T-0052 (M7); tests
inject a fake agent class to characterise the spawn path without a
SPADE/XMPP server.

Usage example::

    from ofact.twin.agent_control_v2.utils.order_agent_factory import (
        SpadeOrderAgentFactory,
    )

    # injected into the OPA by the v2 SimulationStarter (T-0052)
    factory = SpadeOrderAgentFactory()
    # async: creates + awaits start(), returns the ready handle
    agent = await factory.ensure_order_agent(order)
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Protocol, runtime_checkable

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
if TYPE_CHECKING:
    from ofact.twin.agent_control_v2.agents.order import OrderAgent
    from ofact.twin.agent_control_v2.config.agent_config import OrderAgentConfig
    from ofact.twin.state_model.sales import Order

# No module-level side effects: ``OrderAgent`` is imported lazily on first use so
# this module does not pull the behaviours/contact-provider chain at load time.


@runtime_checkable
class OrderAgentFactory(Protocol):
    """Authoritative factory interface: ensure an Order Agent exists for an Order.

    Creates the Order Agent if absent and returns its handle. Idempotent: a
    second call for the same ``Order`` returns the existing handle and creates
    no duplicate (ADR 0011 Decision 5). The factory creates only the OrderAgent;
    the OrderAgent's own SubOrderAgent creation (ADR 0008) is untouched.

    The method is async since the F-3 readiness gate (E-011, 2026-10-25):
    ``await ensure_order_agent(order)`` resolves only once the created agent is
    ready to receive messages, which closes the startup race the live run
    observed (directly addressed CFPs dropped by SPADE's ``No behaviour
    matched`` before the agent's behaviours were registered).

    ``states/release.py`` declares the release FSM's structural
    ``OrderAgentFactory`` Protocol as ``ensure_order_agent(order) ->
    Optional[OrderAgent]`` (consolidated from an interim ``-> None`` variant):
    ``ENSURE_ORDER_AGENT`` stages the returned handle on the FSM blackboard
    under ``ensured_order_agent``, and ``DISPATCH`` uses it to address the
    ``release_order`` CFP directly (``receivers=[str(handle.jid)]``, ADR 0011
    F-2 amendment); a ``None`` return keeps discovery-based dispatch
    (``pool`` mode, test fakes). This concrete implementation satisfies both:
    it returns the handle (this interface) and is structurally compatible
    with the FSM's ``Optional`` variant at runtime.
    """

    def ensure_order_agent(self, order: Order) -> OrderAgent:
        """Ensure an Order Agent exists for ``order``; return its handle.

        Async: resolves only once the agent is ready to receive messages.

        :param order: The Order to ensure an Order Agent for.
        :return: The Order Agent handle (existing if already created).
        """
        ...


class SpadeOrderAgentFactory:
    """Concrete ``OrderAgentFactory`` using the SPADE ``Agent.start()`` mechanism.

    Creates an ``OrderAgent`` named ``order_agent_<identification>`` and
    awaits ``agent.start()`` (F-3 readiness gate, E-011). SPADE's
    ``Agent.start()`` is the established workaround for spawning an agent
    from within an agent -- a running ``DigitalTwinAgent`` has no direct
    platform/AMS spawn API (OQ-5) -- and it resolves only after XMPP connect,
    ``setup()`` and all behaviour registrations, so awaiting it guarantees the
    directly addressed release CFP finds a behaviour to match (the 2026-10-25
    live run proved the fire-and-forget variant drops those CFPs in the
    startup window). End-to-end verification is deferred to T-0052 (M7).

    ``agent_class`` defaults to the real ``OrderAgent`` (resolved lazily on
    first use so importing this module does not pull the behaviours/contact
    -provider chain). Tests inject a fake agent class to characterise the
    spawn path without a SPADE/XMPP server.
    """

    def __init__(
        self,
        agent_class: Optional[type[OrderAgent]] = None,
        config: Optional[OrderAgentConfig] = None,
    ) -> None:
        self._agent_class: Optional[type[OrderAgent]] = agent_class
        self._config: Optional[OrderAgentConfig] = config  # scenario OA defaults
        self._agents: dict[int, OrderAgent] = {}

    @property
    def agents(self) -> list[OrderAgent]:
        """The Order Agents created so far."""
        return list(self._agents.values())

    async def ensure_order_agent(self, order: Order) -> OrderAgent:
        """Ensure an Order Agent exists for ``order``; return its ready handle.

        Idempotent: returns the existing handle if an Order Agent was already
        created for ``order.identification``. Must be called within a running
        event loop (the release FSM's loop); the awaited ``agent.start()``
        resolves only once the agent's behaviours can match incoming messages
        (F-3 readiness gate -- closes the startup race observed live in the
        2026-10-25 AC#3 demo run).

        :param order: The Order to ensure an Order Agent for.
        :return: The Order Agent handle (existing if already created).
        """
        existing = self._agents.get(order.identification)
        if existing is not None:
            return existing
        agent = self._build_agent(order)
        agent.order = order  # T-0082: OA knows its Order (completion evaluation)
        # F-3 readiness gate (E-011): SPADE Agent.start() resolves only after
        # setup() + behaviour registration; awaiting it closes the startup race.
        await agent.start()
        self._agents[order.identification] = agent
        return agent

    def _build_agent(self, order: Order) -> OrderAgent:
        """Resolve the agent class (lazily) and construct a named Order Agent."""
        agent_class = self._agent_class
        if agent_class is None:
            from ofact.twin.agent_control_v2.agents.order import OrderAgent

            agent_class = OrderAgent
            self._agent_class = agent_class
        name = f"order_agent_{order.identification}"
        if self._config is None:
            return agent_class(name)
        return agent_class(name, config=self._config)
