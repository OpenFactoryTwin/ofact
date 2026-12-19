# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the Order Pool Agent module.

The OrderPoolAgent performs order release: it decides which order enters the
shop floor and when (order_pool_agent.md). It holds the State Model reference
and an ``OrderPoolContext`` and wires the release behaviours per ADR 0011: the
one-shot ``OrderPoolInitBehaviour`` (Block 0), the cyclic
``OrderPoolReleaseFSMBehaviour`` (Blocks 1-4) and ``OrderReleaseEvaluateProposals``
(Block 4 evaluation).

OA instantiation (agents.md D1):

- ``per_order``: the OPA creates one OA per order on first release via the
  ``OrderAgentFactory``.
- ``pool``: OAs are created by the starter; the OPA creates none.

Usage example::

    agent = OrderPoolAgent("order_pool_agent", state_model=sm)
    await agent.setup()
"""

# Imports Part 1: Standard Imports
from copy import deepcopy
from typing import Any, Optional
from uuid import uuid4

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.agent_context.order_pool import OrderPoolContext
from ofact.twin.agent_control_v2.agents.basic import DigitalTwinAgent
from ofact.twin.agent_control_v2.behaviours.order_pool import (
    OrderPoolCompletionBehaviour,
    OrderPoolInitBehaviour,
    OrderPoolReleaseFSMBehaviour,
    OrderReleaseEvaluateProposals,
)
from ofact.twin.agent_control_v2.utils.template_store import TemplateStore
from ofact.twin.agent_control_v2.config.agent_config import AgentSystemConfig, OAMode
from ofact.twin.agent_control_v2.config.release_config import (
    ExecutionConfig,
    ImmediateConfig,
    InitConfig,
    PriorityConfig,
    ReleaseConfig,
    TerminationConfig,
    TriggerConfig,
)
from ofact.twin.agent_control_v2.states.release import (
    OrderAgentFactory,
    wip_measure_of,
)
from ofact.twin.agent_control_v2.utils.release_strategies import WipState
from ofact.twin.agent_control_v2.services.work_order_resolver import WorkOrderResolver
from ofact.twin.agent_control_v2.utils.messaging_models import (
    EntityRequestCFP,
    RequestedItem,
)
from ofact.twin.state_model.sales import Order

# setup
logger = setup_dual_logger()


def _default_release_config() -> ReleaseConfig:
    """Default ``ReleaseConfig`` used when none is injected (release on the first candidate)."""
    return ReleaseConfig(
        trigger=TriggerConfig(),
        criterion=ImmediateConfig(),
        priority=PriorityConfig(),
        execution=ExecutionConfig(),
        termination=TerminationConfig(),
        init=InitConfig(),
    )


def _release_destination_ids(order: Order) -> list[int]:
    """Where the Order's last VAPs can end; empty without an active resolver (agent-only runs)."""
    try:
        return WorkOrderResolver.active().final_destination_ids(order)
    except RuntimeError:
        return []


class _NoOpOrderAgentFactory:
    """Factory that creates no agent (no-op fallback).

    Used in ``pool`` mode (OAs exist already) and as no-SPADE fallback in tests.
    Conforms structurally to the ``OrderAgentFactory`` Protocols.

    :param warn: log a warning per call (fallback) or stay quiet (pool mode).
    """

    def __init__(self, warn: bool = True) -> None:
        self._warn = warn

    async def ensure_order_agent(self, order: Order) -> None:
        if self._warn:
            logger.warning(
                "NoOpOrderAgentFactory.ensure_order_agent called for order %s; "
                "inject SpadeOrderAgentFactory via the starter for real Order-Agent creation",
                order.identification,
                extra={"obj_id": "order-pool-agent"},
            )


class OrderPoolAgent(DigitalTwinAgent):
    """Releases orders into the factory (Blocks 0-5 of order_pool_agent.md).

    :param name: agent name.
    :param state_model: State Model reference (order pool source, WIP measures).
    :param release_config: release configuration (ADR 0010); defaults to ``_default_release_config()``.
    :param system_config: system-level config (OA mode).
    :param order_agent_factory: creates OAs on release (``per_order`` only).
    """

    def __init__(
        self,
        name: str,
        state_model: Optional[Any] = None,
        release_config: Optional[ReleaseConfig] = None,
        system_config: Optional[AgentSystemConfig] = None,
        order_agent_factory: Optional[OrderAgentFactory] = None,
        **kwargs,
    ):
        super().__init__(name, config=release_config, **kwargs)
        self.state_model = state_model
        self.system_config: AgentSystemConfig = system_config or AgentSystemConfig()
        self.context: OrderPoolContext = OrderPoolContext()
        if release_config is not None:  # the configured WIP measure counts the WIP
            self.context.wip_state = WipState(wip_measure_of(release_config.criterion))
        self._order_agent_factory: Optional[OrderAgentFactory] = order_agent_factory
        self._order_to_cfp: dict = {}

    def copy(self):
        agent_copy = super().copy()
        agent_copy.state_model = self.state_model
        agent_copy.system_config = self.system_config
        agent_copy.context = deepcopy(self.context)
        agent_copy._order_agent_factory = self._order_agent_factory
        agent_copy._order_to_cfp = {}
        return agent_copy

    def _resolve_factory(self) -> OrderAgentFactory:
        """Pick the OA factory for the configured OA mode."""
        if self.system_config.oa_mode is OAMode.POOL:
            return _NoOpOrderAgentFactory(warn=False)  # OAs are created by the starter
        return self._order_agent_factory or _NoOpOrderAgentFactory()

    async def setup(self):
        await super().setup()
        config: ReleaseConfig = self.config or _default_release_config()
        factory = self._resolve_factory()

        self.add_behaviour(OrderPoolInitBehaviour(config.init))  # Block 0
        self.add_behaviour(  # Blocks 1-4
            OrderPoolReleaseFSMBehaviour(
                config, factory, self._build_cfp, self._read_proposal
            )
        )
        self.add_behaviour(OrderReleaseEvaluateProposals())  # Block 4 evaluation
        # Block 5: completion reports -> order leaves the pool -> release cycle requested
        self.add_behaviour(
            OrderPoolCompletionBehaviour(), TemplateStore().INFORM_RESULT_PLAN
        )

        logger.info(
            f"OrderPoolAgent behaviours wired (oa_mode={self.system_config.oa_mode.value})",
            extra={"obj_id": str(self.jid)},
        )

    def notify_order_entry(self) -> None:
        """New orders entered the StateModel: start a release cycle now (T-0125).

        The release FSM waits passively once nothing is left to release; this
        wakes it, and the UPDATE state takes the new orders into the pool.
        """
        self.context.release_requested = True
        try:
            self.time_provider.wake_now()
        except NotImplementedError:
            pass  # e.g. REST time provider: the flag is consumed at the next wake

    # ---------- collaborators for the release FSM ----------

    def _build_cfp(self, order: Order) -> EntityRequestCFP:
        """Build a release CFP for an order and record its id for later matching.

        :param order: the order to release.
        :return: an ``EntityRequestCFP`` addressed from this agent.
        """
        product_classes = list(getattr(order, "product_classes", None) or []) or [None]
        cfp = EntityRequestCFP(
            subject="release_order",
            cfp_id=uuid4(),
            sender_id=str(self.jid),
            deadline_tick=999_999,
            target_location="",
            order_identification=order.identification,
            items=[  # the Order as a set: one item per product class (ADR 0064)
                RequestedItem(
                    entity_type_id=getattr(product_class, "identification", None),
                    order_identification=order.identification,
                )
                for product_class in product_classes
            ],
            destination_ids=_release_destination_ids(order),
        )
        self._order_to_cfp[order.identification] = cfp.cfp_id
        return cfp

    def _read_proposal(self, order: Order) -> bool:
        """Return True if a proposal for this order has been accepted or positively rated.

        :param order: the order whose release proposal is awaited.
        :return: True if accepted or positively rated, False if no decision yet.
        """
        cfp_id = self._order_to_cfp.get(order.identification)
        if cfp_id is None:
            return False
        try:
            record = self.negotiation_progress.get_record(cfp_id)
        except KeyError:
            return False
        if record.accepted is True:
            return True
        return any(
            ps.accepted is True or (ps.rating is not None and ps.rating > 0)
            for ps in record.proposals.values()
        )
