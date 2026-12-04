# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the Order Agent module.

An OrderAgent asks: "How do I get part P to location L by time T?"
It represents demand (a customer order or a supply request), not a physical
entity. It decomposes what is requested into executable steps and coordinates
them with the ResourceAgents (order_agent.md, Blocks 1-5).

OA instantiation (agents.md D1):

- ``per_order``: created by the OPA's ``OrderAgentFactory`` on first release;
  offers no DF capability (addressed directly).
- ``pool``: created by the starter; offers ``ENTITY_SUPPLY`` at the DF and
  competes for orders and supply requests.

Usage example::

    agent = OrderAgent("order_agent_42", config=OrderAgentConfig())
    await agent.setup()
"""

# Imports Part 1: Standard Imports
from copy import deepcopy
from typing import TYPE_CHECKING, Optional

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.agent_context.order import OrderProgress
from ofact.twin.agent_control_v2.agents.basic import DigitalTwinAgent
from ofact.twin.agent_control_v2.behaviours.order import (
    OrderCFPResponder,
    OrderEvaluateProposals,
    OrderProposalReaction,
    OrderWorkOrderExecution,
)
from ofact.twin.agent_control_v2.utils.template_store import TemplateStore
from ofact.twin.agent_control_v2.config.agent_config import (
    AgentSystemConfig,
    OAMode,
    OrderAgentConfig,
)
from ofact.twin.agent_control_v2.utils.contact_provider import (
    Capability,
    CapabilityType,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.sales import Order

# setup
logger = setup_dual_logger()  # get (or setup) logger


class OrderAgent(DigitalTwinAgent):
    """Fulfils entity requests by planning and negotiating with ResourceAgents.

    :param name: agent name (``order_agent_<order id>`` in per_order mode).
    :param config: OA config; defaults to ``OrderAgentConfig()``.
    :param system_config: system-level config (OA mode); defaults to ``per_order``.
    """

    def __init__(
        self,
        name: str,
        config: Optional[OrderAgentConfig] = None,
        system_config: Optional[AgentSystemConfig] = None,
        **kwargs,
    ):
        super().__init__(name, config=config or OrderAgentConfig(), **kwargs)
        self.system_config: AgentSystemConfig = system_config or AgentSystemConfig()
        self.order_progress: OrderProgress = OrderProgress(owner_agent_id=self.name)
        # Completion bookkeeping (T-0082): ``released`` is set OPA-side on
        # acceptance (award path), never self-declared; ``completed`` is set by
        # the OA close path when the OrderProgress yields an OrderOutcome.
        # ``order`` is attached by the factory so the agent knows its order.
        self.released: bool = False
        self.completed: bool = False
        # set when the order failed: it is deferred, no longer considered (T-0209)
        self.deferred_reason: Optional[str] = None
        self.order: Optional["Order"] = None
        # order id -> StateModel WorkOrder, the source of the process sequence (ADR 0030)
        self.work_orders: dict = {}

    def copy(self):
        agent_copy = super().copy()
        agent_copy.system_config = self.system_config
        agent_copy.order_progress = deepcopy(self.order_progress)
        agent_copy.released = self.released
        agent_copy.completed = self.completed
        agent_copy.deferred_reason = self.deferred_reason
        agent_copy.order = self.order
        agent_copy.work_orders = self.work_orders
        return agent_copy

    def derive_capabilities(self) -> list[Capability]:
        """Offer entity supply at the DF only in pool mode (OAs compete)."""
        if self.system_config.oa_mode is not OAMode.POOL:
            return []
        return [
            Capability(
                agent_id=str(self.jid),
                capability_type=CapabilityType.ENTITY_SUPPLY.value,
                capability_name="entity_supply",
            )
        ]

    async def setup(self):
        await super().setup()

        # Blocks 1 + 4 (participant): one responder, the requester decides the callback
        self.add_behaviour(OrderCFPResponder())
        self.add_behaviour(OrderProposalReaction())  # award / reject / confirm / cancel
        # Block 3b (initiator): OrderInitiateCFP is added per request at runtime
        self.add_behaviour(OrderEvaluateProposals())
        # Blocks 3 + 5: track -> decide -> request -> close; receives only ExecutionResults
        self.add_behaviour(
            OrderWorkOrderExecution(), TemplateStore().INFORM_RESULT_PLAN
        )

        logger.info(
            f"OrderAgent behaviours wired (oa_mode={self.system_config.oa_mode.value})",
            extra={"obj_id": str(self.jid)},
        )
