# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the agent configuration module.

Frozen configuration objects for the OrderAgent and the ResourceAgent, plus the
system-level ``AgentSystemConfig`` (OA instantiation mode). The OrderPoolAgent
keeps its existing ``ReleaseConfig`` (``release_config.py``). The fast and the
market profile are two presets of these configs (``fast_profile()`` /
``market_profile()``).

All configs are validated once and injected by the starter; agents and
behaviours read them, never write them.

Usage example::

    from ofact.twin.agent_control_v2.config.agent_config import fast_profile

    system_config, oa_config, ra_config = fast_profile()
    agent = OrderAgent("order_agent_42", config=oa_config)
"""

# Imports Part 1: Standard Imports
from dataclasses import dataclass, field
from datetime import timedelta
from enum import Enum
from typing import Optional

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports


# ----------------------------
# Enums (shared request attributes, see request_types.md)
# ----------------------------


class OAMode(str, Enum):
    """How OrderAgents are instantiated (agents.md, decision D1)."""

    PER_ORDER = "per_order"  # one OA per order, created at release, direct addressing
    POOL = "pool"  # N OAs, each holds several orders, compete via the DF


class ResponseMode(str, Enum):
    """Commitment policy of an exchange (request_types.md)."""

    PROPOSAL = "proposal"  # request -> offer -> award / reject (Contract Net, 2 rounds)
    CONFIRMATION = "confirmation"  # request -> accept / refuse (1 round)
    NONE = "none"  # binding without answer, only results come back (0 rounds)


class Commitment(str, Enum):
    """Strength of a promise."""

    FIX = "fix"  # reservation
    ESTIMATE = "estimate"  # probabilistic, may be later


class TimePreference(str, Enum):
    """Preferred position inside a time window."""

    ASAP = "asap"
    ALAP = "alap"
    NONE = "none"


class Anchor(str, Enum):
    """Event of the current VAP that triggers the next request (request timing)."""

    COMMIT = "commit"
    START = "start"
    END_MINUS_LEAD_TIME = "end_minus_lead_time"


class PlanDepth(str, Enum):
    """How far Work Order Resolution plans (OA Block 2)."""

    ADOPT_PLAN = "adopt_plan"
    FULL_NETWORK_PLAN = "full_network_plan"  # plan-then-push
    PROCESSES_ONLY = "processes_only"  # stepwise-control


class KitPolicy(str, Enum):
    """Handling of a PartRequest list."""

    ALL_OR_NOTHING = "all_or_nothing"
    PARTIAL = "partial"


class AllocationMode(str, Enum):
    """Who fixes the concrete entity instance (resource_agent.md)."""

    PRE_PLANNED = "pre-planned"  # the RA fixes and reserves the instance
    DISPATCHED = "dispatched"  # the execution determines and assigns it at start


class EntityGroup(str, Enum):
    """Entity groups for the allocation mode (defaults only, not specified further)."""

    MAIN_RESOURCE = "main_resource"
    FURTHER_RESOURCES = "further_resources"
    MAIN_PART = "main_part"
    ORDER_SPECIFIC_PARTS = "order_specific_parts"
    STANDARD_PARTS = "standard_parts"


class VapSelectionRule(str, Enum):
    """Order in which an OrderAgent requests its possible VAPs (ADR 0037)."""

    ID = "id"  # VAP id order (default)
    LEAST_UTILIZED = "least_utilized"  # lowest Planned Utilization first


class Strategy(str, Enum):
    """Kind of decision strategy at a decision point."""

    RULE = "rule"
    PREFERENCE = "preference"
    ML = "ml"


# ----------------------------
# Config objects
# ----------------------------


@dataclass(frozen=True, slots=True)
class AgentSystemConfig:
    """System-level settings read by the starter and the OPA.

    :param oa_mode: OA instantiation mode (agents.md D1).
    :param oa_pool_size: number of OAs in ``POOL`` mode; ignored in ``PER_ORDER``.
    """

    oa_mode: OAMode = OAMode.PER_ORDER
    oa_pool_size: int = 1

    def __post_init__(self) -> None:
        if self.oa_mode is OAMode.POOL and self.oa_pool_size < 1:
            raise ValueError(
                f"oa_pool_size must be >= 1 in pool mode, got {self.oa_pool_size}"
            )


@dataclass(frozen=True, slots=True)
class RequestTiming:
    """When the next VAP is requested (order_agent.md, Block 3b).

    Default: depth 1, anchor START, reply deadline = expected end of the current VAP.

    :param depth_n: VAPs requested ahead; ``None`` = all (full plan).
    :param anchor: trigger event for depth 1..k.
    :param lead_time: fixed lead time for anchor ``END_MINUS_LEAD_TIME``; ``None`` = dynamic.
    """

    depth_n: Optional[int] = 1
    anchor: Anchor = Anchor.START
    lead_time: Optional[timedelta] = None

    def __post_init__(self) -> None:
        if self.depth_n is not None and self.depth_n < 0:
            raise ValueError(f"depth_n must be >= 0 or None, got {self.depth_n}")


@dataclass(frozen=True, slots=True)
class NegotiationSettings:
    """Request attributes an agent uses for the requests it sends."""

    response_mode: ResponseMode = ResponseMode.CONFIRMATION
    commitment: Commitment = Commitment.FIX
    time_preference: TimePreference = TimePreference.ASAP
    reply_deadline: timedelta = timedelta(minutes=5)


@dataclass(frozen=True, slots=True)
class OrderAgentConfig:
    """Configuration of an OrderAgent (agents.md §3)."""

    negotiation: NegotiationSettings = field(default_factory=NegotiationSettings)
    request_timing: RequestTiming = field(default_factory=RequestTiming)
    parallelism: int = 1
    retry_budget: int = 1
    retry_shift: timedelta = timedelta(
        minutes=1
    )  # wait before re-requesting a refused VAP
    plan_depth: PlanDepth = PlanDepth.PROCESSES_ONLY
    max_recursion_depth: int = 5
    kit_policy: KitPolicy = KitPolicy.ALL_OR_NOTHING
    feasibility_strategy: Strategy = Strategy.RULE
    offer_evaluation_strategy: Strategy = Strategy.RULE
    vap_selection_strategy: Strategy = Strategy.RULE
    source_selection_strategy: Strategy = Strategy.RULE
    vap_selection_rule: VapSelectionRule = VapSelectionRule.ID
    utilization_horizon: timedelta = timedelta(hours=1)  # look-ahead (ADR 0037)

    def __post_init__(self) -> None:
        if self.utilization_horizon <= timedelta(0):
            raise ValueError(
                f"utilization_horizon must be positive, got {self.utilization_horizon}"
            )
        if self.parallelism < 1:
            raise ValueError(f"parallelism must be >= 1, got {self.parallelism}")
        if self.retry_budget < 0:
            raise ValueError(f"retry_budget must be >= 0, got {self.retry_budget}")
        if self.max_recursion_depth < 0:
            raise ValueError(
                f"max_recursion_depth must be >= 0, got {self.max_recursion_depth}"
            )


def _default_allocation() -> dict[EntityGroup, AllocationMode]:
    """Default allocation mode per entity group (resource_agent.md)."""
    return {
        EntityGroup.MAIN_RESOURCE: AllocationMode.PRE_PLANNED,
        EntityGroup.FURTHER_RESOURCES: AllocationMode.PRE_PLANNED,
        EntityGroup.MAIN_PART: AllocationMode.PRE_PLANNED,
        EntityGroup.ORDER_SPECIFIC_PARTS: AllocationMode.PRE_PLANNED,
        EntityGroup.STANDARD_PARTS: AllocationMode.DISPATCHED,
    }


@dataclass(frozen=True, slots=True)
class ResourceAgentConfig:
    """Configuration of a ResourceAgent (agents.md §3).

    ``main_resource`` and ``main_part`` are always ``PRE_PLANNED``.
    """

    negotiation: NegotiationSettings = field(default_factory=NegotiationSettings)
    proposals_per_request: int = 1
    supported_commitments: tuple[Commitment, ...] = (Commitment.FIX,)
    reservation_hold_time: timedelta = timedelta(minutes=5)
    max_branches_per_request: int = 1
    allocation_mode: dict[EntityGroup, AllocationMode] = field(
        default_factory=_default_allocation
    )
    shift_window_on_late_supply: bool = False
    try_alternative_on_no_supplier: bool = False
    recommit_on_deviation: bool = False
    resource_model_strategy: Strategy = Strategy.RULE
    branch_ranking_strategy: Strategy = Strategy.RULE
    supply_rating_strategy: Strategy = Strategy.RULE

    def __post_init__(self) -> None:
        if self.proposals_per_request < 1:
            raise ValueError(
                f"proposals_per_request must be >= 1, got {self.proposals_per_request}"
            )
        for group in (EntityGroup.MAIN_RESOURCE, EntityGroup.MAIN_PART):
            if (
                self.allocation_mode.get(group, AllocationMode.PRE_PLANNED)
                is not AllocationMode.PRE_PLANNED
            ):
                raise ValueError(f"{group.value} must always be pre-planned")


# ----------------------------
# Profiles
# ----------------------------


def fast_profile() -> tuple[AgentSystemConfig, OrderAgentConfig, ResourceAgentConfig]:
    """Fast simulation: no offers to evaluate, firm commitments, rule decisions."""
    negotiation = NegotiationSettings(
        response_mode=ResponseMode.CONFIRMATION, commitment=Commitment.FIX
    )
    return (
        AgentSystemConfig(oa_mode=OAMode.PER_ORDER),
        OrderAgentConfig(negotiation=negotiation),
        ResourceAgentConfig(negotiation=negotiation),
    )


def market_profile(
    oa_pool_size: int = 3,
) -> tuple[AgentSystemConfig, OrderAgentConfig, ResourceAgentConfig]:
    """Marketplace: proposals, estimates, ML decisions, competing OAs."""
    negotiation = NegotiationSettings(
        response_mode=ResponseMode.PROPOSAL, commitment=Commitment.ESTIMATE
    )
    return (
        AgentSystemConfig(oa_mode=OAMode.POOL, oa_pool_size=oa_pool_size),
        OrderAgentConfig(
            negotiation=negotiation,
            feasibility_strategy=Strategy.ML,
            offer_evaluation_strategy=Strategy.ML,
        ),
        ResourceAgentConfig(
            negotiation=negotiation,
            proposals_per_request=3,
            supported_commitments=(Commitment.FIX, Commitment.ESTIMATE),
            branch_ranking_strategy=Strategy.ML,
        ),
    )
