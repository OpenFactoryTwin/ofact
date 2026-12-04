# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the Order Pool Agent behaviours module.

It hosts the OPA behaviours wired in ``OrderPoolAgent.setup()`` per
ADR 0011: the one-shot ``OrderPoolInitBehaviour`` (Block 0, acyclic), the
cyclic ``OrderPoolReleaseFSMBehaviour`` (Blocks 1-4, the 11-state release FSM
with WAIT + drain loop + FINAL termination state, T-0083), the one-shot CFP
dispatcher ``OrderReleaseSendCFP`` (launched from the DISPATCH state), the
cyclic proposal evaluator ``OrderReleaseEvaluateProposals`` and the new cyclic
``OrderPoolCompletionBehaviour`` (Block 5, completion reports).

Usage example::

    agent.add_behaviour(OrderPoolInitBehaviour(config.init))
    agent.add_behaviour(
        OrderPoolReleaseFSMBehaviour(config, factory, build_cfp, read_proposal)
    )
    agent.add_behaviour(OrderReleaseEvaluateProposals())
"""

# Imports Part 1: Standard Imports
import random
from typing import Callable, Optional

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.behaviours.basic import (
    DigitalTwinFSMBehaviour,
    OneShotDigitalTwinFSMBehaviour,
)
from ofact.twin.agent_control_v2.behaviours.initiator import (
    InitiatorEvaluateProposalsBehaviour,
    InitiatorSendCFPBehaviour,
    InitiatorSendCFPStates,
)
from ofact.twin.agent_control_v2.states.basic import FinalState, LinearState
from ofact.twin.agent_control_v2.states.common import Idle
from ofact.twin.agent_control_v2.states.release import (
    AWAIT_PROPOSAL,
    DISPATCH,
    ENSURE_ORDER_AGENT,
    FINAL,
    GATE_DUEDATE,
    GATE_WIP,
    NEXT_CANDIDATE,
    PRIORITISE,
    RELEASE_OR_DEFER,
    UPDATE,
    WAIT,
    AwaitProposalState,
    DispatchState,
    EnsureOrderAgentState,
    GateDueDateState,
    GateWipState,
    NextCandidateState,
    OrderAgentFactory,
    PrioritiseState,
    ReleaseOrDeferState,
    UpdateState,
    WaitState,
)
from ofact.twin.agent_control_v2.agent_context.shared import ProposalStatus
from ofact.twin.agent_control_v2.utils.messaging_models import (
    CompletionReport,
    EntityRequestCFP,
    EntityRequestProposal,
)
from ofact.twin.agent_control_v2.config.release_config import (
    InitConfig,
    ReleaseConfig,
)
from ofact.twin.state_model.sales import Order

# setup
logger = setup_dual_logger()

# Name of the single INITIALISE state in OrderPoolInitBehaviour (behaviour-private;
# the release-FSM state names live in states.release and are imported above).
_INITIALISE = "INITIALISE"


class InitialiseState(LinearState):
    """Step 0 Initialise: seed the order queue and optionally rebuild WIP.

    Reads ``InitConfig`` plus the agent's ``context`` and ``state_model``. This
    state is behaviour-private to ``OrderPoolInitBehaviour``; the release-FSM
    states live in ``states/release.py``.
    """

    def __init__(self, init_config: InitConfig):
        super().__init__(next_state=OneShotDigitalTwinFSMBehaviour.FINAL_STATE_NAME)
        self._init = init_config

    async def run(self):
        ctx = self.agent.context
        sm = self.agent.state_model
        if self._init.seed_orders:
            for order in sm.get_orders():
                if order.delivery_date_actual is not None:
                    continue
                if order in ctx.order_queue:
                    continue
                ctx.order_queue.append(order)
        if self._init.reconstruct_wip:
            ctx.wip_state.count(sm, ctx)
        self._goto_next()


class OrderPoolInitBehaviour(OneShotDigitalTwinFSMBehaviour):
    """One-shot FSM that runs Step 0 Initialise exactly once during setup.

    Acyclic: a single INITIALISE state transitions to FINAL. The final state
    is mandatory because ``OneShotDigitalTwinFSMBehaviour.on_start`` raises
    ``RuntimeError`` if none is registered, so ``add_transition_to_final`` is
    called in ``__init__``.
    """

    def __init__(self, init_config: InitConfig):
        super().__init__()
        self.add_state(_INITIALISE, InitialiseState(init_config), initial=True)
        self.add_transition_to_final(_INITIALISE)


def _wake_own_agent(agent) -> None:
    """Wake the agent in the current tick; a running agent resumes at its next wait.

    Without it an event-driven wait could miss a state change made by another
    behaviour of the same agent (lost wake-up).
    """
    wake_now = getattr(getattr(agent, "time_provider", None), "wake_now", None)
    if wake_now is None:
        return  # agent without a time provider (not started)
    try:
        wake_now()
    except NotImplementedError:
        pass  # e.g. REST time provider: the change is read at the next wake


class OrderPoolReleaseFSMBehaviour(DigitalTwinFSMBehaviour):
    """Cyclic FSM driving the 11-state release cycle (ADR 0011, T-0083).

    WAIT implements the periodic-tick fallback reusing the established
    FSM+TickRequest wait pattern (cf. ``InitiatorEvaluateProposalsBehaviour`` in
    ``behaviours/initiator.py``); the WAIT state is the single swap point for a
    future ChangeHandlerV2 trigger (AC#5). After each completed cycle WAIT
    checks the ``TerminationConfig`` bounds (T-0083): when elapsed simulation
    time reaches ``max_simulation_time`` or the released-order total reaches
    ``max_released_orders``, the FSM transitions WAIT -> FINAL and stops
    releasing orders. The release loop is the FSM itself --
    there is intentionally no ``DigitalTwinCyclicBehaviour`` for release: the
    polling shim it would replace was removed in T-0056, and WAIT IS the loop
    (AC#6). Config sections are injected into the state constructors per
    ADR 0011 Decision 6; the factory, cfp_builder and proposal_reader are
    agent-supplied collaborators.
    """

    def __init__(
        self,
        release_config: ReleaseConfig,
        factory: OrderAgentFactory,
        cfp_builder: Callable[[Order], EntityRequestCFP],
        proposal_reader: Callable[[Order], bool],
    ):
        super().__init__()
        cfg = release_config
        event_driven = cfg.trigger.mode == "event"
        self.add_state(
            WAIT,
            WaitState(cfg.trigger, cfg.termination, cfg.criterion),
            initial=True,
        )
        self.add_state(UPDATE, UpdateState(cfg.init))
        self.add_state(PRIORITISE, PrioritiseState(cfg.priority))
        self.add_state(NEXT_CANDIDATE, NextCandidateState())
        self.add_state(GATE_WIP, GateWipState(cfg.criterion))
        self.add_state(GATE_DUEDATE, GateDueDateState(cfg.criterion))
        self.add_state(ENSURE_ORDER_AGENT, EnsureOrderAgentState(factory))
        self.add_state(DISPATCH, DispatchState(cfp_builder))
        self.add_state(
            AWAIT_PROPOSAL,
            AwaitProposalState(proposal_reader, cfg.execution, event_driven),
        )
        self.add_state(RELEASE_OR_DEFER, ReleaseOrDeferState(cfg.execution))
        # FINAL ends the FSM when WAIT hits a TerminationConfig bound.
        self.add_state(FINAL, FinalState())
        # 15 transitions per ADR 0011 (primary, then secondary where branching).
        self.add_transition(WAIT, UPDATE)
        self.add_transition(WAIT, FINAL)
        self.add_transition(UPDATE, PRIORITISE)
        self.add_transition(PRIORITISE, NEXT_CANDIDATE)
        self.add_transition(NEXT_CANDIDATE, GATE_WIP)
        self.add_transition(NEXT_CANDIDATE, WAIT)
        self.add_transition(GATE_WIP, GATE_DUEDATE)
        self.add_transition(GATE_WIP, WAIT)
        self.add_transition(GATE_DUEDATE, ENSURE_ORDER_AGENT)
        self.add_transition(GATE_DUEDATE, NEXT_CANDIDATE)
        self.add_transition(ENSURE_ORDER_AGENT, DISPATCH)
        self.add_transition(DISPATCH, AWAIT_PROPOSAL)
        self.add_transition(AWAIT_PROPOSAL, RELEASE_OR_DEFER)
        self.add_transition(RELEASE_OR_DEFER, NEXT_CANDIDATE)
        self.add_transition(RELEASE_OR_DEFER, WAIT)


class OrderReleaseSendCFP(InitiatorSendCFPBehaviour):
    """
    One-shot behaviour that dispatches a single EntityRequestCFP to candidate
    Order Agents.

    The CFP is constructed externally (by the agent's ``_build_cfp`` helper,
    launched from the DISPATCH state) and passed in via constructor. This
    class is a pure dispatcher — it adds no logic beyond what
    InitiatorSendCFPBehaviour already provides.

    With ``receivers`` given (per_order mode: the OPA already ensured exactly
    one Order Agent), the discovery LOOKUP state is replaced by
    ``DirectAddressing`` so the CFP reaches that agent without a
    ContactProvider lookup. ``receivers=None`` keeps discovery (pool mode,
    test fakes); an empty list keeps the state chain but leaves the record
    with no receivers, so SEND drops the CFP (F-1 path).
    """

    def __init__(self, cfp: EntityRequestCFP, receivers: Optional[list[str]] = None):
        super().__init__(cfp)
        self._receivers = receivers
        if receivers is not None:
            from ofact.twin.agent_control_v2.states.initiator import DirectAddressing

            self.add_state(
                InitiatorSendCFPStates.LOOKUP.value,
                DirectAddressing(
                    next_state=InitiatorSendCFPStates.SEND.value,
                    receivers=receivers,
                ),
            )


class OrderReleaseEvaluateProposals(InitiatorEvaluateProposalsBehaviour):
    """
    Cyclic behaviour that evaluates EntitySupplyProposals received in response
    to OPA's release CFPs.

    Implements the MVP random-pick strategy: all proposals are rated -1
    except a randomly chosen one which is rated 1. Refinement is deferred
    to T-0040.
    """

    def __init__(self):
        super().__init__(body_cls=EntityRequestProposal)

    def evaluate_proposals_fn(
        self, cfp: EntityRequestCFP, proposal_statuses: list[ProposalStatus]
    ) -> None:
        """Rule MVP: the earliest promised delivery wins (-> services/ OfferEvaluator, Rule / ML).

        With one OA per order (``per_order``) there is a single proposal; in ``pool``
        mode several OAs compete. Ties are broken at random.

        :param cfp: The original EntityRequestCFP that triggered this round.
        :param proposal_statuses: ProposalStatus list to rate in-place.
        """
        if not proposal_statuses:
            return
        for ps in proposal_statuses:
            ps.rating = -1
        earliest = min(ps.proposal.delivery_tick for ps in proposal_statuses)
        chosen = random.choice(
            [ps for ps in proposal_statuses if ps.proposal.delivery_tick == earliest]
        )
        chosen.rating = 1
        _wake_own_agent(self.agent)  # AWAIT_PROPOSAL reads the rating now
        logger.info(
            f"OPA accepting proposal <{chosen.proposal.model_dump_json()}> "
            f"for cfp {cfp.model_dump_json()}",
            extra={"obj_id": self.agent.name, "behav_id": self.get("behavior_id")},
        )


# =====================================================================================================================
# Block 5 — completion handling (new)
# =====================================================================================================================

_COMPLETION_IDLE, _COMPLETION_HANDLE, _COMPLETION_FINAL = "IDLE", "HANDLE", "FINAL"


class _HandleCompletionState(LinearState):
    """HANDLE: consume CompletionReports -> order leaves the pool, request a release cycle.

    Idempotent: the first report for a ``request_id`` removes the order's entry
    from the released ledger (``OrderPoolContext.complete_release``, T-0114), so a
    duplicate resolves to an unknown request and changes nothing. FAILED is
    handled like DONE (user decision 2026-10-24): the order leaves the pool
    without re-entry — no release-again. The ledger is what the
    ``ACTIVE_ORDER_AGENTS`` WIP measure counts.
    """

    async def run(self):
        ctx = self.agent.context
        handled = 0
        while (msg := await self.receive(timeout=0)) is not None:
            report = CompletionReport.model_validate_json(msg.body)
            order_identification = ctx.complete_release(report.request_id)
            if order_identification is None:
                logger.warning(
                    f"completion report for unknown or already handled request "
                    f"{report.request_id} ignored",
                    extra={"obj_id": self.agent.name},
                )
                continue
            self.agent._order_to_cfp.pop(order_identification, None)
            ctx.order_queue = [
                o for o in ctx.order_queue if o.identification != order_identification
            ]
            handled += 1
        if handled:
            # WIP drop -> WaitState starts a release cycle and clears the flag
            ctx.release_requested = True
            _wake_own_agent(self.agent)  # a passive WAIT must not miss the impulse
        self._goto_next()


class OrderPoolCompletionBehaviour(DigitalTwinFSMBehaviour):
    """Cyclic FSM for Block 5: HANDLE -> IDLE.

    Add with ``TemplateStore().INFORM_RESULT_PLAN`` so only CompletionReports reach HANDLE.
    """

    def __init__(self):
        super().__init__()
        self.add_state(
            _COMPLETION_IDLE,
            Idle(
                primary_state=_COMPLETION_HANDLE,
                secondary_state=_COMPLETION_FINAL,
                get_next_tick_request_fn=self.restart_tick_request_collection,
            ),
            initial=True,
        )
        self.add_state(
            _COMPLETION_HANDLE,
            _HandleCompletionState(next_state=_COMPLETION_IDLE),
        )
        self.add_state(_COMPLETION_FINAL, FinalState())
        self.add_transition(_COMPLETION_IDLE, _COMPLETION_HANDLE)
        self.add_transition(_COMPLETION_IDLE, _COMPLETION_FINAL)
        self.add_transition(_COMPLETION_HANDLE, _COMPLETION_IDLE)
