# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.

"""
reusable FSM states that are used exclusively by the Participant.

These states especially focus on the CfP workflow at the participant side.
All states derive from Spade's FSM State and are intended to be composed into FSMBehaviours within the agents.
"""

# Imports Part 1: Standard Imports
from typing import Optional, Callable, Dict

# Imports Part 2: PIP Imports
from spade.message import Message

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.states.basic import LinearState, BranchingState
from ofact.twin.agent_control_v2.agent_context.shared import (
    NegotiationRecord,
    ProposalStatus,
)
from ofact.twin.agent_control_v2.utils.template_store import TemplateStore
from ofact.twin.agent_control_v2.utils.time_provider import TickRequest
from ofact.twin.agent_control_v2.utils.messaging_models import CFP, Proposal, Refusal
from ofact.helpers import setup_dual_logger

# setup
logging = setup_dual_logger()  # get (or setup) logger
template_store = TemplateStore()

# =====================================================================================================================
# CfP Handling (as Participant)
# =====================================================================================================================


class EvaluateCFPs(BranchingState):
    """
    Evaluates all received CFPs and decides whether to continue processing them.

    This state inspects all valid CFPs from the negotiation progress and delegates
    the decision to a custom `eval_fn`. The result determines what happens next:

        - True: The CFP is accepted and the FSM proceeds to the proposal-building phase.
        - False: The CFP is rejected and dropped from negotiation progress.
        - None: The CFP is deferred (e.g. because agent waits for better opportunities). A self-wake-up TickRequest must
                be registered manually.
    If no eval_fn is defined all CFPs are accepted (Defaults to True).


    :param eval_fn: Optional callable that takes a CFP and returns True (accept), False (drop), or None (defer).
    :param add_tick_request_fn: Mandatory function to register a deferred evaluation via TickRequest.
    :param primary_state: Target state when one or more CFPs are accepted (True).
    :param secondary_state: Target state when no CFPs  accepted or all rejected/deferred.
    """

    def __init__(
        self,
        primary_state: str,
        secondary_state: str,
        add_tick_request_fn: Callable[[TickRequest], None],
        eval_fn: Optional[Callable[[CFP], Optional[bool]]] = None,
    ):
        super().__init__(primary_state=primary_state, secondary_state=secondary_state)
        self.eval_fn = eval_fn or (lambda _: True)  # default: always accept
        self.add_tick_request_fn = add_tick_request_fn

    async def run(self):
        ct = self.agent.time_provider.current_tick
        records: Dict[NegotiationRecord] = self.agent.negotiation_progress.get_records(
            initiator=False, active_at_tick=ct
        )
        any_accepted = False

        if not records:
            logging.debug(
                "No CFPs to evaluate",
                extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
            )
            self._goto_secondary()
            return

        for record in records.values():
            if record.accepted is not None:
                continue  # already decided (proposal built / sent); only undecided or deferred CFPs
            result = self.eval_fn(record.cfp)

            if result is True:
                logging.debug(
                    f"CFP accepted: {record.cfp.subject} ({record.cfp.cfp_id})",
                    extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
                )
                self.agent.negotiation_progress.accept_cfp(record.cfp.cfp_id)
                any_accepted = True

            elif result is False:
                await self._send_refusal(record.cfp)
                self.agent.negotiation_progress.drop(record.cfp.cfp_id)
                logging.debug(
                    f"CFP rejected: {record.cfp.subject} ({record.cfp.cfp_id})",
                    extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
                )

            elif result is None:
                # State is deferring evaluation; must register wake-up
                logging.debug(
                    f"CFP deferred: {record.cfp.subject} ({record.cfp.cfp_id})",
                    extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
                )
                self.add_tick_request_fn(
                    TickRequest(
                        client_id=str(self.agent.jid),
                        wake_self_at_tick=record.cfp.deadline_tick,
                    )  # wakeup at next trigger or deadline
                )

        if any_accepted:
            self._goto_primary()
        else:
            self._goto_secondary()

    async def _send_refusal(self, cfp: CFP) -> None:
        """Tell the initiator that this agent refuses the CFP (with the reason, if known)."""
        reasons = getattr(self.agent, "refusals", None) or {}
        reason = reasons.pop(str(cfp.cfp_id), None)
        retry_ticks = getattr(self.agent, "retry_after_ticks", None) or {}
        refusal = Refusal(
            cfp_id=cfp.cfp_id,
            sender_id=str(self.agent.jid),
            reason=getattr(reason, "value", reason),
            retry_after_tick=retry_ticks.pop(str(cfp.cfp_id), None),
        )
        msg = Message(to=cfp.sender_id)
        msg.metadata.update(template_store.REFUSE_PLAN.metadata)
        msg.body = refusal.model_dump_json()
        await self.send(msg)


class BuildProposals(LinearState):
    """
    Creates and stores proposals for accepted CFPs where this agent is a participant.

    - Only negotiations with `accepted == True` and no previously stored proposal are processed.
    - The provided `build_proposal_fn` must generate a Proposal from the corresponding CFP.
    - The resulting Proposal is stored via `NegotiationRecord.add_proposal(...)`.

    :param next_state: Name of the next FSM state.
    :param build_proposal_fn: Callable that takes a CFP instance and returns a Proposal.
    """

    def __init__(self, next_state: str, build_proposal_fn: [Callable[[CFP], Proposal]]):

        super().__init__(next_state=next_state)
        self.build_proposal_fn = build_proposal_fn

    async def run(self):
        ct = self.agent.time_provider.current_tick
        for neg_id, record in self.agent.negotiation_progress.get_records(
            initiator=False, active_at_tick=ct
        ).items():
            if not record.accepted:
                # not relevant yet - will be built at another tick
                continue
            if record.proposals:
                # already has a proposal that is neither accepted nor rejected yet - no need to send another
                continue

            # Use external business logic
            proposal = self.build_proposal_fn(record.cfp)
            self.agent.negotiation_progress.add_proposal(proposal)

        self._goto_next()


class SendProposals(LinearState):
    """
    Sends proposals to the corresponding CFP initiators using FIPA metadata.

    Only proposals with status `built` are considered. After successful sending, ProposalStatus.sent is set to True.

    :param next_state: Name of the next FSM state.
    """

    def __init__(self, next_state: str):
        super().__init__(next_state=next_state)

    async def run(self):
        ct = self.agent.time_provider.current_tick
        for record in self.agent.negotiation_progress.get_records(
            initiator=False, active_at_tick=ct
        ).values():
            # Only process accepted CFPs
            if record.accepted is not True:
                continue

            # only process CFPs with exactly one attached proposal which needs to be entered by the participant
            if len(record.proposals) == 0:
                # No Proposal to send
                continue
            if len(record.proposals) != 1:
                logging.error(
                    f"Expected 1 proposal, got {len(record.proposals)}",
                    extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
                )
                continue
            proposal_status: ProposalStatus = record.proposals.get(self.agent.jid)
            if not proposal_status:
                logging.error(
                    "The Proposal had a non matching agent identification",
                    extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
                )
                continue
            if proposal_status.sent:
                # Proposal already sent - nothing to do
                continue
            # no need to check for proposal_status.accepted is not None, because it can only be sent when sent is true

            # checking was a success - build actual message
            proposal = proposal_status.proposal
            template = template_store.PROPOSE_PLAN
            # maybe further differentiation between cpf.kind: Literal["SUPPLY", "PROCESS_EXECUTION"]
            # Choose correct metadata template by:
            # template = (
            #     template_store.PROPOSE_PROCESS_EXECUTION
            #     if record.cpf.kind == "PROCESS_EXECUTION"
            #     else template_store.PROPOSE_SUPPLY
            # )

            msg = Message(to=record.cfp.sender_id)
            msg.metadata.update(template.metadata)  # use predefined metadata
            msg.body = proposal.model_dump_json()
            await self.send(msg)

            # Mark and log proposal as sent
            proposal_status.sent = True
            logging.debug(
                f"Sent proposal for {record.cfp.subject} to {record.cfp.sender_id}",
                extra={"obj_id": self.agent.name},
            )

        self._goto_next()


class ProcessProposalDecisions(LinearState):
    """
    Processes the initiators' decisions on this agent's proposals.

    For each own proposal with a decision:
    - accepted: ``on_accept_fn`` (e.g. commit the booking, the RA's sub-requests stay awarded),
    - rejected: ``on_reject_fn`` (e.g. release the reservation, cancel sub-requests downward),
    then the negotiation record is dropped. Afterwards every awarded request the
    initiator withdrew (``cancel``) is passed to ``on_cancel_fn``.

    The hooks may return messages (e.g. cancellations of sub-requests); they are sent here.

    :param on_accept_fn: hook for an accepted proposal (cfp, proposal).
    :param next_state: Next FSM state after processing.
    :param on_reject_fn: hook for a rejected proposal (cfp, proposal); optional.
    :param on_cancel_fn: hook for a withdrawn awarded request (cfp id); optional.
    """

    def __init__(
        self,
        on_accept_fn: Callable[[CFP, Proposal], None],
        next_state: str,
        on_reject_fn: Optional[Callable[[CFP, Proposal], Optional[list]]] = None,
        on_cancel_fn: Optional[Callable[[object], Optional[list]]] = None,
    ):
        super().__init__(next_state=next_state)
        self.on_accept_fn = on_accept_fn
        self.on_reject_fn = on_reject_fn
        self.on_cancel_fn = on_cancel_fn

    async def run(self):
        negotiations = self.agent.negotiation_progress
        relevant_records = negotiations.get_records(
            active_at_tick=self.agent.time_provider.current_tick,
            initiator=False,  # Only interested in proposals we've sent
        )
        outgoing = []
        for neg_id, record in relevant_records.items():
            status: ProposalStatus = record.proposals.get(str(self.agent.jid))
            if not status or status.accepted is None:
                continue  # no proposal yet / no decision yet
            hook = self.on_accept_fn if status.accepted else self.on_reject_fn
            if hook is not None:
                try:
                    outgoing.extend(hook(record.cfp, status.proposal) or [])
                except Exception as e:
                    logging.error(
                        f"Handling the decision on {neg_id} failed: {e}",
                        extra={"obj_id": self.agent.name},
                    )
            # Negotiation has ended - remove entry from negotiation_records.
            try:
                negotiations.drop(neg_id)
            except KeyError as e:
                logging.warning(
                    f"Negotiation {neg_id} already dropped? {e}",
                    extra={"obj_id": self.agent.name},
                )
        for cfp_id in negotiations.pop_cancellations():
            if self.on_cancel_fn is not None:
                outgoing.extend(self.on_cancel_fn(cfp_id) or [])
        for msg in outgoing:
            await self.send(msg)
        self._goto_next()
