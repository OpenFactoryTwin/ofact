# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""
reusable FSM states that are used exclusively by the Initiator.

These states especially focus on the CfP workflow at the initiator side.
All states derive from Spade's FSM State and are intended to be composed into FSMBehaviours within the agents.
"""

# Imports Part 1: Standard Imports
from typing import Callable

# Imports Part 2: PIP Imports
from spade.message import Message

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.states.basic import LinearState, BranchingState
from ofact.twin.agent_control_v2.agent_context.shared import ProposalStatus
from ofact.twin.agent_control_v2.utils.template_store import TemplateStore
from ofact.twin.agent_control_v2.utils.time_provider import TickRequest
from ofact.twin.agent_control_v2.utils.messaging_models import CFP, ProposalResponse
from ofact.twin.agent_control_v2.utils.contact_provider import (
    CapabilitySearch,
    ContactProviderFeature,
)
from ofact.helpers import setup_dual_logger

# setup
logging = setup_dual_logger()  # get (or setup) logger
template_store = TemplateStore()

# =====================================================================================================================
# CfP Initiation (as Initiator)
# =====================================================================================================================


class StoreCFP(LinearState):
    """
    Builds one or more CFPs to be sent in the current negotiation round.

    This state invokes a provided build function to generate domain-specific CFPs,
    which are then stored in the negotiation progress and passed to subsequent states.

    :param next_state: The next state to transition to.
    :param cfp: The CFP to store – must be fully initialized (with ID and deadline).
    """

    def __init__(self, next_state: str, cfp: CFP):
        """
        :param next_state: The next state to transition to.
        :param cfp: The CFP to store – must be fully initialized (with ID and deadline).
        """
        super().__init__(next_state=next_state)
        self._cfp = cfp

    async def run(self) -> None:
        neg_id = self.agent.negotiation_progress.add_record(
            cfp=self._cfp, is_initiator=True
        )
        _set_neg_id(self, neg_id)  # make negotiation id available for other states
        logging.debug(
            f"Stored CFP {self._cfp.cfp_id} in negotiation tracker",
            extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
        )
        self._goto_next()


def bind_negotiation_context(fsm) -> None:
    """Give the states of one send FSM their own negotiation context.

    SPADE's ``State.set`` / ``get`` write to the agent-wide knowledge base, so two
    send FSMs of the same agent running at the same time overwrote each other's
    negotiation id (the second CFP was never sent). Bound states keep it per FSM.

    Args:
        fsm: an ``InitiatorSendCFPBehaviour`` after all its states are added.
    """
    context: dict = {}
    for state in fsm.get_states().values():
        state.negotiation_context = context


def _set_neg_id(state, neg_id) -> None:
    context = getattr(state, "negotiation_context", None)
    if context is None:
        state.set("neg_id", neg_id)  # unbound FSM: agent-wide (one at a time)
    else:
        context["neg_id"] = neg_id


def _get_neg_id(state):
    context = getattr(state, "negotiation_context", None)
    if context is None or "neg_id" not in context:
        return state.get("neg_id")
    return context["neg_id"]


class UseStoredCFP(LinearState):
    """STORE replacement for a CFP that was stored beforehand (e.g. with a parent link)."""

    def __init__(self, next_state: str, cfp: CFP):
        super().__init__(next_state=next_state)
        self._cfp = cfp

    async def run(self) -> None:
        _set_neg_id(self, self._cfp.cfp_id)
        self._goto_next()


class LookUpCandidates(LinearState):
    """
    Resolves possible participants for the current CFP using the agent's ContactProvider.

    Uses only the `subject` (maps to capability_name) and `kind` (maps to capability_type) fields of the CFP
    to construct a minimal CapabilitySearch. The resulting agent IDs are written into the
    receivers field of the corresponding NegotiationRecord.
    """

    def __init__(self, next_state: str):
        """
        :param next_state: The next state to transition to.
        """
        super().__init__(next_state=next_state)

    async def run(self) -> None:
        record = self.agent.negotiation_progress.get_record(_get_neg_id(self))
        cfp = record.cfp

        search = CapabilitySearch(capability_name=cfp.subject)
        # Add capability type only if supported by provider
        if self.agent.contact_provider.supports(ContactProviderFeature.SEARCH_TYPE):
            search.capability_type = cfp.kind
        # could be extended to include detail filtering, limit response count, sorting, etc.

        try:
            candidates = self.agent.contact_provider.find_candidates(search)
        except Exception as e:
            logging.error(
                f"Lookup for CFP {cfp.cfp_id} failed: {e}",
                extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
            )
            candidates = []

        record.receivers = [cap.agent_id for cap in candidates]

        logging.debug(
            f"Resolved {len(record.receivers)} candidates for CFP {cfp.cfp_id}",
            extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
        )

        self._goto_next()


class DirectAddressing(LinearState):
    """
    Writes a fixed list of receivers for the current CFP, bypassing discovery.

    Used when the initiator already knows the exact participant (per_order
    OrderAgent ensured upstream): instead of a ContactProvider lookup, the
    given agent IDs are written directly into the receivers field of the
    corresponding NegotiationRecord.

    :param next_state: The next state to transition to.
    :param receivers: Fixed agent IDs to address; must not be empty.
    """

    def __init__(self, next_state: str, receivers: list[str]):
        """
        :param next_state: The next state to transition to.
        :param receivers: Fixed agent IDs to address; must not be empty.
        """
        super().__init__(next_state=next_state)
        self._receivers = receivers

    async def run(self) -> None:
        record = self.agent.negotiation_progress.get_record(_get_neg_id(self))

        record.receivers = list(self._receivers)

        logging.debug(
            f"Addressing CFP {record.cfp.cfp_id} directly at {record.receivers}",
            extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
        )

        self._goto_next()


class SendCFPs(LinearState):
    """
    Sends out all prepared CFPs to the previously discovered candidate agents.

    This state performs the actual message dispatch and registers
    a TickRequest for the response deadline tracking.

    Transitions:
        - next_state: when all CFPs are sent.

    :param next_state: State to transition to after sending.
    :param add_tick_request_fn: Function to register a TickRequest after dispatch.
    """

    def __init__(
        self, next_state: str, add_tick_request_fn: Callable[[TickRequest], None]
    ):
        super().__init__(next_state=next_state)
        self._add_tick_request = add_tick_request_fn

    async def run(self) -> None:
        neg_id = _get_neg_id(self)
        try:
            record = self.agent.negotiation_progress.get_record(neg_id)
        except KeyError:
            # F-B: the record was already dropped (e.g. by a parallel evaluation
            # cycle while the dispatch FSM was between LOOKUP and SEND)
            logging.warning(
                f"Negotiation vanished before send: {neg_id}",
                extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
            )
            self._goto_next()
            return
        cfp = record.cfp
        recipients = record.receivers or []

        if not recipients:
            logging.warning(
                f"Negotiation dropped: No recipients found for CFP {cfp.cfp_id}",
                extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
            )
            self.agent.negotiation_progress.drop(neg_id)
            self._goto_next()
            return

        # Select template based on decision
        template = template_store.CFP_PLAN

        # Send CFP to each recipient
        for agent_id in recipients:
            msg = Message(to=agent_id)
            msg.metadata.update(template.metadata)  # use predefined metadata
            msg.body = cfp.model_dump_json()

            await self.send(msg)

            logging.debug(
                f"CFP {cfp.cfp_id} sent to {agent_id}",
                extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
            )

        record.cfp_sent = True  # F-A: close the pre-send window

        # Schedule tick for this agent at deadline and immediate wake-ups for all recipients
        tick_req = TickRequest(
            client_id=str(self.agent.jid),
            wake_self_at_tick=cfp.deadline_tick,
            wake_targets_immediately=recipients,
        )
        self._add_tick_request(tick_req)

        self._goto_next()


class CollectProposals(BranchingState):
    """
    Checks whether all expected proposals for ongoing negotiations are collected,
    or if a CFP deadline has been reached. If yes, evaluation can proceed.
    Otherwise, request a tick wakeup and return to Idle to wait further.
    """

    def __init__(
        self,
        add_tick_request_fn: Callable[[TickRequest], None],
        primary_state: str,
        secondary_state: str,
    ):
        super().__init__(primary_state=primary_state, secondary_state=secondary_state)
        self._add_tick_request = add_tick_request_fn

    async def run(self) -> None:
        negotiation_progress = self.agent.negotiation_progress
        current_tick = self.agent.time_provider.current_tick
        any_ready = False
        newly_ready = False

        records = negotiation_progress.get_records(
            active_at_tick=current_tick, initiator=True
        )

        for record in records.values():
            if not record.cfp_sent:
                # F-A: pre-send records must never be evaluated as ready
                # (expected ⊆ received is trivially true while nothing was sent)
                continue
            expected = set(record.receivers)
            received = set(record.proposals.keys()) | set(record.refusals.keys())

            if current_tick == record.cfp.deadline_tick or expected.issubset(received):
                # Deadline hit or All proposals received early – okay to proceed
                newly_ready = newly_ready or not record.ready
                record.ready = True  # mark cfp as ready for evaluation
                any_ready = True
            else:
                # not ready yet - register wait
                tick_request = TickRequest(
                    client_id=str(self.agent.jid),
                    wake_self_at_tick=record.cfp.deadline_tick,
                )
                self._add_tick_request(tick_request)

        if not any_ready:
            # keep waiting
            logging.debug(
                "No CFPs to evaluate",
                extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
            )
            self._goto_primary()
        else:
            # at least one cfp was marked for evaluation
            logging.debug(
                "CFPs to evaluate",
                extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
            )
            if newly_ready:
                # wake the own agent in this tick so other behaviours (e.g. the OA's
                # DECIDE) see the concluded negotiation without waiting for a later tick
                self._add_tick_request(
                    TickRequest(
                        client_id=str(self.agent.jid),
                        wake_targets_immediately=[str(self.agent.jid)],
                    )
                )
            self._goto_secondary()


class EvaluateProposals(BranchingState):
    """
    Evaluates ready negotiations and selects the best proposal using a provided evaluation function.
    This state applies domain-specific selection logic to the proposals
    and splits them into accepted and rejected groups for follow-up messaging.

    :param eval_fn: Function that receives all proposals and returns selected subset.
    :param primary_state: if valid proposals are selected for acceptance.
    :param secondary_state: if no proposals are accepted (or timeout reached).
    """

    def __init__(
        self,
        eval_fn: Callable[[CFP, list[ProposalStatus]], None],
        primary_state: str,
        secondary_state: str,
    ):
        super().__init__(primary_state=primary_state, secondary_state=secondary_state)
        self._eval_fn = eval_fn

    async def run(self) -> None:
        negotiation_progress = self.agent.negotiation_progress
        any_accepted = False

        for neg_id, record in negotiation_progress.get_records(initiator=True).items():
            if not record.ready:
                continue  # skip non ready cfps
            if record.has_accepted_proposal():
                continue  # decided in an earlier pass

            proposal_statuses = list(record.proposals.values())
            if not proposal_statuses:
                negotiation_progress.drop(neg_id)
                logging.info(
                    f"Dropped negotiation {neg_id} – no proposals received",
                    extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
                )
                continue
            # Evaluation (in-place)
            self._eval_fn(record.cfp, proposal_statuses)

            # only accept if at least one rating ≥ 0
            valid = [
                (ps.proposal.sender_id, ps.rating)
                for ps in proposal_statuses
                if ps.rating is not None and ps.rating >= 0
            ]
            if not valid:
                negotiation_progress.drop(neg_id)
                logging.info(
                    f"Dropped negotiation {neg_id} – no acceptable proposals after evaluation",
                    extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
                )
                continue

            # select entry with max rating
            # valid = List of tuples: (sender_id, rating)
            selected_id, selected_rating = max(valid, key=lambda item: item[1])
            negotiation_progress.set_proposal_decision(
                neg_id=neg_id, agent_id=selected_id, accepted=True
            )

            logging.debug(
                f"Accepted proposal from {selected_id} in negotiation {neg_id}",
                extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
            )
            any_accepted = True

        if any_accepted:
            self._goto_primary()  # → BUILD
        else:
            self._goto_secondary()  # → IDLE


class SendProposalResponses(LinearState):
    """
    Sends out all ACCEPT/REJECT messages resulting from the proposal evaluation.

    This state performs the actual message transmission to participants based
    on previously built response messages.

    :param next_state: State to transition to after sending.
    """

    def __init__(self, next_state: str):
        super().__init__(next_state=next_state)

    async def run(self) -> None:
        negotiation_progress = self.agent.negotiation_progress

        for neg_id, record in negotiation_progress.get_records(initiator=True).items():
            if not record.ready:
                continue  # record was not evaluated yet

            for agent_id, proposal_status in record.proposals.items():
                if proposal_status.response_sent:
                    continue  # answered in an earlier pass
                if proposal_status.accepted is None:
                    logging.debug(
                        "found a proposal that was marked for evaluation but had no result set",
                        extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
                    )
                    continue  # acceptance was not set

                # Select template based on decision
                template = (
                    template_store.ACCEPT_PROPOSAL_PLAN
                    if proposal_status.accepted
                    else template_store.REJECT_PROPOSAL_PLAN
                )

                msg = Message(to=agent_id)
                msg.metadata.update(template.metadata)  # use predefined metadata

                msg.body = ProposalResponse(
                    proposal_id=proposal_status.proposal.proposal_id,
                    cfp_id=record.cfp.cfp_id,
                    sender_id=str(self.agent.jid),
                ).model_dump_json()

                # send
                await self.send(msg)
                proposal_status.response_sent = True

        self._goto_next()
