"""
agent_context/shared.py

Agent context shared by all agent types: state of ongoing negotiations (CFP/Proposal exchange),
usable both as initiator and as participant.

Part of the agent_context package (see also: order.py, resource.py).

Classes:
- ProposalStatus: A single submitted proposal with rating, decision and send flag
- NegotiationRecord: Full record of one negotiation (CFP, proposals, role, receivers, flags)
- NegotiationProgress: Service class managing all negotiations of an agent

Usage:
Instantiate one NegotiationProgress per agent and attach it to the agent for centralized access
by all behaviours.

@last update: 26.09.2026 by Roman Sliwinski
"""

# This file was developed with AI assistance.

# Imports Part 1: Standard Imports
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from uuid import UUID
import json

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.utils.messaging_models import CFP, Proposal
from ofact.twin.utils import setup_dual_logger

# setup
logging = setup_dual_logger()  # get (or setup) logger

# ----------------------------
# NegotiationProgress classes
# ----------------------------


@dataclass
class ProposalStatus:
    """
    Tracks a single agent's submitted proposal and its evaluation result.

    Attributes:
    - proposal: Submitted Agent Proposal
    - rating: Evaluation score (None if not rated)
    - accepted: True/False if decision was made by the initiator, None if undecided
    - sent: True if the proposal was sent to an initiator by the participant
    - response_sent: True once the initiator sent its accept / reject for it
    """

    proposal: Proposal
    rating: Optional[float] = None
    accepted: Optional[bool] = None
    sent: bool = False
    response_sent: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal": self.proposal.model_dump(),  # uses Pydantic
            "rating": self.rating,
            "accepted": self.accepted,
            "sent": self.sent,
        }

    def to_json_str(self) -> str:
        return json.dumps(self.to_dict(), default=str)


@dataclass
class NegotiationRecord:
    """
    Full record of a single negotiation instance.

    Attributes:
    - cfp: Original Call for Proposal (CFP)
    - proposals: Map of agent_id -> ProposalStatus
    - initiator: True if record was added by an agent who looks for responses. False if record is received and needs response.
    - accepted: Participant can mark the proposal as accepted to trigger further processing.
    - receivers: Initiator saves a List of agent names, which should have received this cfp
    - ready: Initiator uses this flag to mark a record as ready for evaluation.
    - cfp_sent: True once SendCFPs actually dispatched the CFP (F-A); False means
      the pre-send window where the record must not be evaluated as ready.
    - parent_id: negotiation this sub-request serves (branch tree), None for a top-level request.
    - child_ids: sub-requests opened for this negotiation (e.g. supply CFPs of an RA).
    """

    cfp: CFP
    proposals: Dict[str, ProposalStatus] = field(default_factory=dict)
    initiator: bool = True
    accepted: Optional[bool] = None
    receivers: list[str] = field(default_factory=list)
    ready: bool = False
    cfp_sent: bool = False
    parent_id: Optional[UUID] = None
    child_ids: list[UUID] = field(default_factory=list)
    refusals: Dict[str, Optional[str]] = field(default_factory=dict)  # sender -> reason
    # sender -> earliest tick the refused capacity can be free (ADR 0029)
    retry_after_ticks: Dict[str, Optional[int]] = field(default_factory=dict)

    def has_accepted_proposal(self) -> bool:
        """True if one proposal of this negotiation was accepted."""
        return any(ps.accepted is True for ps in self.proposals.values())

    def is_active_at_tick(self, tick: int) -> bool:
        return tick <= self.cfp.deadline_tick

    def to_dict(self) -> dict[str, Any]:
        return {
            "cfp": self.cfp.model_dump(),
            "initiator": self.initiator,
            "accepted": self.accepted,
            "proposals": [ps.to_dict() for ps in self.proposals.values()],
        }

    def to_json_str(self) -> str:
        return json.dumps(self.to_dict(), default=str)


def _min_tick(ticks) -> Optional[int]:
    """Minimum of the known ticks, None if none is known."""
    return min((t for t in ticks if t is not None), default=None)


class NegotiationProgress:
    """
    Tracks all ongoing negotiations in the system.

    Each negotiation is identified by a unique ID and contains:
    - the original Call for Proposal (CFP)
    - a mapping of agent responses and their evaluation status
    """

    def __init__(self, owner_agent_id: str):
        """
        Initializes an empty negotiation state container.
        :param owner_agent_id: agent_id is needed for precise logging
        """
        self.owner_agent_id = owner_agent_id
        self._records: Dict[UUID, NegotiationRecord] = {}
        self._cancellations: set[UUID] = (
            set()
        )  # awarded requests withdrawn by the initiator
        # dropped negotiations: (refusal reasons, retry tick), read by the initiator (T-0148)
        self._dropped_refusals: Dict[UUID, tuple[list[str], Optional[int]]] = {}

    def add_record(
        self, cfp: CFP, is_initiator: bool = True, parent_id: Optional[UUID] = None
    ) -> UUID:
        """
        Registers a new negotiation.

        :param cfp: The Call for Proposal (CFP) object.
        :param is_initiator: If True, this agent initiated the CFP. Otherwise, it was received externally.
        :param parent_id: negotiation this sub-request serves (branch tree); linked both ways.
        :return: Negotiation ID (equals the CFP's UUID)
        :raise KeyError: if parent_id is given but unknown
        """
        negotiation_id = cfp.cfp_id
        if parent_id is not None:
            if parent_id not in self._records:
                raise KeyError(f"No such parent negotiation: {parent_id}")
            self._records[parent_id].child_ids.append(negotiation_id)
        record = NegotiationRecord(cfp=cfp, initiator=is_initiator, parent_id=parent_id)
        self._records[negotiation_id] = record
        role = "initiator" if is_initiator else "responder"
        logging.debug(
            f"Added negotiation {negotiation_id} as {role}",
            extra={"obj_id": self.owner_agent_id},
        )
        return negotiation_id

    def get_record(self, negotiation_id: UUID) -> NegotiationRecord:
        """
        :param negotiation_id: The negotiation ID which holds the requested record
        :retruns: negotiation record by given negotiation_id
        """
        return self._records[negotiation_id]

    def get_records(
        self, active_at_tick: Optional[int] = None, initiator: Optional[bool] = None
    ) -> Dict[UUID, NegotiationRecord]:
        """
        Returns negotiation records, optionally filtered by role and activity at a specific tick.

        :param active_at_tick: If set, only negotiations active at this tick are included
        :param initiator: If True/False, filters for own or external CFPs
        :return: Filtered dict of negotiation records
        """
        result = {}
        for neg_id, record in self._records.items():
            if initiator is not None and record.initiator != initiator:
                continue
            if active_at_tick is not None and not record.is_active_at_tick(
                active_at_tick
            ):
                continue
            result[neg_id] = record

        return result

    def add_proposal(self, proposal: Proposal):
        """
        Adds or updates a proposal for a given negotiation.
        Used by initiators (collecting external proposals) and responders (storing own).

        :param proposal: Proposal from (or for) an agent
        :raise KeyError: if negotiation ID is invalid
        """
        record = self._records.get(proposal.cfp_id)
        if not record:
            logging.warning(
                f"raise KeyError: No such negotiation: {proposal.cfp_id}",
                extra={"obj_id": self.owner_agent_id},
            )
            raise KeyError(f"No such negotiation: {proposal.cfp_id}")
        record.proposals[proposal.sender_id] = ProposalStatus(proposal=proposal)
        logging.debug(
            f"Added proposal for '{proposal.sender_id}' to negotiation '{proposal.cfp_id}'",
            extra={"obj_id": self.owner_agent_id},
        )

    def awarded_children(self, parent_id: UUID) -> list[tuple[UUID, str]]:
        """Own sub-requests of ``parent_id`` with the participant they were awarded to.

        Found via the children's ``parent_id`` (the parent record may be gone).

        :return: list of (sub-request id, JID of the awarded participant)
        """
        return [
            (neg_id, sender)
            for neg_id, record in self._records.items()
            if record.initiator and record.parent_id == parent_id
            for sender, status in record.proposals.items()
            if status.accepted
        ]

    def add_cancellation(self, neg_id: UUID) -> None:
        """Record that the initiator withdrew an awarded request (record may be gone)."""
        self._cancellations.add(neg_id)

    def pop_cancellations(self) -> list[UUID]:
        """Return and forget the withdrawn requests not handled yet."""
        cancellations = sorted(self._cancellations, key=str)
        self._cancellations.clear()
        return cancellations

    def add_refusal(
        self,
        neg_id: UUID,
        sender_id: str,
        reason: Optional[str],
        retry_after_tick: Optional[int] = None,
    ) -> None:
        """Record that a participant refused the CFP (counts as its answer).

        :param neg_id: CFP id
        :param sender_id: JID of the refusing participant
        :param reason: refuse reason, if given
        """
        record = self._records.get(neg_id)
        if record is None:
            logging.debug(
                f"refusal for unknown negotiation {neg_id} ignored",
                extra={"obj_id": self.owner_agent_id},
            )
            return
        record.refusals[sender_id] = reason
        record.retry_after_ticks[sender_id] = retry_after_tick

    def set_proposal_decision(self, neg_id: UUID, agent_id: str, accepted: bool = True):
        """
        Marks a proposal as accepted (or rejected).

        This function supports:

        1. **As initiator**:
           - Accepts one proposal (others are implicitly rejected).
           - `accepted` must be `True`, otherwise raises.

        2. **As participant**:
           - Can mark own single proposal as accepted or rejected.
           - Uses `accepted` flag to reflect received response.

        :param neg_id: ID of the negotiation
        :param agent_id: Agent ID whose proposal is targeted
        :param accepted: True if accepted, False if rejected (only for participants)
        :raises KeyError: If negotiation or proposal not found
        :raises PermissionError: If the operation is invalid for the role/context
        """
        record: NegotiationRecord = self._records.get(neg_id)
        if not record or agent_id not in record.proposals:
            logging.warning(
                f"raise KeyError: Invalid negotiation or agent_id: {neg_id} / {agent_id}",
                extra={"obj_id": self.owner_agent_id},
            )
            raise KeyError(f"Invalid negotiation or agent_id: {neg_id} / {agent_id}")

        if record.initiator:
            if not accepted:
                logging.warning(
                    "Initiator cannot explicitly reject a proposal; must select one to accept.",
                    extra={"obj_id": self.owner_agent_id},
                )
                raise PermissionError(
                    "Initiator must accept one proposal; rejection is implicit."
                )

            for aid in record.proposals:
                record.proposals[aid].accepted = aid == agent_id
            logging.debug(
                f"Accepted proposal from '{agent_id}' in negotiation '{neg_id}' (as initiator)",
                extra={"obj_id": self.owner_agent_id},
            )
        else:
            # proposals are keyed by sender JID; owner_agent_id is only a log id
            if len(record.proposals) != 1:
                logging.warning(
                    "raise PermissionError: Only own single proposal may be updated (as participant).",
                    extra={"obj_id": self.owner_agent_id},
                )
                raise PermissionError(
                    "Only own single proposal may be updated (as participant)."
                )

            record.proposals[agent_id].accepted = accepted
            state = "accepted" if accepted else "rejected"
            logging.debug(
                f"Marked own proposal as {state} in negotiation '{neg_id}' (as participant)",
                extra={"obj_id": self.owner_agent_id},
            )

    def accept_cfp(self, neg_id: UUID):
        """
        Marks the CFP in this negotiation as accepted by the participant.
        Only valid for participants (not the initiator).

        :param neg_id: CFP ID (UUID)
        :raises KeyError: If negotiation not found
        :raises PermissionError: If called on a negotiation initiated by this agent
        """
        record: NegotiationRecord = self._records.get(neg_id)
        if not record:
            logging.warning(
                f"raise KeyError: Invalid negotiation id: {neg_id}",
                extra={"obj_id": self.owner_agent_id},
            )
            raise KeyError(f"Invalid negotiation id: {neg_id}")
        if record.initiator:
            logging.warning(
                "raise PermissionError: CFP can only be accepted by participants.",
                extra={"obj_id": self.owner_agent_id},
            )
            raise PermissionError("CFP can only be accepted by participants.")
        record.accepted = True  # was record.cfp_accepted: a field that does not exist

    # ---------- branch tree (sub-requests) ----------

    def children_open(self, neg_id: UUID) -> bool:
        """True while at least one sub-request of ``neg_id`` is still undecided.

        A child counts as decided once a proposal was accepted or the child record
        was dropped (no acceptable offer).

        :param neg_id: ID of the parent negotiation
        :raises KeyError: if the parent negotiation is unknown
        """
        parent = self._records[neg_id]
        return any(
            child_id in self._records
            and not self._records[child_id].has_accepted_proposal()
            for child_id in parent.child_ids
        )

    def children_covered(self, neg_id: UUID) -> bool:
        """True if every sub-request of ``neg_id`` has an accepted proposal.

        A dropped child (no acceptable offer) means the demand is not covered.
        Without sub-requests the demand is covered trivially.

        :param neg_id: ID of the parent negotiation
        :raises KeyError: if the parent negotiation is unknown
        """
        parent = self._records[neg_id]
        return all(
            child_id in self._records
            and self._records[child_id].has_accepted_proposal()
            for child_id in parent.child_ids
        )

    def drop(self, neg_id: UUID):
        """
        Removes a negotiation and its data from the record.

        :param neg_id: ID of the negotiation to remove
        :raises KeyError: if negotiation does not exist
        """
        if neg_id not in self._records:
            logging.warning(
                f"No such negotiation: {neg_id}", extra={"obj_id": self.owner_agent_id}
            )
            raise KeyError(f"No such negotiation: {neg_id}")
        record = self._records[neg_id]
        reasons = sorted({r for r in record.refusals.values() if r})
        tick = _min_tick(record.retry_after_ticks.values())
        if reasons or tick is not None:
            self._dropped_refusals[neg_id] = (reasons, tick)
        for child_id in record.child_ids:  # children are read through their parent
            self._dropped_refusals.pop(child_id, None)
        del self._records[neg_id]
        logging.debug(
            f"Dropped negotiation: {neg_id.hex}", extra={"obj_id": self.owner_agent_id}
        )

    def pop_dropped_refusals(self, neg_id: UUID) -> list[str]:
        """Refusal reasons of a dropped negotiation, removed on reading.

        :param neg_id: ID of the dropped negotiation
        :return: the distinct reasons, [] if none were given or already read
        """
        return self._dropped_refusals.pop(neg_id, ([], None))[0]

    def retry_after_of(self, neg_id: UUID) -> Optional[int]:
        """Earliest retry tick the refusals of a negotiation name, also after a drop.

        :param neg_id: ID of the negotiation
        :return: the minimum ``retry_after_tick`` of its refusals, or None
        """
        record = self._records.get(neg_id)
        if record is not None:
            return _min_tick(record.retry_after_ticks.values())
        return self._dropped_refusals.get(neg_id, ([], None))[1]

    def children_retry_after(self, neg_id: UUID) -> Optional[int]:
        """Earliest retry tick of the refused sub-requests of ``neg_id`` (ADR 0029).

        :param neg_id: ID of the parent negotiation
        :raises KeyError: if the parent negotiation is unknown
        """
        children = self._records[neg_id].child_ids
        return _min_tick(self.retry_after_of(child_id) for child_id in children)

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner_agent_id": self.owner_agent_id,
            "records": {str(k): v.to_dict() for k, v in self._records.items()},
        }

    def to_json_str(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)
