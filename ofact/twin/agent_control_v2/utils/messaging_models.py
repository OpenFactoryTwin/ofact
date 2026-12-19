# This file was developed with AI assistance.
"""
messaging_models.py contains message-oriented data models used for decentralized agent communication,
especially during negotiation processes based on the Call for Proposal (CFP) protocol.

These models are used both internally for planning coordination and externally for serializing messages
to be exchanged between agents. They are structured using Pydantic for validation and parsing.

Includes:
- Abstract base class `CFP` and its two concrete implementations:
  - `ProcessExecutionCFP`: For tasks like transport, assembly, or machining.
  - `EntityRequestCFP`: For requesting parts, tools, or other resources.
- Abstract base class `Proposal` and its two concrete implementations:
  - `ProcessExecutionProposal`: For proposed solutions on transport, assembly, or machining.
  - `EntityRequestProposal`: For proposed solutions on parts, tools, or other resources.
- ``inform`` message bodies of the ontology ``EXECUTE`` (``TemplateStore.INFORM_RESULT_PLAN``):
  - `ExecutionResult`: RA -> OA, result of one process execution (actual-PE).
  - `CompletionReport`: OA -> OPA (customer order) or -> requesting RA (supply).
- ``build_inform_message`` creates a SPADE message whose metadata matches
``TemplateStore.INFORM_RESULT_PLAN``.

@last update: 09.07.2025 by Roman Sliwinski
"""

# This file was developed with AI assistance.

# Imports Part 1: Standard Imports
from typing import Optional, List, Literal, Tuple
from uuid import UUID
from abc import ABC

# Imports Part 2: PIP Imports
from pydantic import BaseModel, Field
from spade.message import Message

# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.utils.template_store import FIPAProtocol

# setup
logger = setup_dual_logger()  # get (or setup) logger


# =====================================================================================================================
# Base Class extension
# =====================================================================================================================
class DigitalTwinMessage(BaseModel, ABC):
    """
    Changes the default-configuration of pydantic to fit the digital-twin use-case.
    - allows non json-compatible types like tuples
    - rejecting data if it contains other fields than expected (e.g. Typos)
    """

    class Config:
        arbitrary_types_allowed = True  # allow non json-compatible types (Tuple)
        extra = "forbid"  # allow no further fields


# =====================================================================================================================
# Call For Proposal
# =====================================================================================================================


class CFP(DigitalTwinMessage, ABC):
    """
    Abstract base class for all Call for Proposal (CFP) messages.

    CFPs describe a task an agent wants to outsource (e.g. transport, assembly, resource allocation).
    They are used as input for decentralized negotiation via message-based communication.
    Sending this kind of message invites other agents to propose their solution to resolve the task.

    Attributes:
        subject: Describes what is being requested (e.g. "transport_X_to_Y", "assembly_certain_vap", "Screw_M4_45", "Main_AGV").
        kind: Logical type of CFP: either "SUPPLY" or "PROCESS_EXECUTION".
        cfp_id: Globally unique identifier for this CFP. Used for matching replies.
        sender_id: ID of the agent that created this CFP. Used to correctly address responses.
        deadline_tick: Tick by which a proposal must be received. After this, the CFP is considered expired.
        related_order_id: Optional ID of the associated customer or production order.
        order_identification: Optional identification of the State Model Order the
            request serves; resource agents set it on the ProcessExecutions they plan
            (E-023 F13).
        related_vap_id: Optional ID of the related value added process (VAP).
        predecessor_cfp_chain: Optional list of CFP IDs that led to this sub-CFP (traceable delegation).
    """

    subject: str
    kind: Literal["SUPPLY", "PROCESS_EXECUTION"]
    cfp_id: UUID
    sender_id: str
    deadline_tick: int
    related_order_id: Optional[UUID] = None
    order_identification: Optional[int] = None
    related_vap_id: Optional[UUID] = (
        None  # ist bei adrian nen String - Adrian befürchtet das ist nicht unique - man kann eigenltich nur über cfp_id's gehen
    )
    predecessor_cfp_chain: Optional[List[UUID]] = None


class ProcessExecutionCFP(CFP):
    """
    CFP for executing a specific process (e.g. transport, machining, assembly).

    Attributes:
        kind: Always "PROCESS_EXECUTION".
        preferred_tick_window: (earliest start, latest process end), half-open
            ``[start, end)`` (ADR 0024).
        main_part_id: identification of the main part (workpiece) the process works on.
        destination_id: identification of the resource the main part should end at.
        origin_id: identification of the resource the main part starts from
            (transport); None = the main part has to be at the responder's resource.
        time_preference: "asap", "alap" or "none"; None = the responder's default.
        commitment: "fix" or "estimate"; None = the responder's default.
        carrier_id: identification of the carrier bound to the order (ADR 0022);
            None = no carrier yet (a carrier pool may pick one).
        keep_on_carrier: the main part stays on its carrier at the destination
            (the next process needs the carrier as support).
        binding_release_tick: optimal estimate when the order releases the
            carrier it binds (ADR 0029); None = unknown.
    """

    kind: Literal["PROCESS_EXECUTION"] = "PROCESS_EXECUTION"
    preferred_tick_window: Tuple[int, int]
    main_part_id: Optional[int] = None
    time_preference: Optional[Literal["asap", "alap", "none"]] = None
    commitment: Optional[Literal["fix", "estimate"]] = None
    destination_id: Optional[int] = None
    origin_id: Optional[int] = None
    carrier_id: Optional[int] = None
    keep_on_carrier: bool = False
    binding_release_tick: Optional[int] = None


class BindingEstimate(DigitalTwinMessage):
    """An order updates the estimate when it releases its carrier (ADR 0029).

    Attributes:
        order_id: the order holding the carrier binding.
        carrier_id: identification of the bound carrier.
        release_tick: optimal estimate of the release (now + remaining duration).
        sender_id: JID of the OrderAgent.
    """

    order_id: UUID
    carrier_id: int
    release_tick: int
    sender_id: str


def build_binding_estimate_message(to: str, estimate: BindingEstimate) -> Message:
    """Build an ``inform`` of the ontology ``PLAN`` with a binding estimate.

    :param to: JID of the ResourceAgent that holds the carrier.
    :param estimate: the binding estimate.
    :return: the SPADE message, ready to send.
    """
    msg = Message(to=to, body=estimate.model_dump_json())
    msg.set_metadata("performative", "inform")
    msg.set_metadata("ontology", "PLAN")
    msg.set_metadata("protocol", FIPAProtocol.CNET.value)
    msg.set_metadata("language", "OWL-S")
    return msg


class Cancellation(DigitalTwinMessage):
    """The initiator withdraws an already awarded request (performative ``cancel``).

    Attributes:
        cfp_id: the awarded request that is withdrawn.
        sender_id: JID of the cancelling agent.
        reason: why, e.g. ``parent_rejected``.
    """

    cfp_id: UUID
    sender_id: str
    reason: Optional[str] = None


class Refusal(DigitalTwinMessage):
    """A participant refuses a CFP (performative ``refuse``).

    Attributes:
        cfp_id: the refused CFP.
        sender_id: JID of the refusing agent.
        reason: why, e.g. ``not_capable`` or ``no_slot``.
        retry_after_tick: earliest tick the refused capacity can be free, if
            known (ADR 0029); None = not a capacity refusal.
    """

    cfp_id: UUID
    sender_id: str
    reason: Optional[str] = None
    retry_after_tick: Optional[int] = None


class RequestedItem(DigitalTwinMessage):
    """One item of an entity request: an entity type with an amount (ADR 0064).

    The item is bound to a concrete part or Order only where the identity counts,
    e.g. the main part of an Order, which keeps its entity type while it is processed.

    Attributes:
        entity_type_id: identification of the requested entity type, if known.
        amount: how many entities of the type are requested.
        part_id: identification of the concrete part the item is bound to, if any.
        order_identification: identification of the Order the item is bound to, if any.
        keep_on_carrier: deliver the part on its carrier (ADR 0022).
    """

    entity_type_id: Optional[int] = None
    amount: int = 1
    part_id: Optional[int] = None
    order_identification: Optional[int] = None
    keep_on_carrier: bool = False


class EntityRequestCFP(CFP):
    """
    CFP for supplying a set of entities: the release of an Order or the supply of parts (ADR 0064).
    Consumed=True and duration!=-1 can not be set at the same time.

    Attributes:
        kind: Always "SUPPLY".
        items: the requested items (entity type with amount, optionally bound to a part or Order).
        target_location: name of the destination, for logs and messages.
        destination_ids: the resources the items must reach, i.e. the last resource of the Processes.
        due_tick: tick by which the items are needed; -1 means "as fast as possible".
        duration: Optional duration the entity is required. -1 means unknown or unlimited.
        consumed: Whether the supplied entity will be consumed (True) or returned (False).
    """

    kind: Literal["SUPPLY"] = "SUPPLY"
    items: List[RequestedItem] = Field(default_factory=list)
    target_location: str
    destination_ids: List[int] = Field(default_factory=list)
    due_tick: Optional[int] = -1
    duration: Optional[int] = -1
    consumed: bool = False

    @property
    def destination_id(self) -> Optional[int]:
        """The destination if there is exactly one, else None."""
        return self.destination_ids[0] if len(self.destination_ids) == 1 else None


# =====================================================================================================================
# Proposal
# =====================================================================================================================


class Proposal(DigitalTwinMessage, ABC):
    """
    Abstract base class for all agent proposals submitted in response to a CFP.

    Attributes:
        proposal_id: Unique identifier for this proposal.
        sender_id: ID of the agent sending the proposal.
        cfp_id: ID of the CFP this proposal responds to.
        metadata: Optional dictionary with arbitrary additional information (e.g. cost, quality, duration).
    """

    proposal_id: UUID
    sender_id: str
    cfp_id: UUID
    metadata: Optional[dict] = None


class ProcessExecutionProposal(Proposal):
    """
    Proposal to execute a process at a certain time window.

    Attributes:
        proposed_tick_window: (start, process end) of the proposed execution,
            half-open ``[start, end)`` (ADR 0024).
        carrier_id: the carrier that holds the main part after the process (ADR 0022), if any.
    """

    proposed_tick_window: Tuple[int, int]
    carrier_id: Optional[int] = None


class EntityRequestProposal(Proposal):
    """
    Proposal to supply an entity at a certain time.

    Attributes:
        delivery_tick: When the part/resource will be available at the target location.
        duration: Optional – how long the resource will be available. (-1 means unlimited.)
    """

    delivery_tick: int
    duration: Optional[int] = -1
    carrier_id: Optional[int] = None  # carrier the part arrives on (ADR 0022)


# =====================================================================================================================
# Proposal Response
# =====================================================================================================================


class ProposalResponse(DigitalTwinMessage):
    """
    Class for all agent proposals responses (accept/reject).

    Attributes:
        proposal_id: Unique identifier for this proposal.
        cfp_id: ID of the CFP this proposal responds to.
    """

    proposal_id: UUID
    sender_id: str
    cfp_id: UUID


# =====================================================================================================================
# Assembly-Priority Chart
# =====================================================================================================================


class ValueAddedProcessNode(DigitalTwinMessage):
    """
    Flattened Value Added Process for agent consumption.

    Contains only the information relevant to production planning:
    - Process identification (id, name)
    - Quantity (how many times this VAP is needed)
    - Dependencies (which VAPs must complete before this one)
    - Successors (which VAPs depend on this one, optional but useful for lookahead)

    "example": {
        "id": 22581,
        "name": "front_wheel_tire_install",
        "quantity_required": 2,
        "quantity_executed": 0,
        "predecessors": [12345],
        "successors": [99999]
    }
    """

    id: int = Field(
        ..., description="Unique VAP identifier (from global VAP definition)"
    )
    name: str = Field(..., description="Human-readable process name for debugging")
    quantity_required: int = Field(default=1, description="How many needed")
    quantity_executed: int = Field(default=0, description="How many done")
    predecessors: List[int] = Field(
        default_factory=list, description="VAP IDs that must complete before this one"
    )
    successors: List[int] = Field(
        default_factory=list,
        description="VAP IDs that depend on this one (optional, for lookahead)",
    )


class PriorityChart(DigitalTwinMessage):
    """
    Flattened Assembly Priority Chart.

    A serializable dependency graph for a specific product configuration.
    Agents query this to understand production sequence and requirements.

    Design principle:
    - VAPs are deduplicated (each VAP appears once, with quantity field)
    - Only dependencies relevant to THIS configuration are included
    - No circular references, fully serializable

     "example": {
                "product_configuration_id": "cfg_abc123def456",
                "vaps": {
                    12345: {
                        "id": 12345,
                        "name": "engine_install",
                        "quantity_required": 1,
                        "quantity_executed": 0,
                        "predecessors": [],
                        "successors": [22581, 22582]
                    },
                    22581: {
                        "id": 22581,
                        "name": "front_wheel_tire_install",
                        "quantity_required": 2,
                        "quantity_executed": 0,
                        "predecessors": [12345],
                        "successors": [99999]
                    }
                    22582: {
                        ...
                    }
                }
    }
    """

    product_configuration_id: str = Field(
        ..., description="ProductConfig hash (features) for this APC"
    )
    vaps: dict[int, ValueAddedProcessNode] = Field(
        default_factory=dict, description="VAP ID -> ValueAddedProcessNode mapping"
    )

    # optional access
    # def get_root_vaps(self) -> List[ValueAddedProcessNode]:
    #     """Return all VAPs with no predecessors (entry points for execution)."""
    #     return [vap for vap in self.vaps.values() if not vap.predecessors]
    #
    # def get_leaf_vaps(self) -> List[ValueAddedProcessNode]:
    #     """Return all VAPs with no successors (final steps)."""
    #     return [vap for vap in self.vaps.values() if not vap.successors]


class ExecutionResult(DigitalTwinMessage):
    """Result of one process execution, sent by the RA to the requesting OA.

    Attributes:
        cfp_id: ID of the ProcessExecution CFP the execution belongs to (matching key at the OA).
        sender_id: JID of the reporting RA.
        success: True if the execution succeeded.
        actual_start_tick: actual start.
        actual_end_tick: actual end.
        plan_pe_id: ID of the plan-PE in the State Model, if known.
        actual_process_execution_ids: StateModel ids of the actual executions
            (FINISHED; the OrderAgent completes its WorkOrder with them, ADR 0030).
        kind: ``STARTED`` (execution began), ``FINISHED`` or ``FAILED``.
        reason: why it failed (``FAILED`` only), e.g. ``part_not_at_origin``.
    """

    cfp_id: UUID
    sender_id: str
    success: bool
    actual_start_tick: int
    actual_end_tick: int
    plan_pe_id: Optional[int] = None
    actual_process_execution_ids: list[int] = []
    kind: Literal["STARTED", "FINISHED", "FAILED"] = "FINISHED"
    reason: Optional[str] = None


class CompletionReport(DigitalTwinMessage):
    """Completion of an order or supply request, sent by the OA to its requester.

    Attributes:
        request_id: ID of the request (CFP) the OA accepted.
        order_id: ID of the order record at the OA.
        sender_id: JID of the reporting OA.
        outcome: ``DONE`` or ``FAILED``.
        finished_tick: tick of completion.
        reason: why the order failed (``FAILED`` only).
    """

    request_id: UUID
    order_id: UUID
    sender_id: str
    outcome: Literal["DONE", "FAILED"]
    finished_tick: int
    reason: Optional[str] = None


def build_inform_message(to: str, body: DigitalTwinMessage) -> Message:
    """Build an ``inform`` message matching ``TemplateStore.INFORM_RESULT_PLAN``.

    :param to: JID of the receiver.
    :param body: message body (``ExecutionResult`` or ``CompletionReport``).
    :return: the SPADE message, ready to send.
    """
    msg = Message(to=to, body=body.model_dump_json())
    msg.set_metadata("performative", "inform")
    msg.set_metadata("ontology", "EXECUTE")
    msg.set_metadata("protocol", FIPAProtocol.CNET.value)
    msg.set_metadata("language", "OWL-S")
    return msg


def build_cancel_message(
    to: str, cfp_id: UUID, sender_id: str, reason: Optional[str] = None
) -> Message:
    """Build a ``cancel`` message that withdraws an awarded request (``TemplateStore.CANCEL_PLAN``).

    :param to: JID of the participant the request was awarded to.
    :param cfp_id: the withdrawn request.
    :param sender_id: JID of the cancelling agent.
    :param reason: why it is withdrawn.
    :return: the SPADE message, ready to send.
    """
    body = Cancellation(cfp_id=cfp_id, sender_id=sender_id, reason=reason)
    msg = Message(to=to, body=body.model_dump_json())
    msg.set_metadata("performative", "cancel")
    msg.set_metadata("ontology", "PLAN")
    msg.set_metadata("protocol", FIPAProtocol.CNET.value)
    msg.set_metadata("language", "OWL-S")
    return msg
