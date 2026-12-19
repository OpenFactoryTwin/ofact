# This file was developed with AI assistance.
"""
agent_context/order.py

Order-Agent context: execution state and production planning for orders that require
value-added processes (VAPs).

Part of the agent_context package (see also: resource.py, shared.py, order_pool.py).

Classes:
- OrderKind: customer order (from the OPA) or supply request (from an RA)
- OrderOutcome: final outcome of an order record (DONE / FAILED)
- ValueAddedProcessState: Lifecycle states of a single VAP execution instance
- ValueAddedProcessProgress: Data model tracking one concrete VAP execution (state, negotiation link, audit trail)
- OrderRecord: Data model holding order metadata, requester, VAP instances and current planning state
- OrderProgress: Service class managing all active OrderRecords of an Order-Agent
                 (query + mutation API used by the FSM behaviours)

Changes v2 (behaviours.md §4, agents_and_context.md §4.2):
- the requester is stored on the record (``requester_id``, ``request_id``): the negotiation
  record is dropped after accept, the completion report still needs an address
- several VAP instances can be in flight (``in_flight``) -> parallelism and request look-ahead
- ``is_finished`` answers "is the order done?"; ``get_possible_vaps`` returning ``[]`` now only
  means "nothing to request right now"
- a retry budget can turn a failed instance into ``FAILED`` instead of retrying forever

Usage:
Instantiate one OrderProgress per Order-Agent and attach it to the agent for centralized access
by all behaviours.

@last update: 23.10.2026
"""
# This file was developed with AI assistance.

# Imports Part 1: Standard Imports
from enum import Enum
from typing import Callable, Dict, Iterable, List, Optional
from uuid import UUID

# Imports Part 2: PIP Imports
from pydantic import BaseModel, Field

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.utils.messaging_models import PriorityChart
from ofact.twin.utils import setup_dual_logger

# setup
logging = setup_dual_logger()  # get (or setup) logger

# ----------------------------
# OrderProgress classes
# ----------------------------


class OrderKind(str, Enum):
    """Where an order record comes from."""

    CUSTOMER = "customer"  # released by the OPA (Block 1)
    SUPPLY = "supply"  # child request from an RA (Block 4)


class OrderOutcome(str, Enum):
    """Final outcome of an order record (Block 5)."""

    DONE = "done"
    FAILED = "failed"


class ValueAddedProcessState(str, Enum):
    """
    Lifecycle states for a single VAP execution instance.
    Each ValueAddedProcessProgress represents one concrete execution of a VAP and moves through these states.
    """

    PENDING = "pending"  # VAP predecessors are not yet all completed. Cannot be executed in this state.
    ELIGIBLE = (
        "eligible"  # All VAP predecessors are completed. Ready to be planned/requested.
    )
    REQUESTED = "requested"  # CFP has been sent to Resource-Agents. Connected_negotiation_id is set.
    EXECUTING = "executing"  # Awarded; the process execution is planned or running at a Resource-Agent.
    COMPLETED = "completed"  # This VAP execution has finished successfully.
    FAILED = "failed"  # Retry budget exhausted; the instance is not retried any more.


class ValueAddedProcessProgress(BaseModel):
    """
    Data model: Tracks execution state of a single VAP instance.

    Each ValueAddedProcessProgress represents exactly one concrete execution of a VAP.
    A VAP with quantity_required=2 will have 2 separate ValueAddedProcessProgress instances.
    Each execution has its own audit trail (last_state_change_tick, failed_attempts).
    """

    # Data
    vap_id: int = Field(
        ..., description="ID of the VAP (references PriorityChart.vaps)"
    )
    instance_id: int = Field(..., description="Unique internal ID")
    vap_name: str = Field(..., description="Human Readable Name of the VAP")
    unfulfilled_predecessors: set[int] = Field(
        ...,
        description="vap_id's, where state needs to be COMPLETED before it gets ELIGIBLE",
    )
    successors: set[int] = Field(
        ...,
        description="vap_id's, that need this vap to be COMPLETED before they get ELIGIBLE",
    )
    state: ValueAddedProcessState = Field(
        default=ValueAddedProcessState.PENDING, description="Current execution state"
    )
    connected_negotiation_id: Optional[UUID] = Field(
        default=None,
        description="ID of the negotiation (CFP) while REQUESTED or EXECUTING, else None.",
    )
    # Fields for Audit Trail and Debugging
    last_state_change_tick: Optional[int] = Field(
        default=None, description="Tick when state was last changed"
    )
    failed_attempts: int = Field(
        default=0, description="Count of failed execution attempts for this VAP."
    )
    postponed_attempts: int = Field(
        default=0, description="Count of postponed attempts for this VAP."
    )
    # Execution tracking (Block 3b request timing, T-0108)
    ahead_level: int = Field(
        default=0,
        description="0 = requested when eligible; k = requested k VAPs ahead of its unfinished predecessors",
    )
    expected_end_tick: Optional[int] = Field(
        default=None,
        description="Process end of the award (window end, half-open; ADR 0024)",
    )
    started_tick: Optional[int] = Field(
        default=None, description="Tick the execution started (STARTED result)"
    )

    def _require(self, expected: ValueAddedProcessState) -> None:
        if self.state != expected:
            raise RuntimeError(
                f"Invalid state transition: expected self.state={expected.name}, got {self.state}"
            )

    # +++ State Mutations (Simple, no complex logic in data-storing class)
    def mark_vap_eligible(self, current_tick: int) -> None:
        """PENDING -> ELIGIBLE. Called after determining predecessors are done."""
        self._require(ValueAddedProcessState.PENDING)
        self.state = ValueAddedProcessState.ELIGIBLE
        self.last_state_change_tick = current_tick

    def mark_vap_requested(
        self, current_tick: int, negotiation_id: UUID, ahead_level: int = 0
    ) -> None:
        """ELIGIBLE -> REQUESTED, or PENDING -> REQUESTED when requested ahead.

        Called when the CFP is sent to Resource-Agents.

        :param ahead_level: 0 = eligible; k > 0 = requested k VAPs ahead (request timing depth)
        """
        self._require(
            ValueAddedProcessState.PENDING
            if ahead_level
            else ValueAddedProcessState.ELIGIBLE
        )
        self.state = ValueAddedProcessState.REQUESTED
        self.last_state_change_tick = current_tick
        self.connected_negotiation_id = negotiation_id
        self.ahead_level = ahead_level

    def mark_vap_started(self, current_tick: int) -> None:
        """Record the start of the execution (state stays EXECUTING)."""
        self._require(ValueAddedProcessState.EXECUTING)
        self.started_tick = current_tick

    def withdraw(self, current_tick: int) -> None:
        """REQUESTED / EXECUTING -> PENDING: a predecessor failed, the request ahead is void."""
        self.state = ValueAddedProcessState.PENDING
        self._reset_request(current_tick)

    def _reset_request(self, current_tick: int) -> None:
        self.connected_negotiation_id = None
        self.ahead_level = 0
        self.expected_end_tick = None
        self.started_tick = None
        self.last_state_change_tick = current_tick

    def _back_to_planning(self, exhausted: bool) -> ValueAddedProcessState:
        """FAILED if exhausted, else PENDING while predecessors are open, else ELIGIBLE."""
        if exhausted:
            return ValueAddedProcessState.FAILED
        if self.unfulfilled_predecessors:
            return ValueAddedProcessState.PENDING
        return ValueAddedProcessState.ELIGIBLE

    def mark_as_postponed(
        self,
        current_tick: int,
        retry_budget: Optional[int] = None,
        counts: bool = True,
    ) -> None:
        """REQUESTED -> ELIGIBLE (retry later) or -> FAILED (retry budget exhausted).

        Called when no resource accepted the request in this planning cycle.

        :param retry_budget: number of retries allowed; None = unlimited
        :param counts: False = waiting for capacity (ADR 0029), the budget is not used
        """
        self._require(ValueAddedProcessState.REQUESTED)
        if counts:
            self.postponed_attempts += 1
        exhausted = retry_budget is not None and self.postponed_attempts > retry_budget
        self.state = self._back_to_planning(exhausted)
        self._reset_request(current_tick)

    def mark_vap_executing(self, current_tick: int) -> None:
        """REQUESTED -> EXECUTING. Called when the instance is awarded."""
        self._require(ValueAddedProcessState.REQUESTED)
        self.state = ValueAddedProcessState.EXECUTING
        self.last_state_change_tick = current_tick

    def mark_vap_completed(self, current_tick: int) -> None:
        """EXECUTING -> COMPLETED. Called when the process execution finished successfully."""
        self._require(ValueAddedProcessState.EXECUTING)
        self.state = ValueAddedProcessState.COMPLETED
        self.last_state_change_tick = current_tick

    def mark_vap_failed(
        self, current_tick: int, retry_budget: Optional[int] = None
    ) -> None:
        """EXECUTING -> ELIGIBLE (retry) or -> FAILED (retry budget exhausted).

        :param current_tick: the tick where the state change was applied
        :param retry_budget: number of retries allowed; None = unlimited (v1 behaviour)
        """
        self._require(ValueAddedProcessState.EXECUTING)
        self.failed_attempts += 1
        exhausted = retry_budget is not None and self.failed_attempts > retry_budget
        self.state = self._back_to_planning(exhausted)
        self._reset_request(current_tick)


class OrderRecord(BaseModel):
    """
    Data model: Details and execution state of a single order (customer order or supply request).

    Each VAP with quantity_required=N will have a list of N ValueAddedProcessProgress instances.
    """

    # Order Meta-Data
    order_id: UUID = Field(..., description="Unique order identifier")
    deadline_tick: int = Field(default=-1, description="Deadline tick (-1 = asap)")
    created_tick: int = Field(..., description="Tick when this order was created")
    kind: OrderKind = Field(
        default=OrderKind.CUSTOMER, description="Customer order or supply request"
    )
    requester_id: Optional[str] = Field(
        default=None, description="JID to report completion to (OPA or RA)"
    )
    request_id: Optional[UUID] = Field(
        default=None, description="ID of the accepted request (CFP)"
    )
    parent_order_id: Optional[UUID] = Field(
        default=None, description="Order this supply request serves"
    )
    branch_id: Optional[UUID] = Field(
        default=None, description="Branch in the requester's planning tree"
    )
    failure_reason: Optional[str] = Field(
        default=None, description="Why the order failed (set by fail())"
    )
    main_part_id: Optional[int] = Field(
        default=None,
        description="Identification of the main part (order product or main part selection)",
    )
    carrier_id: Optional[int] = Field(
        default=None, description="Carrier bound to the order (ADR 0022)"
    )
    main_part_location_id: Optional[int] = Field(
        default=None,
        description="Planned location of the main part after its committed transports",
    )
    carrier_agent_id: Optional[str] = Field(
        default=None, description="JID of the ResourceAgent holding the carrier"
    )
    next_request_tick: int = Field(
        default=-1, description="Earliest tick of the next request after a refusal"
    )
    outcome: Optional[OrderOutcome] = Field(
        default=None, description="Set by is_finished(); None while open"
    )
    vap_progress: Dict[int, List[ValueAddedProcessProgress]] = Field(
        default_factory=dict,
        description="vap_id -> list of ValueAddedProcessProgress instances (initialized by add_record)",
    )
    # Order Planning State
    frontiers: set[int] = Field(
        default_factory=set,
        description="vap_ids that have at least one ELIGIBLE instance",
    )
    active_candidates: List[ValueAddedProcessProgress] = Field(
        default_factory=list,
        description="candidates of the open planning cycle (requested, awaiting decision)",
    )
    in_flight: Dict[int, ValueAddedProcessProgress] = Field(
        default_factory=dict,
        description="instance_id -> awarded instance (EXECUTING) awaiting its result",
    )

    @property
    def executing_instance(self) -> Optional[ValueAddedProcessProgress]:
        """Compatibility with v1: the first in-flight instance, or None."""
        return next(iter(self.in_flight.values()), None)


class SupportProcessState(str, Enum):
    """Lifecycle of a support process (e.g. a transport) the OA requested for a supply."""

    REQUESTED = "requested"  # transport request sent, supply answer pending
    COMMITTED = "committed"  # the requesting RA awarded the supply
    COMPLETED = "completed"  # execution result received (success)
    FAILED = "failed"  # execution result received (failure)
    CANCELLED = "cancelled"  # the supply was rejected or withdrawn: transport cancelled


class SupportProcess(BaseModel):
    """A process outside the VAP graph that serves a supply request (Block 4).

    Example: transport of the main part from the warehouse to the printer.
    """

    transport_cfp_id: UUID = Field(
        ..., description="Request sent to the transporting RA"
    )
    supply_cfp_id: UUID = Field(..., description="PartRequest of the RA this serves")
    process_name: str = Field(..., description="Process, e.g. main_part_transport_p")
    part_id: Optional[int] = Field(default=None, description="Part that is moved")
    origin_id: Optional[int] = Field(default=None, description="Where the part is")
    destination_id: Optional[int] = Field(
        default=None, description="Where it is needed"
    )
    state: SupportProcessState = Field(default=SupportProcessState.REQUESTED)


class OrderProgress:
    """
    Service class: Manages execution state and production planning for all current orders of an order agent.

    OrderProgress is the main service class that FSM behaviours interact with. It maintains OrderRecord
    instances and provides query and mutation methods on order execution state.
    """

    def __init__(self, owner_agent_id: str):
        """
        :param owner_agent_id: ID of the Order-Agent that owns these orders
        """
        self.owner_agent_id: str = owner_agent_id
        self._records: Dict[UUID, OrderRecord] = {}
        self._support: Dict[UUID, SupportProcess] = {}  # transport cfp id -> support
        # supply cfp id -> its supports, one transport per item (ADR 0064)
        self._support_by_supply: Dict[UUID, List[SupportProcess]] = {}

    # +++ support processes (Block 4)
    def add_support_process(self, support: SupportProcess) -> None:
        """Register a support process requested for a supply request."""
        self._support[support.transport_cfp_id] = support
        self._support_by_supply.setdefault(support.supply_cfp_id, []).append(support)

    def supports_for_supply(self, supply_cfp_id: UUID) -> List[SupportProcess]:
        """The support processes serving a supply request, one per transported item."""
        return self._support_by_supply.get(supply_cfp_id, [])

    def support_for_supply(self, supply_cfp_id: UUID) -> Optional[SupportProcess]:
        """The first support process serving a supply request, if any."""
        supports = self.supports_for_supply(supply_cfp_id)
        return supports[0] if supports else None

    def find_support_process(self, transport_cfp_id: UUID) -> Optional[SupportProcess]:
        """The support process of a transport request, if any."""
        return self._support.get(transport_cfp_id)

    def commit_support_for_supply(self, supply_cfp_id: UUID) -> List[SupportProcess]:
        """The requesting RA awarded the supply: its support processes are committed.

        A committed transport of an order's main part moves its planned location.
        """
        supports = self.supports_for_supply(supply_cfp_id)
        for support in supports:
            if support.state is not SupportProcessState.REQUESTED:
                continue
            support.state = SupportProcessState.COMMITTED
            for record in self._records.values():
                if (
                    record.main_part_id is not None
                    and record.main_part_id == support.part_id
                ):
                    record.main_part_location_id = support.destination_id
        return supports

    def record_of_main_part(self, part_id: Optional[int]) -> Optional[OrderRecord]:
        """The order record whose main part this is, or None."""
        if part_id is None:
            return None
        return next(
            (r for r in self._records.values() if r.main_part_id == part_id), None
        )

    def cancel_support_for_supply(self, supply_cfp_id: UUID) -> List[SupportProcess]:
        """The supply was rejected or withdrawn: its support processes are cancelled."""
        supports = self.supports_for_supply(supply_cfp_id)
        for support in supports:
            if support.state in (
                SupportProcessState.REQUESTED,
                SupportProcessState.COMMITTED,
            ):
                support.state = SupportProcessState.CANCELLED
        return supports

    def set_support_result(self, transport_cfp_id: UUID, success: bool) -> None:
        """Record the execution result of a support process."""
        support = self._support.get(transport_cfp_id)
        if support is not None:
            support.state = (
                SupportProcessState.COMPLETED if success else SupportProcessState.FAILED
            )

    # +++ helpers
    def _get(self, order_id: UUID) -> OrderRecord:
        record = self._records.get(order_id)
        if record is None:
            logging.warning(
                f"Order {order_id} not found in active records",
                extra={"obj_id": self.owner_agent_id},
            )
            raise ValueError(f"Order {order_id} not found in active records")
        return record

    # +++ Order Lifecycle
    def add_record(
        self,
        order_id: UUID,
        priority_chart: PriorityChart,
        current_tick: int,
        deadline_tick: int = -1,
        kind: OrderKind = OrderKind.CUSTOMER,
        requester_id: Optional[str] = None,
        request_id: Optional[UUID] = None,
        parent_order_id: Optional[UUID] = None,
        branch_id: Optional[UUID] = None,
    ) -> UUID:
        """
        Creates and registers a new OrderRecord. VAPs without predecessors are immediately ELIGIBLE.

        :param order_id: Unique order identifier
        :param priority_chart: PriorityChart model containing VAP structure and dependencies
        :param current_tick: Current simulation tick
        :param deadline_tick: Order deadline tick (-1 = asap)
        :param kind: customer order or supply request
        :param requester_id: JID to report completion to
        :param request_id: ID of the accepted request (CFP)
        :param parent_order_id: order this supply request serves
        :param branch_id: branch in the requester's planning tree
        :return: The order_id of the created record
        :raise ValueError: If order_id already exists in active records
        """
        if order_id in self._records:
            logging.warning(
                f"Order {order_id} already exists in active records",
                extra={"obj_id": self.owner_agent_id},
            )
            raise ValueError(f"Order {order_id} already exists in active records")

        order_record = OrderRecord(
            order_id=order_id,
            deadline_tick=deadline_tick,
            created_tick=current_tick,
            kind=kind,
            requester_id=requester_id,
            request_id=request_id,
            parent_order_id=parent_order_id,
            branch_id=branch_id,
        )
        already_completed_vap_ids = set()

        instance_counter = 0
        for vap_id, flat_vap in priority_chart.vaps.items():
            if len(flat_vap.predecessors) == 0:
                initial_state = ValueAddedProcessState.ELIGIBLE
            else:
                initial_state = ValueAddedProcessState.PENDING
            instances_of_vap = []
            for _ in range(flat_vap.quantity_required):
                instances_of_vap.append(
                    ValueAddedProcessProgress(
                        vap_id=vap_id,
                        instance_id=instance_counter,
                        vap_name=flat_vap.name,
                        unfulfilled_predecessors=set(
                            flat_vap.predecessors
                        ),  # own copy per instance
                        successors=set(flat_vap.successors),
                        state=initial_state,
                        last_state_change_tick=current_tick,
                    )
                )
                instance_counter += 1

            for i in range(min(flat_vap.quantity_executed, len(instances_of_vap))):
                instances_of_vap[i].state = ValueAddedProcessState.COMPLETED
                instances_of_vap[i].last_state_change_tick = -1  # unknown Tick

            if flat_vap.quantity_required == flat_vap.quantity_executed:
                already_completed_vap_ids.add(flat_vap.id)

            order_record.vap_progress[vap_id] = instances_of_vap

        if already_completed_vap_ids:
            self._sanitize_unfulfilled_predecessors(
                order_record, already_completed_vap_ids, current_tick
            )

        for vap_id, instances in order_record.vap_progress.items():
            if any(inst.state == ValueAddedProcessState.ELIGIBLE for inst in instances):
                order_record.frontiers.add(vap_id)

        self._records[order_id] = order_record
        logging.debug(
            f"Order {order_id} created", extra={"obj_id": self.owner_agent_id}
        )
        return order_id

    def get_record(self, order_id: UUID) -> Optional[OrderRecord]:
        """:return: OrderRecord if found, None otherwise"""
        return self._records.get(order_id)

    def iter_records(self) -> List[OrderRecord]:
        """All open order records (a list copy, safe to mutate the progress while iterating)."""
        return list(self._records.values())

    def find_in_flight(
        self, negotiation_id: UUID
    ) -> Optional[tuple[OrderRecord, ValueAddedProcessProgress]]:
        """Record and in-flight instance that belong to a negotiation (CFP id), or None."""
        for record in self._records.values():
            for instance in record.in_flight.values():
                if instance.connected_negotiation_id == negotiation_id:
                    return record, instance
        return None

    def fail(self, order_id: UUID, reason: str) -> None:
        """Mark an order as FAILED with a reason (e.g. Work Order Resolution failed).

        :raise ValueError: If order_id not found
        """
        record = self._get(order_id)
        record.outcome = OrderOutcome.FAILED
        record.failure_reason = reason

    def drop_record(self, order_id: UUID) -> None:
        """
        Removes an OrderRecord from active tracking.

        :raise ValueError: If order_id not found in records
        """
        self._get(order_id)
        logging.debug(
            f"Order {order_id} dropped", extra={"obj_id": self.owner_agent_id}
        )
        del self._records[order_id]

    @classmethod
    def _sanitize_unfulfilled_predecessors(
        cls, order_record: OrderRecord, completed_vap_ids: set[int], current_tick: int
    ) -> None:
        """Removes completed VAPs from unfulfilled_predecessors and, if possible, PENDING -> ELIGIBLE."""
        for instances in order_record.vap_progress.values():
            for instance in instances:
                instance.unfulfilled_predecessors -= completed_vap_ids
                if (
                    len(instance.unfulfilled_predecessors) == 0
                    and instance.state == ValueAddedProcessState.PENDING
                ):
                    instance.state = ValueAddedProcessState.ELIGIBLE
                    instance.last_state_change_tick = current_tick

    # +++ Planning of Execution Steps within an order
    def get_possible_vaps(
        self,
        order_id: UUID,
        limit: int | None = None,
        depth_n: Optional[int] = 0,
        is_anchored: Optional[Callable[[ValueAddedProcessProgress], bool]] = None,
        order_candidates: Optional[
            Callable[[List[ValueAddedProcessProgress]], List[ValueAddedProcessProgress]]
        ] = None,
    ) -> List[ValueAddedProcessProgress]:
        """
        Opens a planning cycle: returns up to ``limit`` instances and stores them as
        ``active_candidates``: one ELIGIBLE instance per frontier VAP, then instances requestable
        ahead (request timing, order_agent.md Block 3b).

        An instance is requestable ahead when every instance of its unfinished predecessor VAPs is
        in flight with its anchor event reached (``is_anchored``) and it stays within ``depth_n``
        VAPs ahead (``None`` = all). ``depth_n=0`` = only eligible instances ("on completion").

        ``order_candidates`` orders the eligible instances before the ``limit`` cut (VAP
        selection rule, ADR 0037); without it they keep the VAP id order. Instances requested
        ahead follow them.

        ``[]`` means "nothing to request right now" (all frontier VAPs are in flight, or the order is
        finished). Use ``is_finished()`` to know whether the order is done.

        :raise ValueError: If order_id not found
        :raise RuntimeError: If a planning cycle is already open, or on a deadlock in the VAP graph
        """
        record = self._get(order_id)
        if record.active_candidates:
            raise RuntimeError(
                f"Order {order_id}: get_possible_vaps() called while planning cycle active. End current cycle first."
            )
        if any(
            inst.state == ValueAddedProcessState.FAILED
            for insts in record.vap_progress.values()
            for inst in insts
        ):
            return []  # the order fails (Block 5); nothing more is requested
        ahead = self._requestable_ahead(record, depth_n, is_anchored)
        if not record.frontiers and not ahead:
            if not record.in_flight:
                self._check_deadlock(record)
            return []

        candidates = []
        for vap_id in sorted(record.frontiers):
            eligible = next(
                (
                    inst
                    for inst in record.vap_progress[vap_id]
                    if inst.state == ValueAddedProcessState.ELIGIBLE
                ),
                None,
            )
            if eligible is not None:
                candidates.append(eligible)
        if order_candidates is not None and len(candidates) > 1:
            candidates = order_candidates(candidates)
        candidates.extend(ahead)
        if limit is not None:
            # planned steps not started yet count: one main part, not two stations
            # at once (E-027 F29, T-0355); requests ahead count alike
            candidates = candidates[: max(0, limit - self.planned_not_started(record))]

        record.active_candidates = candidates
        return candidates

    def release_vaps(
        self, order_id: UUID, vap_ids: Iterable[int], current_tick: int
    ) -> None:
        """VAPs the WorkOrder declares possible become ELIGIBLE (ADR 0030).

        The WorkOrder decides the sequence (alternatives per predecessor tuple);
        PENDING instances of these VAPs drop their open predecessors.

        :raise ValueError: If order_id not found
        """
        record = self._get(order_id)
        for vap_id in vap_ids:
            for instance in record.vap_progress.get(vap_id, []):
                if instance.state == ValueAddedProcessState.PENDING:
                    instance.unfulfilled_predecessors.clear()
                    instance.state = ValueAddedProcessState.ELIGIBLE
                    instance.last_state_change_tick = current_tick
                self._update_frontier(record, instance)

    def mark_vaps_requested(
        self, order_id: UUID, instance_cfp_mapping: Dict[int, UUID], current_tick: int
    ) -> None:
        """
        Marks the requested candidates as REQUESTED (with their CFP ids). Candidates not in the mapping
        leave the planning cycle (they stay ELIGIBLE).

        :raise ValueError: If order_id not found or an instance_id is not a candidate
        """
        record = self._get(order_id)
        candidate_ids = {c.instance_id for c in record.active_candidates}
        unknown = set(instance_cfp_mapping) - candidate_ids
        if unknown:
            raise ValueError(
                f"Order {order_id}: instances {sorted(unknown)} are not active candidates"
            )
        requested = []
        for candidate in record.active_candidates:
            if candidate.instance_id in instance_cfp_mapping:
                candidate.mark_vap_requested(
                    current_tick,
                    instance_cfp_mapping[candidate.instance_id],
                    ahead_level=self.ahead_level_of(record, candidate),
                )
                requested.append(candidate)
        record.active_candidates = requested

    def predecessor_instances(
        self, record: OrderRecord, instance: ValueAddedProcessProgress
    ) -> List[ValueAddedProcessProgress]:
        """All instances of the unfinished predecessor VAPs of ``instance``."""
        return [
            predecessor
            for vap_id in sorted(instance.unfulfilled_predecessors)
            for predecessor in record.vap_progress.get(vap_id, [])
        ]

    def ahead_level_of(
        self, record: OrderRecord, instance: ValueAddedProcessProgress
    ) -> int:
        """0 if eligible, else 1 + the highest ahead level of its unfinished predecessors."""
        if instance.state != ValueAddedProcessState.PENDING:
            return 0
        predecessors = self.predecessor_instances(record, instance)
        return 1 + max((p.ahead_level for p in predecessors), default=0)

    def _requestable_ahead(
        self,
        record: OrderRecord,
        depth_n: Optional[int],
        is_anchored: Optional[Callable[[ValueAddedProcessProgress], bool]],
    ) -> List[ValueAddedProcessProgress]:
        """PENDING instances whose unfinished predecessors are all in flight and anchored."""
        if depth_n == 0:
            return []
        anchored = is_anchored or (lambda _: True)
        ahead = []
        for vap_id in sorted(record.vap_progress):
            for instance in record.vap_progress[vap_id]:
                if instance.state != ValueAddedProcessState.PENDING:
                    continue
                predecessors = self.predecessor_instances(record, instance)
                if not predecessors or not all(
                    p.instance_id in record.in_flight and anchored(p)
                    for p in predecessors
                ):
                    continue
                if depth_n is None or self.ahead_level_of(record, instance) <= depth_n:
                    ahead.append(instance)
                    break  # one instance per VAP and cycle
        return ahead

    @staticmethod
    def planned_not_started(record: OrderRecord) -> int:
        """Return the number of instances in flight whose execution has not started."""
        return sum(
            1 for instance in record.in_flight.values() if instance.started_tick is None
        )

    def earliest_start_tick(
        self,
        record: OrderRecord,
        instance: ValueAddedProcessProgress,
        now: int,
        serial: bool = False,
    ) -> int:
        """Window start: now, or the latest expected end of the predecessors (request ahead).

        With ``serial`` (one planned step at a time, T-0355) the window starts after every
        instance in flight of the Order: the main part is at one station at a time.
        """
        others = (
            [p for p in record.in_flight.values() if p is not instance]
            if serial
            else []
        )
        ends = [
            p.expected_end_tick
            for p in [*self.predecessor_instances(record, instance), *others]
            if p.expected_end_tick is not None
        ]
        return max([now, *ends])

    def mark_vap_started(self, negotiation_id: UUID, current_tick: int) -> bool:
        """Record the start of an in-flight instance; False if no instance belongs to the CFP."""
        found = self.find_in_flight(negotiation_id)
        if found is None:
            return False
        found[1].mark_vap_started(current_tick)
        return True

    def withdraw_requested_ahead(
        self, record: OrderRecord, failed: ValueAddedProcessProgress, current_tick: int
    ) -> List[UUID]:
        """Successors requested ahead of a failed instance go back to PENDING.

        :return: negotiation ids of the withdrawn awarded requests (to cancel at the RA)
        """
        cancelled = []
        for instances in record.vap_progress.values():
            for instance in instances:
                if (
                    failed.vap_id not in instance.unfulfilled_predecessors
                    or instance.ahead_level == 0
                ):
                    continue
                if instance.instance_id in record.in_flight:
                    del record.in_flight[instance.instance_id]
                    cancelled.append(instance.connected_negotiation_id)
                    instance.withdraw(current_tick)
                    cancelled.extend(
                        self.withdraw_requested_ahead(record, instance, current_tick)
                    )
        return cancelled

    def end_planning_cycle(
        self,
        order_id: UUID,
        awarded_instance_ids: Iterable[int],
        current_tick: int,
        retry_budget: Optional[int] = None,
        expected_end_ticks: Optional[Dict[int, int]] = None,
        waiting_instance_ids: Optional[set[int]] = None,
    ) -> None:
        """
        Closes the planning cycle: awarded candidates become EXECUTING (in flight), all other REQUESTED
        candidates are postponed back to ELIGIBLE (PENDING if requested ahead), or FAILED once the
        retry budget is used. ``[]`` = nothing awarded.

        :param expected_end_ticks: instance_id -> end of the awarded window
        :param waiting_instance_ids: candidates refused for capacity that becomes free (retry tick
            known, ADR 0029); they wait without using the retry budget

        :raise ValueError: If order_id not found or an awarded id is not a candidate
        """
        record = self._get(order_id)
        awarded = set(awarded_instance_ids)
        candidate_ids = {c.instance_id for c in record.active_candidates}
        if awarded - candidate_ids:
            raise ValueError(
                f"Order {order_id}: instances {sorted(awarded - candidate_ids)} are not active candidates"
            )
        for candidate in record.active_candidates:
            if candidate.instance_id in awarded:
                candidate.mark_vap_executing(current_tick)
                candidate.expected_end_tick = (expected_end_ticks or {}).get(
                    candidate.instance_id
                )
                record.in_flight[candidate.instance_id] = candidate
            elif candidate.state == ValueAddedProcessState.REQUESTED:
                waits = candidate.instance_id in (waiting_instance_ids or ())
                candidate.mark_as_postponed(
                    current_tick, retry_budget, counts=not waits
                )
                self._update_frontier(record, candidate)
        record.active_candidates = []

    @staticmethod
    def _update_frontier(
        record: OrderRecord, instance: ValueAddedProcessProgress
    ) -> None:
        """An instance back to ELIGIBLE makes its VAP a frontier again."""
        if instance.state == ValueAddedProcessState.ELIGIBLE:
            record.frontiers.add(instance.vap_id)

    def set_vap_executing(
        self, order_id: UUID, instance_id: int, current_tick: int
    ) -> None:
        """v1 API: award exactly one candidate (see ``end_planning_cycle``)."""
        self.end_planning_cycle(order_id, [instance_id], current_tick)

    def set_vap_result(
        self,
        order_id: UUID,
        instance_id: int,
        completed: bool,
        current_tick: int,
        retry_budget: Optional[int] = None,
    ) -> None:
        """
        Records the result of an in-flight instance. Success -> COMPLETED + cascade to successors;
        failure -> ELIGIBLE (retry) or FAILED (retry budget exhausted).

        :raise ValueError: If order_id not found or the instance is not in flight
        """
        record = self._get(order_id)
        instance = record.in_flight.pop(instance_id, None)
        if instance is None:
            raise ValueError(
                f"Instance {instance_id} is not in flight for order {order_id}"
            )
        if completed:
            instance.mark_vap_completed(current_tick)
            self._cascade_update_after_completion(record, instance, current_tick)
        else:
            instance.mark_vap_failed(current_tick, retry_budget)
            self._update_frontier(record, instance)

    def remaining_duration_ticks(
        self, order_id: UUID, durations: Dict[str, int], now: int
    ) -> int:
        """Optimal estimate of the remaining order duration (ADR 0029 rule 4, ADR 0045).

        Longest path of the open VAPs, each instance weighted with its duration
        (an executing one until its expected end); transports are not included.
        A path that starts with a VAP without an award starts no earlier than the
        order's next request tick (known waiting after a refusal, ADR 0045).
        O(V + E) over the open VAPs.

        :param durations: VAP name -> estimated process lead time in ticks
        :param now: current tick
        :raise ValueError: If order_id not found
        """
        record = self._get(order_id)
        open_vaps = {
            vap_id: [
                i for i in instances if i.state != ValueAddedProcessState.COMPLETED
            ]
            for vap_id, instances in record.vap_progress.items()
        }
        open_vaps = {vap_id: inst for vap_id, inst in open_vaps.items() if inst}

        def cost(instance: ValueAddedProcessProgress) -> int:
            if (
                instance.state == ValueAddedProcessState.EXECUTING
                and instance.expected_end_tick is not None
            ):
                return max(0, instance.expected_end_tick - now)
            return durations.get(instance.vap_name, 0)

        longest: Dict[int, int] = {}

        def path(vap_id: int) -> int:
            if vap_id not in longest:
                instances = open_vaps[vap_id]
                successors = [s for s in instances[0].successors if s in open_vaps]
                longest[vap_id] = sum(cost(i) for i in instances) + max(
                    (path(s) for s in successors), default=0
                )
            return longest[vap_id]

        # a VAP without an award cannot start before the next request (ADR 0045)
        waiting = max(0, record.next_request_tick - now)

        def start_offset(vap_id: int) -> int:
            awarded = any(
                i.state == ValueAddedProcessState.EXECUTING for i in open_vaps[vap_id]
            )
            return 0 if awarded else waiting

        return max(
            (start_offset(vap_id) + path(vap_id) for vap_id in open_vaps), default=0
        )

    def is_finished(self, order_id: UUID) -> Optional[OrderOutcome]:
        """
        DONE if every instance is COMPLETED, FAILED if an instance FAILED or the VAP graph is deadlocked,
        None while the order is still running. The outcome is stored on the record.

        :raise ValueError: If order_id not found
        """
        record = self._get(order_id)
        if record.outcome is OrderOutcome.FAILED:
            return record.outcome  # failed explicitly (fail) or earlier
        instances = [inst for insts in record.vap_progress.values() for inst in insts]
        if (
            any(inst.state == ValueAddedProcessState.FAILED for inst in instances)
            and not record.in_flight
        ):
            record.outcome = OrderOutcome.FAILED
        elif all(inst.state == ValueAddedProcessState.COMPLETED for inst in instances):
            record.outcome = OrderOutcome.DONE
        elif (
            not record.frontiers
            and not record.in_flight
            and not record.active_candidates
        ):
            try:
                self._check_deadlock(record)
            except RuntimeError as deadlock:
                record.outcome = OrderOutcome.FAILED
                record.failure_reason = record.failure_reason or str(deadlock)
        return record.outcome

    def _cascade_update_after_completion(
        self,
        record: OrderRecord,
        completed_vap_instance: ValueAddedProcessProgress,
        current_tick: int,
    ) -> None:
        """Once all instances of a VAP are COMPLETED: successors may become ELIGIBLE, frontiers are updated."""
        completed_vap_id = completed_vap_instance.vap_id
        if not all(
            inst.state == ValueAddedProcessState.COMPLETED
            for inst in record.vap_progress[completed_vap_id]
        ):
            return
        for successor_vap_id in completed_vap_instance.successors:
            has_newly_eligible = False
            for successor_inst in record.vap_progress.get(successor_vap_id, []):
                successor_inst.unfulfilled_predecessors.discard(completed_vap_id)
                if (
                    not successor_inst.unfulfilled_predecessors
                    and successor_inst.state == ValueAddedProcessState.PENDING
                ):
                    successor_inst.mark_vap_eligible(current_tick)
                    has_newly_eligible = True
            if has_newly_eligible:
                record.frontiers.add(successor_vap_id)
        record.frontiers.discard(completed_vap_id)

    @classmethod
    def _check_deadlock(cls, order_record: OrderRecord) -> None:
        """
        Raises if unfinished VAPs remain but none can become eligible (corrupt PriorityChart or state bug).

        :raise RuntimeError: If deadlock detected with diagnostic information
        """
        blocked_info = {}
        for vap_id, instances in order_record.vap_progress.items():
            if any(
                inst.state != ValueAddedProcessState.COMPLETED for inst in instances
            ):
                blocked_info[vap_id] = {
                    "states": [inst.state.value for inst in instances],
                    "unfulfilled_predecessors": sorted(
                        instances[0].unfulfilled_predecessors
                    )
                    if instances
                    else [],
                }
        if blocked_info and not order_record.frontiers:
            raise RuntimeError(
                f"Deadlock detected in order {order_record.order_id}. "
                f"Remaining unfinished VAPs with no eligible instances: {blocked_info}."
            )

    # +++ Helpers for Debugging / Serializing
    def to_dict(self) -> dict:
        """Serializes all active orders: {order_id: order_record.model_dump(), ...}"""
        return {
            order_id: record.model_dump() for order_id, record in self._records.items()
        }

    def to_json_str(self) -> str:
        """Serializes all active orders to a JSON string."""
        import json

        return json.dumps(self.to_dict(), default=str)
