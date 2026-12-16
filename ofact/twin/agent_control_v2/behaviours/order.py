# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the Order Agent behaviours module (behaviours.md §2).

Block mapping (order_agent.md):

- Blocks 1 + 4 (participant): ``OrderCFPResponder`` + ``OrderProposalReaction``.
  One responder for both: a release CFP from the OPA goes to Block 1, any other
  EntitySupply CFP (from an RA) to Block 4.
- Block 2: no behaviour; ``OrderProposalReaction`` resolves the work order on accept.
- Block 3b (initiator): ``OrderInitiateCFP`` (spawned per request) + ``OrderEvaluateProposals``.
- Blocks 3 + 5: ``OrderWorkOrderExecution`` (cyclic FSM: TRACK -> DECIDE -> REQUEST -> CLOSE).

Decisions are Rule MVPs marked ``-> services/``; they move into services later.
"""

# Imports Part 1: Standard Imports
import math
from datetime import timedelta
from typing import Any, Optional
from uuid import UUID, uuid4

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.agent_context.order import (
    OrderKind,
    OrderOutcome,
    OrderProgress,
    OrderRecord,
    SupportProcess,
    ValueAddedProcessState,
)
from ofact.twin.agent_control_v2.agent_context.shared import ProposalStatus
from ofact.twin.agent_control_v2.behaviours.basic import DigitalTwinFSMBehaviour
from ofact.twin.agent_control_v2.behaviours.initiator import (
    InitiatorEvaluateProposalsBehaviour,
    InitiatorSendCFPBehaviour,
    InitiatorSendCFPStates,
)
from ofact.twin.agent_control_v2.behaviours.participant import (
    ParticipantCFPResponseBehaviour,
    ParticipantProposalResponseBehaviour,
)
from ofact.twin.agent_control_v2.config.agent_config import (
    Anchor,
    OrderAgentConfig,
    Strategy,
    VapSelectionRule,
)
from ofact.twin.agent_control_v2.services.planned_utilization import (
    PlannedUtilization,
)
from ofact.twin.agent_control_v2.services.work_order_resolver import (
    WorkOrderResolutionError,
    WorkOrderResolver,
)
from ofact.twin.agent_control_v2.states.basic import FinalState, LinearState
from ofact.twin.agent_control_v2.services.stock_provider import (
    StockProvider,
    SupplyRefuseReason,
)
from ofact.twin.agent_control_v2.states.common import Idle
from ofact.twin.agent_control_v2.states.initiator import (
    UseStoredCFP,
    bind_negotiation_context,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (
    EntityRequestCFP,
    EntityRequestProposal,
    PriorityChart,
    ProcessExecutionCFP,
    ProcessExecutionProposal,
    Proposal,
    ProposalResponse,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (  # TODO merge additions
    BindingEstimate,
    CompletionReport,
    ExecutionResult,
    build_binding_estimate_message,
    build_cancel_message,
    build_inform_message,
)
from ofact.twin.agent_control_v2.utils.time_provider import TickRequest
from ofact.twin.state_model.entities import NonStationaryResource, StationaryResource

# setup
logging = setup_dual_logger()  # get (or setup) logger

RELEASE_SUBJECT = (
    "release_order"  # subject of the OPA's release CFP (OrderPoolAgent._build_cfp)
)


def _vap_duration_ticks(agent, vap_name: str) -> int:
    """Estimated process lead time of a VAP in ticks, computed once per process name."""
    cache = getattr(agent, "_vap_duration_cache", None)
    if cache is None:
        cache = agent._vap_duration_cache = {}
    if vap_name not in cache:
        try:
            process = StockProvider.active().find_process(vap_name)
            seconds = process.get_estimated_process_lead_time() if process else 0
        except Exception:  # no stock view or no time model: no contribution
            seconds = 0
        cache[vap_name] = _ticks(agent, timedelta(seconds=float(seconds or 0)))
    return cache[vap_name]


def _vap_destination_id(
    agent,
    config: OrderAgentConfig,
    vap_name: str,
    now: int,
    origin_id: Optional[int] = None,
    following: tuple = (),
    planned_location_id: Optional[int] = None,
    order_destination_id: Optional[int] = None,
    main_part_id: Optional[int] = None,
) -> Optional[int]:
    """Destination of a VAP that moves the main part to one of several stations (E-023 F5).

    The Order fixes where the following step runs. In this order (E-025 F19):
    the station the main part is already planned to be at (e.g. the transport went
    there, so the unloading must not choose another one); the destination the Order
    names (intended, not modelled yet — None for now); else, among the possible
    destinations with a free storage place for the main part and from which a
    following VAP can start, the one with the least Planned Utilization (ADR 0037)
    in the utilization horizon; ties keep the TransitionModel order. None if the VAP has at most one stationary destination,
    if it starts at one of them (a process at a station, not a transport), or if no
    stock / utilization view exists.

    Args:
        following: names of the VAPs that follow this one in the Order's chart.
        planned_location_id: where the Order plans its main part to be.
        order_destination_id: the final destination the Order names, if any.
        main_part_id: the main part, to skip destinations whose storage is full.
    """
    try:
        stock = StockProvider.active()
        utilization = PlannedUtilization.active()
    except RuntimeError:
        return None  # agent-only runs
    process = stock.find_process(vap_name)
    if process is None:
        return None
    stations = [
        d
        for d in process.get_possible_destinations()
        if isinstance(d, StationaryResource)
    ]
    if len(stations) < 2 or any(s.identification == origin_id for s in stations):
        return None
    for fixed in (planned_location_id, order_destination_id):
        if fixed is not None and any(s.identification == fixed for s in stations):
            return fixed
    next_processes = [stock.find_process(name) for name in following]
    reachable = [
        s
        for s in stations
        if any(
            any(
                o is s or getattr(o, "situated_in", None) is s
                for o in nxt.get_possible_origins()
            )
            for nxt in next_processes
            if nxt is not None
        )
    ]
    stations = reachable or stations
    main_part = stock.find_part(main_part_id) if main_part_id is not None else None
    if main_part is not None:  # a full storage blocks the step (E-025 F19)
        stations = [
            s for s in stations if _has_free_storage(s, main_part.entity_type)
        ] or stations
    moment = agent.time_provider.get_datetime(now)
    horizon = config.utilization_horizon
    chosen = min(
        enumerate(stations),
        key=lambda item: (utilization.of_resource(item[1], moment, horizon), item[0]),
    )[1]
    return chosen.identification


def _has_free_storage(station, entity_type) -> bool:
    """True if a storage of the station takes the entity type and has a free place.

    A station without storages for the type (e.g. it keeps the part itself) counts as
    free; planned arrivals are not counted.
    """
    get_storages = getattr(station, "get_storages", None)
    if get_storages is None:
        return True
    matching = [
        storage
        for stored_type, storages in get_storages().items()
        if stored_type is not None and entity_type.check_entity_type_match(stored_type)
        for storage in storages
    ]
    if not matching:
        return True
    return any(
        getattr(storage, "capacity", None) is None
        or len(storage.stored_entities or []) < storage.capacity
        for storage in matching
    )


def _order_destination_id(agent) -> Optional[int]:
    """Final destination the Order names for its product (user, 2026-11-23).

    Order / WorkOrder do not model a destination yet (needs an ADR); an Order that
    gets one later is honoured here without further changes.
    """
    destination = getattr(getattr(agent, "order", None), "destination", None)
    return getattr(destination, "identification", None)


def _vap_order(agent, config: OrderAgentConfig, now: int):
    """Ordering of the eligible VAPs by the configured rule (ADR 0037); None keeps the id order."""
    if config.vap_selection_rule is VapSelectionRule.ID:
        return None
    utilization = PlannedUtilization.active()
    stock = StockProvider.active()
    moment = agent.time_provider.get_datetime(now)
    horizon = config.utilization_horizon

    def by_planned_utilization(candidates: list) -> list:
        return sorted(
            candidates,
            key=lambda candidate: utilization.of_process(
                stock.find_process(candidate.vap_name), moment, horizon
            ),
        )

    return by_planned_utilization


def _binding_release_tick(agent, record) -> Optional[int]:
    """Optimal estimate when the order releases its carrier (ADR 0029 rule 4)."""
    if record is None:
        return None
    progress: OrderProgress = agent.order_progress
    now = agent.time_provider.current_tick
    names = {i.vap_name for insts in record.vap_progress.values() for i in insts}
    durations = {name: _vap_duration_ticks(agent, name) for name in names}
    return now + progress.remaining_duration_ticks(record.order_id, durations, now)


def _work_orders(agent) -> dict:
    """WorkOrder per customer order id (ADR 0030)."""
    if getattr(agent, "work_orders", None) is None:
        agent.work_orders = {}
    return agent.work_orders


def _retry_after_ticks(agent) -> dict:
    """Retry ticks per refused CFP id, sent with the refuse (ADR 0029)."""
    if getattr(agent, "retry_after_ticks", None) is None:
        agent.retry_after_ticks = {}
    return agent.retry_after_ticks


def _refusals(agent) -> dict:
    """Refuse reasons per CFP id, read by the participant FSM when it sends a refuse."""
    if getattr(agent, "refusals", None) is None:
        agent.refusals = {}
    return agent.refusals


def _order_agent_config(agent) -> OrderAgentConfig:
    """The agent's ``OrderAgentConfig`` (fast-profile defaults if none is injected)."""
    config = getattr(agent, "config", None)
    return config if isinstance(config, OrderAgentConfig) else OrderAgentConfig()


def _ticks(agent, duration) -> int:
    """Duration in whole ticks of the agent's time provider (rounded up)."""
    return math.ceil(duration / agent.time_provider.tick_duration)


def _main_part_id(agent) -> Optional[int]:
    """Identification of the Order's main part (first product), if known."""
    order = getattr(agent, "order", None)
    products = getattr(order, "products", None) or []
    return products[0].identification if products else None


def _empty_priority_chart() -> PriorityChart:
    return PriorityChart(product_configuration_id="unresolved", vaps={})


MAIN_PART_NOT_IN_STOCK = "no_main_part_in_stock"


def _refusal_reasons(negotiations, negotiation_id) -> list[str]:
    """Refusal reasons of a negotiation, also after it was dropped (T-0148)."""
    try:
        record = negotiations.get_record(negotiation_id)
    except KeyError:
        return negotiations.pop_dropped_refusals(negotiation_id)
    return sorted({str(r) for r in record.refusals.values() if r})


def _complete_order(agent, record: OrderRecord) -> None:
    """Complete the StateModel Order like agent_control (v1): features, product, dates.

    The features of the executed ValueAddedProcesses are completed, the main
    part becomes the product, and ``Order.complete`` sets
    ``delivery_date_actual`` and ``end_time_actual`` to the simulation time.
    """
    order = getattr(agent, "order", None)
    if order is None or record.kind is not OrderKind.CUSTOMER or order.is_finished():
        return
    try:
        provider = StockProvider.active()
    except RuntimeError:
        provider = None  # no stock view (agent-only runs)
    if provider is not None:
        for instances in record.vap_progress.values():
            vap = provider.find_process(instances[0].vap_name) if instances else None
            feature = getattr(vap, "feature", None)
            if feature is not None and feature in order.features_requested:
                order.complete_feature(feature)
        part = provider.find_part(record.main_part_id)
        if part is not None and part not in order.products:
            order.products.append(part)
    order.complete(delivery_date_actual=agent.time_provider.get_datetime())


def _release_main_part(order_id) -> None:
    """Free the main part reserved for a finished order (main part selection)."""
    try:
        StockProvider.active().release_parts(order_id)
    except RuntimeError:
        pass  # no stock view (agent-only runs)


def _is_release(cfp: EntityRequestCFP) -> bool:
    """True if the CFP is an order release from the OPA (Block 1), False for a supply request (Block 4)."""
    return cfp.subject == RELEASE_SUBJECT


# =====================================================================================================================
# Blocks 1 + 4 — participant
# =====================================================================================================================


class OrderCFPResponder(ParticipantCFPResponseBehaviour):
    """Answers EntitySupply CFPs: order releases (Block 1) and supply requests (Block 4)."""

    def __init__(self):
        super().__init__(cfp_type=EntityRequestCFP)

    def eval_cfp_fn(self, cfp: EntityRequestCFP) -> bool | None:
        """Decide whether to answer the CFP.

        :return: True = build a proposal, False = refuse, None = defer (child planning still open).
        """
        if _is_release(cfp):
            return self._evaluate_order_fulfillment(cfp)
        return self._evaluate_entity_supply(cfp)

    def _evaluate_order_fulfillment(self, cfp: EntityRequestCFP) -> bool:
        """Block 1: feasibility of a customer order.

        Strategy from ``OrderAgentConfig.feasibility_strategy``; fast profile: Rule =
        always accept. Dry-run and ML estimates are not implemented yet.

        :raise NotImplementedError: for strategies other than Rule
        """
        strategy = _order_agent_config(self.agent).feasibility_strategy
        if strategy is Strategy.RULE:
            return True
        raise NotImplementedError(f"feasibility strategy {strategy.value}")

    def _evaluate_entity_supply(self, cfp: EntityRequestCFP) -> bool | None:
        """Block 4: can the requested part be supplied in time?

        Part in stock elsewhere -> request its transport (child negotiation) and
        defer; the transport answer decides. Already at the target -> accept.
        Not in stock or no transport process -> refuse (no recursion in the MVP).
        """
        agent = self.agent
        progress: OrderProgress = agent.order_progress
        negotiations = agent.negotiation_progress
        if (
            progress.support_for_supply(cfp.cfp_id) is not None
        ):  # transport requested before
            if negotiations.children_open(cfp.cfp_id):
                return None
            if negotiations.children_covered(cfp.cfp_id):
                return True
            _refusals(agent)[str(cfp.cfp_id)] = SupplyRefuseReason.NO_TRANSPORT
            tick = negotiations.children_retry_after(cfp.cfp_id)
            if tick is not None:  # the transport capacity becomes free (ADR 0029)
                _retry_after_ticks(agent)[str(cfp.cfp_id)] = tick
            return False
        stock = getattr(agent, "stock_provider", None) or StockProvider.active()
        part = stock.find_part(cfp.part_id)
        target = stock.find_resource(cfp.target_location_id)
        record = progress.record_of_main_part(cfp.part_id)
        location = self._planned_location(stock, part, record)
        if part is None or target is None or location is None:
            _refusals(agent)[str(cfp.cfp_id)] = SupplyRefuseReason.NOT_IN_STOCK
            return False
        if location is target:
            return True  # already where it is needed (on its carrier, if any)
        process = stock.transport_process(location, target, part)
        if process is None:
            _refusals(agent)[str(cfp.cfp_id)] = SupplyRefuseReason.NO_TRANSPORT
            return False
        self._request_transport(cfp, process, part, location, target, record)
        return None

    @staticmethod
    def _planned_location(stock, part, record) -> Optional[Any]:
        """Where the part will be: after the order's committed transports, else in stock.

        A main part on a carrier has no stock location of its own; its planned
        location comes from the transports of the order (ADR 0022).
        """
        if part is None:
            return None
        if record is not None and record.main_part_location_id is not None:
            return stock.find_resource(record.main_part_location_id)
        location = stock.location_of(part)
        return location if isinstance(location, StationaryResource) else None

    def _request_transport(
        self, cfp, process, part, location, target, record=None
    ) -> None:
        """Transport of the part as support process, requested from transporting RAs."""
        agent = self.agent
        config = _order_agent_config(agent)
        now = agent.time_provider.current_tick
        need = cfp.preferred_tick if cfp.preferred_tick is not None else -1
        transport_cfp = ProcessExecutionCFP(
            subject=process.name,
            cfp_id=uuid4(),
            sender_id=str(agent.jid),
            deadline_tick=cfp.deadline_tick,
            related_order_id=cfp.related_order_id,
            order_identification=cfp.order_identification,
            predecessor_cfp_chain=[cfp.cfp_id],
            preferred_tick_window=(now, need if need >= now else now + 10**6),
            main_part_id=part.identification,
            origin_id=location.identification,
            destination_id=target.identification,
            time_preference=config.negotiation.time_preference.value,
            commitment=config.negotiation.commitment.value,
            carrier_id=record.carrier_id if record is not None else None,
            keep_on_carrier=cfp.keep_on_carrier,
            binding_release_tick=_binding_release_tick(agent, record),
        )
        # the transport request is linked to the supply request (branch tree)
        agent.negotiation_progress.add_record(
            transport_cfp, is_initiator=True, parent_id=cfp.cfp_id
        )
        agent.order_progress.add_support_process(
            SupportProcess(
                transport_cfp_id=transport_cfp.cfp_id,
                supply_cfp_id=cfp.cfp_id,
                process_name=process.name,
                part_id=part.identification,
                origin_id=location.identification,
                destination_id=target.identification,
            )
        )
        agent.add_behaviour(OrderInitiateCFP(transport_cfp, pre_stored=True))

    def build_proposal_fn(self, cfp: EntityRequestCFP) -> EntityRequestProposal:
        """Release: promise the preferred tick (or now). Supply: promise the end of the transport."""
        now = self.agent.time_provider.current_tick
        delivery_tick = (
            cfp.preferred_tick
            if cfp.preferred_tick is not None and cfp.preferred_tick >= 0
            else now
        )
        progress = self.agent.order_progress
        if not _is_release(cfp) and progress.support_for_supply(cfp.cfp_id) is None:
            delivery_tick = now  # already at the target (e.g. on its carrier there)
        record = progress.record_of_main_part(getattr(cfp, "part_id", None))
        carrier_id = record.carrier_id if record is not None else None
        support = progress.support_for_supply(cfp.cfp_id)
        if support is not None:
            transport = self.agent.negotiation_progress.get_record(
                support.transport_cfp_id
            )
            accepted = [
                ps.proposal for ps in transport.proposals.values() if ps.accepted
            ]
            # the window end is the process end: the part is there (ADR 0024)
            delivery_tick = max(p.proposed_tick_window[1] for p in accepted)
            carrier_offer = next((p for p in accepted if p.carrier_id), None)
            if carrier_offer is not None and record is not None:
                # carrier binding (ADR 0022); its agent gets the estimates (ADR 0029)
                record.carrier_id = carrier_id = carrier_offer.carrier_id
                record.carrier_agent_id = carrier_offer.sender_id
        return EntityRequestProposal(
            proposal_id=uuid4(),
            sender_id=str(self.agent.jid),
            cfp_id=cfp.cfp_id,
            delivery_tick=max(delivery_tick, now),
            duration=cfp.duration,
            carrier_id=carrier_id if getattr(cfp, "keep_on_carrier", False) else None,
        )


class OrderProposalReaction(ParticipantProposalResponseBehaviour):
    """Reacts to award / reject of the OA's own proposals (Blocks 1 + 4)."""

    def __init__(self):
        super().__init__(msg_body_type=ProposalResponse)

    def handle_accepted(self, cfp: EntityRequestCFP, proposal: Proposal) -> None:
        """Release accepted -> Block 2 (work order) -> OrderProgress; supply accepted -> commit branch."""
        if not _is_release(cfp):
            # Block 4 commit: the requesting RA awarded the supply -> its transport is committed
            self.agent.order_progress.commit_support_for_supply(cfp.cfp_id)
            return

        order_id = cfp.related_order_id or cfp.cfp_id
        priority_chart, failure_reason = self._resolve_work_order(cfp)
        self.agent.order_progress.add_record(
            order_id=order_id,
            priority_chart=priority_chart,
            current_tick=self.agent.time_provider.current_tick,
            deadline_tick=cfp.preferred_tick if cfp.preferred_tick is not None else -1,
            kind=OrderKind.CUSTOMER,
            requester_id=cfp.sender_id,  # kept here: the negotiation record is dropped after accept
            request_id=cfp.cfp_id,
        )
        if failure_reason is None:
            work_order = self._work_order_resolver().work_order(self.agent.order)
            _work_orders(self.agent)[order_id] = work_order
            self.agent.order_progress.release_vaps(  # the WorkOrder decides (ADR 0030)
                order_id,
                {v.identification for v in work_order.possible_value_added_processes},
                self.agent.time_provider.current_tick,
            )
            failure_reason = self._select_main_part(order_id, priority_chart)
        if failure_reason is not None:
            self.agent.order_progress.fail(
                order_id, failure_reason
            )  # reported by Block 5
        # wake the own agent in this tick so OrderWorkOrderExecution sees the new record
        self.add_tick_request(
            TickRequest(
                client_id=self.agent.name,
                wake_targets_immediately=[str(self.agent.jid)],
            )
        )

    def _select_main_part(
        self, order_id, priority_chart: PriorityChart
    ) -> Optional[str]:
        """Block 3a main part selection (ADR 0022): order product, else a part from stock.

        :return: None, or the failure reason ``no_main_part_in_stock``
        """
        record = self.agent.order_progress.get_record(order_id)
        record.main_part_id = _main_part_id(self.agent)
        if record.main_part_id is not None:
            return None
        try:
            stock = StockProvider.active()
        except RuntimeError:
            return None  # no stock view (agent-only runs): requests without main part
        entity_types = []
        for node in priority_chart.vaps.values():
            if node.predecessors:
                continue  # entry VAPs only
            process = stock.find_process(node.name)
            entity_type = stock.main_entity_type(process) if process else None
            if entity_type is not None and entity_type not in entity_types:
                entity_types.append(entity_type)
        if not entity_types:
            return None  # the entry VAPs have no main entity (nothing to select)
        part = stock.reserve_part(entity_types[0], owner=order_id)
        if part is None:
            return f"{MAIN_PART_NOT_IN_STOCK}: {entity_types[0].name}"
        record.main_part_id = part.identification
        return None

    def _resolve_work_order(
        self, cfp: EntityRequestCFP
    ) -> tuple[PriorityChart, Optional[str]]:
        """Block 2 Work Order Resolution: Priority Chart from the Order's Feature Pool.

        :return: the Priority Chart and None, or an empty chart and the failure reason
        """
        order = getattr(self.agent, "order", None)
        if order is None:
            return _empty_priority_chart(), "order of the release request is unknown"
        resolver = self._work_order_resolver()
        try:
            return resolver.resolve(order), None
        except WorkOrderResolutionError as error:
            logging.warning(
                f"work order resolution failed for order {order.identification}: {error}",
                extra={"obj_id": self.agent.name},
            )
            return _empty_priority_chart(), str(error)

    def _work_order_resolver(self) -> WorkOrderResolver:
        """The injected resolver, else the active one of the simulation run."""
        return getattr(self.agent, "work_order_resolver", None) or (
            WorkOrderResolver.active()
        )

    def handle_rejected(self, cfp: EntityRequestCFP, proposal: Proposal) -> list:
        """Supply offer rejected -> cancel its transport (release offers need no cleanup)."""
        return self._cancel_supply(cfp.cfp_id, reason="supply_rejected")

    def handle_cancelled(self, cfp_id) -> list:
        """Awarded supply withdrawn by the RA -> cancel its transport."""
        return self._cancel_supply(cfp_id, reason="supply_cancelled")

    def _cancel_supply(self, supply_cfp_id, reason: str) -> list:
        agent = self.agent
        support = agent.order_progress.cancel_support_for_supply(supply_cfp_id)
        if support is None:
            return []
        negotiations = agent.negotiation_progress
        messages = [
            build_cancel_message(participant, child_id, str(agent.jid), reason)
            for child_id, participant in negotiations.awarded_children(supply_cfp_id)
        ]
        for child_id, _ in negotiations.awarded_children(supply_cfp_id):
            negotiations.drop(child_id)
        return messages


# =====================================================================================================================
# Block 3b — initiator
# =====================================================================================================================


class OrderInitiateCFP(InitiatorSendCFPBehaviour):
    """Sends one ProcessExecution CFP to candidate RAs (VAP requests, transport requests).

    :param pre_stored: the negotiation record exists already (e.g. linked to a supply request).
    """

    def __init__(self, cfp: ProcessExecutionCFP, pre_stored: bool = False):
        super().__init__(cfp)
        if pre_stored:
            self.add_state(
                InitiatorSendCFPStates.STORE.value,
                UseStoredCFP(next_state=InitiatorSendCFPStates.LOOKUP.value, cfp=cfp),
                initial=True,
            )
        bind_negotiation_context(self)  # parallel send FSMs keep their own CFP


class OrderEvaluateProposals(InitiatorEvaluateProposalsBehaviour):
    """Rates ProcessExecution proposals; the best one is accepted by the FSM."""

    def __init__(self):
        super().__init__(body_cls=ProcessExecutionProposal)

    def evaluate_proposals_fn(
        self, cfp: ProcessExecutionCFP, proposal_statuses: list[ProposalStatus]
    ) -> None:
        """Rule MVP: earliest proposed start wins (-> services/ OfferEvaluator, Rule / ML).

        Rating: best = 1, all others = -1 (rejected).
        """
        if not proposal_statuses:
            return
        for ps in proposal_statuses:
            ps.rating = -1
        best = min(
            proposal_statuses, key=lambda ps: ps.proposal.proposed_tick_window[0]
        )
        best.rating = 1


# =====================================================================================================================
# Blocks 3 + 5 — work order execution (new)
# =====================================================================================================================

_IDLE, _TRACK, _DECIDE, _REQUEST, _CLOSE, _FINAL = (
    "IDLE",
    "TRACK",
    "DECIDE",
    "REQUEST",
    "CLOSE",
    "FINAL",
)


def _awarded_participant(negotiations, negotiation_id: UUID) -> Optional[str]:
    """JID of the participant whose proposal was accepted, or None."""
    try:
        record = negotiations.get_record(negotiation_id)
    except KeyError:
        return None
    return next(
        (sender for sender, status in record.proposals.items() if status.accepted),
        None,
    )


def _awarded_end_tick(negotiations, negotiation_id: UUID) -> Optional[int]:
    """Process end of the accepted proposal (its window end, ADR 0024), or None."""
    participant = _awarded_participant(negotiations, negotiation_id)
    if participant is None:
        return None
    proposal = negotiations.get_record(negotiation_id).proposals[participant].proposal
    window = getattr(proposal, "proposed_tick_window", None)
    return window[1] if window else None


def _vap_origin_id(record, vap_name: str, main_entity_id) -> Optional[int]:
    """The known location of the main entity, if the VAP may start there (ADR 0032).

    Planned location after committed transports, else where the main entity is
    in stock; None if unknown or not a possible origin of the VAP.
    """
    try:
        stock = StockProvider.active()
    except RuntimeError:
        return None  # no stock view (agent-only runs)
    process = stock.find_process(vap_name)
    if process is None:
        return None
    if record.main_part_location_id is not None:
        location = stock.find_resource(record.main_part_location_id)
    else:
        main_entity = stock.find_part(main_entity_id)
        location = stock.location_of(main_entity) if main_entity is not None else None
    if location is None or not any(
        allowed is location or getattr(allowed, "situated_in", None) is location
        for allowed in process.get_possible_origins()
    ):
        return None
    return location.identification


def _complete_in_work_order(agent, record, instance, execution_ids) -> None:
    """Complete the finished VAP in the WorkOrder and release what it makes possible.

    ADR 0030: the WorkOrder decides the sequence (alternatives per predecessor
    tuple) and completes the Feature with the actual ProcessExecutions.
    """
    work_order = _work_orders(agent).get(record.order_id)
    if work_order is None:
        return  # supply records and runs without WorkOrder keep the chart sequence
    stock = StockProvider.active()
    vap = stock.find_process(instance.vap_name)
    executions = [
        execution
        for execution in map(stock.find_process_execution, execution_ids)
        if execution is not None and execution.process is vap
    ]
    if vap is None or not executions:
        logging.warning(
            f"{instance.vap_name}: no actual process execution reported, "
            "WorkOrder not completed",
            extra={"obj_id": agent.name},
        )
        return
    work_order.complete_value_added_process(vap, executions)
    last = max(executions, key=lambda execution: execution.executed_end_time)
    if last.destination is not None:  # the route follows the execution (ADR 0032)
        record.main_part_location_id = last.destination.identification
    if (  # the chain left the carrier: the Order no longer follows it (ADR 0034)
        record.carrier_id is not None
        and last.origin is not None
        and last.origin.identification == record.carrier_id
        and (
            last.destination is None
            or last.destination.identification != record.carrier_id
        )
    ):
        record.carrier_id = None
    agent.order_progress.release_vaps(
        record.order_id,
        {v.identification for v in work_order.possible_value_added_processes},
        agent.time_provider.current_tick,
    )


async def _on_cycle_end(
    state, record, refused: bool, config, now: int, retry_ticks: dict, add_tick_request
) -> None:
    """End of a planning cycle: a refused one sleeps until capacity can be free
    (ADR 0029); either way the plan changed, so a carrier's agent gets the new
    release estimate (ADR 0045).

    Args:
        state: the FSM state of the OrderAgent (sends the estimate).
        record: the OrderRecord whose planning cycle ended.
        refused: True if at least one candidate of the cycle was not awarded.
        config: the OrderAgentConfig (``retry_shift``).
        now: current tick.
        retry_ticks: instance id -> retry tick named by the refusals.
        add_tick_request: registers the wake-up of the OrderAgent.
    """
    if refused:
        record.next_request_tick = max(
            now + max(_ticks(state.agent, config.retry_shift), 1),
            min(retry_ticks.values(), default=0),
        )
        add_tick_request(
            TickRequest(
                client_id=state.agent.name,
                wake_self_at_tick=record.next_request_tick,
            )
        )
    await _send_binding_estimate(state, record)


async def _send_binding_estimate(state, record) -> None:
    """After a finished process execution or a planning cycle (ADR 0045): tell the
    carrier's agent the new estimate."""
    if record.carrier_id is None or record.carrier_agent_id is None:
        return
    estimate = BindingEstimate(
        order_id=record.order_id,
        carrier_id=record.carrier_id,
        release_tick=_binding_release_tick(state.agent, record),
        sender_id=str(state.agent.jid),
    )
    await state.send(build_binding_estimate_message(record.carrier_agent_id, estimate))


async def _withdraw(state: LinearState, negotiation_ids: list, reason: str) -> None:
    """Send a cancel for every awarded request and forget its negotiation."""
    agent = state.agent
    negotiations = agent.negotiation_progress
    for negotiation_id in negotiation_ids:
        participant = _awarded_participant(negotiations, negotiation_id)
        if participant is None:
            continue
        await state.send(
            build_cancel_message(participant, negotiation_id, str(agent.jid), reason)
        )
        negotiations.drop(negotiation_id)


class _TrackState(LinearState):
    """TRACK: consume ExecutionResults (STARTED / FINISHED / FAILED) -> OrderProgress.

    STARTED anchors the request of the next VAP; FAILED retries within the
    retry budget (else the order fails with the reason) and withdraws the
    successors requested ahead of the failed VAP.
    """

    async def run(self):
        progress: OrderProgress = self.agent.order_progress
        retry_budget = self.agent.config.retry_budget
        now = self.agent.time_provider.current_tick
        while (msg := await self.receive(timeout=0)) is not None:
            result = ExecutionResult.model_validate_json(msg.body)
            if result.kind == "STARTED":
                progress.mark_vap_started(result.cfp_id, result.actual_start_tick)
                continue  # a support process start needs no reaction
            found = progress.find_in_flight(result.cfp_id)
            if found is None and progress.find_support_process(result.cfp_id):
                progress.set_support_result(
                    result.cfp_id, result.success
                )  # e.g. transport
                continue
            if found is None:
                logging.warning(
                    f"ExecutionResult for unknown or not executing cfp {result.cfp_id} ignored",
                    extra={"obj_id": self.agent.name},
                )
                continue
            record, instance = found
            progress.set_vap_result(
                record.order_id, instance.instance_id, result.success, now, retry_budget
            )
            if result.success:
                _complete_in_work_order(
                    self.agent, record, instance, result.actual_process_execution_ids
                )
                await _send_binding_estimate(self, record)
                continue
            if instance.state == ValueAddedProcessState.FAILED:
                record.failure_reason = (
                    f"{instance.vap_name}: {result.reason or 'execution failed'}"
                )
            withdrawn = progress.withdraw_requested_ahead(record, instance, now)
            await _withdraw(self, withdrawn, reason="predecessor_failed")
        self._goto_next()


class _DecideState(LinearState):
    """DECIDE: once every candidate of a cycle is decided, awarded ones go in flight.

    Refused (or unanswered) candidates go back to ELIGIBLE and are requested again
    after ``retry_shift`` with a later window, or FAILED once the retry budget is used.
    An award requested ahead whose predecessor failed meanwhile is withdrawn.
    """

    def __init__(self, next_state: str, add_tick_request_fn):
        super().__init__(next_state=next_state)
        self._add_tick_request = add_tick_request_fn

    async def run(self):
        progress: OrderProgress = self.agent.order_progress
        negotiations = self.agent.negotiation_progress
        config = _order_agent_config(self.agent)
        now = self.agent.time_provider.current_tick
        for record in progress.iter_records():
            if not record.active_candidates:
                continue
            awarded, still_open, reasons, retry_ticks = [], False, {}, {}
            for candidate in record.active_candidates:
                tick = negotiations.retry_after_of(candidate.connected_negotiation_id)
                if tick is not None:  # capacity that becomes free (ADR 0029)
                    retry_ticks[candidate.instance_id] = tick
                try:
                    negotiation = negotiations.get_record(
                        candidate.connected_negotiation_id
                    )
                except KeyError:  # negotiation dropped: no acceptable offer
                    reasons[candidate.instance_id] = _refusal_reasons(
                        negotiations, candidate.connected_negotiation_id
                    )
                    continue
                if negotiation.has_accepted_proposal():
                    awarded.append(candidate)
                else:
                    still_open = True
                reasons[candidate.instance_id] = _refusal_reasons(
                    negotiations, candidate.connected_negotiation_id
                )
            if still_open:
                continue
            refused = len(awarded) < len(record.active_candidates)
            progress.end_planning_cycle(
                record.order_id,
                [c.instance_id for c in awarded],
                now,
                retry_budget=config.retry_budget,
                expected_end_ticks={
                    c.instance_id: _awarded_end_tick(
                        negotiations, c.connected_negotiation_id
                    )
                    for c in awarded
                },
                waiting_instance_ids={
                    i for i in retry_ticks if i not in {c.instance_id for c in awarded}
                },
            )
            self._record_failure_reason(record, reasons)
            for candidate in awarded:
                _follow_main_part(
                    record,
                    candidate.vap_name,
                    _requested_destination_id(negotiations, candidate),
                )
                _follow_carrier(record, negotiations, candidate)
            await self._withdraw_void_awards(record, awarded, now)
            self._wake_at_anchor(record, awarded, config)
            await _on_cycle_end(
                self, record, refused, config, now, retry_ticks, self._add_tick_request
            )
        self._goto_next()

    @staticmethod
    def _record_failure_reason(record, reasons: dict) -> None:
        """An instance that failed because its retry budget is used: keep why (refusals)."""
        if record.failure_reason is not None:
            return
        for instances in record.vap_progress.values():
            for instance in instances:
                if (
                    instance.state == ValueAddedProcessState.FAILED
                    and instance.instance_id in reasons
                ):
                    why = ", ".join(reasons[instance.instance_id]) or "no offer"
                    record.failure_reason = f"{instance.vap_name}: {why}"
                    return

    async def _withdraw_void_awards(self, record, awarded, now: int) -> None:
        """An award requested ahead is void if a predecessor is no longer in flight."""
        progress: OrderProgress = self.agent.order_progress
        void = [
            c
            for c in awarded
            if c.ahead_level
            and not all(
                p.instance_id in record.in_flight
                for p in progress.predecessor_instances(record, c)
            )
        ]
        for candidate in void:
            negotiation_id = candidate.connected_negotiation_id
            del record.in_flight[candidate.instance_id]
            candidate.withdraw(now)
            await _withdraw(self, [negotiation_id], reason="predecessor_failed")

    def _wake_at_anchor(self, record, awarded, config: OrderAgentConfig) -> None:
        """Anchor "expected end - lead time": wake when the successor may be requested."""
        timing = config.request_timing
        if timing.anchor is not Anchor.END_MINUS_LEAD_TIME:
            return
        lead = _ticks(self.agent, timing.lead_time) if timing.lead_time else 0
        for candidate in awarded:
            if candidate.expected_end_tick is not None:
                self._add_tick_request(
                    TickRequest(
                        client_id=self.agent.name,
                        wake_self_at_tick=max(candidate.expected_end_tick - lead, 0),
                    )
                )


def _follow_carrier(record, negotiations, candidate) -> None:
    """An awarded VAP that binds a carrier names it: the Order follows it (ADR 0034)."""
    try:
        negotiation = negotiations.get_record(candidate.connected_negotiation_id)
    except KeyError:
        return
    offered = next(
        (
            status.proposal.carrier_id
            for status in negotiation.proposals.values()
            if status.accepted and getattr(status.proposal, "carrier_id", None)
        ),
        None,
    )
    if offered is not None and record.carrier_id is None:
        record.carrier_id = offered


def _binds_carrier(record, vap_name: str) -> bool:
    """True if the VAP ends on a carrier the Order needs throughout its chain (ADR 0034).

    The VAP ends on a moving resource (possible destination); every following
    VAP needs that Entity Type in a Resource Group until a VAP starts from it
    again (possible origin) or the chain ends.
    """
    try:
        stock = StockProvider.active()
    except RuntimeError:
        return False  # no stock view (agent-only runs)
    process = stock.find_process(vap_name)
    if process is None:
        return False
    carrier_types = {
        d.entity_type
        for d in process.get_possible_destinations()
        if isinstance(d, NonStationaryResource)
    }
    if not carrier_types:
        return False

    def needs_carrier(other) -> bool:
        return any(
            entity_type in carrier_types
            for group in other.get_resource_model().resource_groups
            for entity_type in group.resources
        )

    def starts_from_carrier(other) -> bool:
        return any(
            isinstance(o, NonStationaryResource) and o.entity_type in carrier_types
            for o in other.get_possible_origins()
        )

    successors = {
        vap_id: (instances[0].vap_name, instances[0].successors)
        for vap_id, instances in record.vap_progress.items()
        if instances
    }
    queue = [s for name, succ in successors.values() if name == vap_name for s in succ]
    seen = set()
    while queue:
        vap_id = queue.pop()
        if vap_id in seen or vap_id not in successors:
            continue
        seen.add(vap_id)
        name, next_ids = successors[vap_id]
        following = stock.find_process(name)
        if following is None or not needs_carrier(following):
            return False  # a gap: the Order does not need the carrier throughout
        if not starts_from_carrier(following):
            queue.extend(next_ids)
    return True


def _following_vap_names(record, candidate) -> tuple:
    """Names of the VAPs that directly follow ``candidate`` in the Order's chart."""
    names = {
        instances[0].vap_name
        for vap_id, instances in record.vap_progress.items()
        if instances and vap_id in getattr(candidate, "successors", set())
    }
    return tuple(sorted(names))


def _requested_destination_id(negotiations, candidate) -> Optional[int]:
    """Destination the Order named in the CFP of an awarded VAP, if any."""
    try:
        negotiation = negotiations.get_record(candidate.connected_negotiation_id)
    except KeyError:
        return None
    return getattr(negotiation.cfp, "destination_id", None)


def _follow_main_part(
    record, vap_name: str, destination_id: Optional[int] = None
) -> None:
    """An awarded VAP that ends at one stationary resource moves the planned
    location of the main part there (e.g. unloading into the warehouse); with
    several stationary destinations, the one the Order named (E-023 F5)."""
    if record.main_part_id is None:
        return
    try:
        process = StockProvider.active().find_process(vap_name)
    except RuntimeError:
        return  # no stock view (agent-only runs)
    if process is None:
        return
    destinations = [
        d
        for d in process.get_possible_destinations()
        if isinstance(d, StationaryResource)
    ]
    if len(destinations) == 1:
        record.main_part_location_id = destinations[0].identification
    elif destination_id is not None and any(
        d.identification == destination_id for d in destinations
    ):
        record.main_part_location_id = destination_id


def _anchor_reached(agent, config: OrderAgentConfig, now: int):
    """Predicate: has the anchor event of an in-flight VAP occurred (request timing)?"""
    timing = config.request_timing
    lead = _ticks(agent, timing.lead_time) if timing.lead_time else 0

    def reached(instance) -> bool:
        if timing.anchor is Anchor.COMMIT:
            return True  # in flight = awarded
        if timing.anchor is Anchor.START:
            return instance.started_tick is not None
        end = instance.expected_end_tick
        return end is not None and now >= end - lead

    return reached


class _RequestState(LinearState):
    """REQUEST: request the next VAPs per request timing (order_agent.md, Block 3b).

    Eligible VAPs are requested at once; with depth N > 0 a successor is requested
    ahead once each instance of its unfinished predecessors reached the anchor
    (commit / start / expected end - lead time), at most N VAPs ahead (None = all).
    Its window starts at the latest expected end of those predecessors.
    """

    async def run(self):
        progress: OrderProgress = self.agent.order_progress
        config = _order_agent_config(self.agent)
        now = self.agent.time_provider.current_tick
        reply_ticks = max(_ticks(self.agent, config.negotiation.reply_deadline), 1)
        anchored = _anchor_reached(self.agent, config, now)
        for record in progress.iter_records():
            if record.active_candidates:
                continue  # planning cycle still open
            if now < record.next_request_tick:
                continue  # refused before: wait for the later window
            candidates = progress.get_possible_vaps(
                record.order_id,
                limit=config.parallelism,
                depth_n=config.request_timing.depth_n,
                is_anchored=anchored,
                order_candidates=_vap_order(self.agent, config, now),
            )
            if not candidates:
                continue  # nothing eligible right now (in flight or finished -> CLOSE)
            mapping: dict[int, UUID] = {}
            main_part_id = (
                record.main_part_id
                if record.main_part_id is not None
                else _main_part_id(self.agent)
            )
            for candidate in candidates:
                start = progress.earliest_start_tick(
                    record, candidate, now, serial=config.parallelism == 1
                )
                cfp = ProcessExecutionCFP(
                    subject=candidate.vap_name,
                    cfp_id=uuid4(),
                    sender_id=str(self.agent.jid),
                    deadline_tick=now + reply_ticks,
                    related_order_id=record.order_id,
                    order_identification=getattr(
                        self.agent.order, "identification", None
                    ),
                    preferred_tick_window=(
                        start,
                        record.deadline_tick
                        if record.deadline_tick >= start
                        else start + 10**6,
                    ),
                    main_part_id=main_part_id,
                    origin_id=(
                        origin_id := _vap_origin_id(
                            record, candidate.vap_name, main_part_id
                        )
                    ),
                    destination_id=_vap_destination_id(
                        self.agent,
                        config,
                        candidate.vap_name,
                        now,
                        origin_id,
                        _following_vap_names(record, candidate),
                        record.main_part_location_id,
                        _order_destination_id(self.agent),
                        main_part_id,
                    ),
                    carrier_id=record.carrier_id,
                    keep_on_carrier=record.carrier_id is None
                    and _binds_carrier(record, candidate.vap_name),
                    time_preference=config.negotiation.time_preference.value,
                    commitment=config.negotiation.commitment.value,
                    binding_release_tick=_binding_release_tick(self.agent, record),
                )
                mapping[candidate.instance_id] = cfp.cfp_id
                self.agent.add_behaviour(OrderInitiateCFP(cfp))
            progress.mark_vaps_requested(record.order_id, mapping, now)
        self._goto_next()


class _CloseState(LinearState):
    """CLOSE (Block 5): report finished orders to their requester and drop them."""

    def __init__(self, next_state: str, add_tick_request_fn):
        super().__init__(next_state=next_state)
        self._add_tick_request = add_tick_request_fn

    async def run(self):
        progress: OrderProgress = self.agent.order_progress
        now = self.agent.time_provider.current_tick
        for record in progress.iter_records():
            outcome = progress.is_finished(record.order_id)
            if outcome is None:
                continue
            self.agent.completed = True  # frees the WIP slot (ACTIVE_ORDER_AGENTS)
            if outcome is OrderOutcome.DONE:
                _complete_order(self.agent, record)
            elif record.parent_order_id is None:  # the customer order is deferred
                self.agent.deferred_reason = record.failure_reason or "failed"
            await self._report(record, outcome, now)
            _release_main_part(record.order_id)
            progress.drop_record(record.order_id)
        self._goto_next()

    async def _report(
        self, record: OrderRecord, outcome: OrderOutcome, now: int
    ) -> None:
        if record.requester_id is None:
            logging.warning(
                f"order {record.order_id} finished ({outcome.value}) without requester; no report sent",
                extra={"obj_id": self.agent.name},
            )
            return
        requester = record.requester_id
        report = CompletionReport(
            request_id=record.request_id or record.order_id,
            order_id=record.order_id,
            sender_id=str(self.agent.jid),
            outcome="DONE" if outcome is OrderOutcome.DONE else "FAILED",
            finished_tick=now,
            reason=record.failure_reason,
        )
        await self.send(build_inform_message(requester, report))
        self._add_tick_request(
            TickRequest(client_id=self.agent.name, wake_targets_immediately=[requester])
        )


class OrderWorkOrderExecution(DigitalTwinFSMBehaviour):
    """Cyclic FSM for Blocks 3 + 5: TRACK -> DECIDE -> REQUEST -> CLOSE -> IDLE.

    Add with ``TemplateStore().INFORM_RESULT_PLAN`` so only ExecutionResults reach TRACK.
    """

    def __init__(self):
        super().__init__()
        self.add_state(
            _IDLE,
            Idle(
                primary_state=_TRACK,
                secondary_state=_FINAL,
                get_next_tick_request_fn=self.restart_tick_request_collection,
            ),
            initial=True,
        )
        self.add_state(_TRACK, _TrackState(next_state=_DECIDE))
        self.add_state(
            _DECIDE,
            _DecideState(
                next_state=_REQUEST, add_tick_request_fn=self.add_tick_request
            ),
        )
        self.add_state(_REQUEST, _RequestState(next_state=_CLOSE))
        self.add_state(
            _CLOSE,
            _CloseState(next_state=_IDLE, add_tick_request_fn=self.add_tick_request),
        )
        self.add_state(_FINAL, FinalState())
        for source, target in [
            (_IDLE, _TRACK),
            (_IDLE, _FINAL),
            (_TRACK, _DECIDE),
            (_DECIDE, _REQUEST),
            (_REQUEST, _CLOSE),
            (_CLOSE, _IDLE),
        ]:
            self.add_transition(source, target)
