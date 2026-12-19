# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the Resource Agent behaviours module (behaviours.md §2).

Block mapping (resource_agent.md):

- Blocks 1, 2, 4 (participant): ``ResourceCFPResponder`` (capability -> time window ->
  part demand -> offer) + ``ResourceProposalReaction`` (commit on award).
- Block 3 (initiator): ``ResourceInitiateCFP`` (spawned per missing entity) +
  ``ResourceEvaluateProposals``.
- Block 5: ``ResourceExecutionBehaviour`` (cyclic FSM: DISPATCH -> REPORT).

Decisions are Rule MVPs marked ``-> services/``; they move into services later.
"""

# Imports Part 1: Standard Imports
from dataclasses import dataclass, replace
from typing import Any, Optional
from uuid import UUID, uuid4

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.agent_context.resource import (
    BranchState,
    ScheduledProcessExecutionState,
    LocalSchedule,
    SupplyBranch,
    TimeWindow,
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
    AllocationMode,
    EntityGroup,
)
from ofact.twin.agent_control_v2.states.basic import FinalState, LinearState
from ofact.twin.agent_control_v2.states.common import Idle
from ofact.twin.agent_control_v2.states.initiator import (
    DirectAddressing,
    UseStoredCFP,
    bind_negotiation_context,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (
    EntityRequestCFP,
    EntityRequestProposal,
    ProcessExecutionCFP,
    ProcessExecutionProposal,
    Proposal,
    ProposalResponse,
    RequestedItem,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (  # TODO merge additions
    ExecutionResult,
    build_cancel_message,
    build_inform_message,
)
from ofact.twin.agent_control_v2.config.agent_config import TimePreference
from ofact.twin.agent_control_v2.services.availability_check import (
    AvailabilityResult,
    check_availability,
    effective_settings,
)
from ofact.twin.agent_control_v2.services.process_organisation import (
    ProcessCapability,
    RefuseReason,
    location_of,
)
from ofact.twin.agent_control_v2.services.execution_planning import (
    plan_process_executions_of_commitment,
    single_process_locations,
    with_step_durations,
)
from ofact.twin.agent_control_v2.utils.time_provider import TickRequest
from ofact.twin.agent_control_v2.utils.transport_chain import (
    TransportChain,
    derive_transport_chain,
    find_access,
)
from ofact.twin.state_model.entities import NonStationaryResource, StationaryResource

# setup
logging = setup_dual_logger()


# =====================================================================================================================
# Blocks 1, 2, 4 — participant
# =====================================================================================================================


def carrier_of(resource):
    """The resource if it can carry a main part (a moving resource), else None."""
    return resource if isinstance(resource, NonStationaryResource) else None


def _requested_items(needs: list, capability: ProcessCapability) -> list[RequestedItem]:
    """Items of one supply request: bound parts one by one, free units merged per type."""
    items: list[RequestedItem] = []
    free: dict = {}
    for need in needs:
        type_id = getattr(need.entity_type, "identification", None)
        if need.part is None:
            if type_id in free:
                free[type_id].amount += 1
                continue
            free[type_id] = RequestedItem(entity_type_id=type_id)
            items.append(free[type_id])
            continue
        items.append(
            RequestedItem(
                entity_type_id=type_id,
                part_id=need.part.identification,
                keep_on_carrier=capability.carrier_type is not None,
            )
        )
    return items


@dataclass(frozen=True, slots=True)
class _Option:
    """Blocks 1 + 2 result of one own resource for a request (T-0123)."""

    resource: Any
    capability: Optional[ProcessCapability] = None
    chain: Optional[TransportChain] = None
    locations: Optional[tuple] = None
    result: Optional[AvailabilityResult] = None
    refuse_reason: Optional[RefuseReason] = None


class ResourceCFPResponder(ParticipantCFPResponseBehaviour):
    """Answers ProcessExecution CFPs from OAs."""

    def __init__(self):
        super().__init__(cfp_type=ProcessExecutionCFP)

    def eval_cfp_fn(self, cfp: ProcessExecutionCFP) -> bool | None:
        """Blocks 1 + 2 (+ 3): can and will this resource execute the process in the requested window?

        :return: True = offer, False = refuse (reason in ``agent.refusals``),
            None = defer (branch parked until its entity requests are decided).
        """
        cfp_id = str(cfp.cfp_id)
        branch = self.agent.supply_branches.get(cfp_id)
        if branch is not None:
            return self._resume_branch(cfp, branch)
        # Blocks 1 + 2 per own resource; the earliest feasible window wins (T-0123)
        candidates = self.agent.candidate_resources(
            cfp.subject, getattr(cfp, "carrier_id", None)
        )
        # the main part is at the named origin: another resource of the pool would
        # need a transport the order did not request (E-023 F5)
        origin = self.agent.find_resource(getattr(cfp, "origin_id", None))
        if origin is not None and origin in candidates:
            candidates = [origin]
        elif (
            isinstance(origin, StationaryResource)
            and candidates
            and all(isinstance(c, StationaryResource) for c in candidates)
        ):
            # the main part already is at another station that can do the process:
            # this agent's station would split the Order across stations (E-025 F28)
            self.agent.refusals[cfp_id] = RefuseReason.NO_LOCATION
            return False
        if self._other_station_named(cfp, candidates):
            # the Order chose another station for this station process (E-025 F28)
            self.agent.refusals[cfp_id] = RefuseReason.NO_LOCATION
            return False
        options = [self._evaluate(cfp, resource) for resource in candidates]
        feasible = [option for option in options if option.result is not None]
        if not feasible:
            reasons = [o.refuse_reason for o in options] or [RefuseReason.NOT_CAPABLE]
            self.agent.refusals[cfp_id] = next(
                (r for r in reasons if r is not RefuseReason.NOT_CAPABLE), reasons[0]
            )
            self._note_retry_after(cfp_id, self._retry_after_tick(options))
            return False  # TODO counter-offer with the earliest feasible slot (resource_agent.md Block 2)
        option = self._choose(cfp, feasible)
        resource, capability, result = option.resource, option.capability, option.result
        self.agent.cfp_resources[cfp_id] = resource
        if option.chain is not None:
            self.agent.transport_chains[cfp_id] = option.chain
            self.agent.chain_locations[cfp_id] = option.locations
        elif carrier_of(resource) is not None:
            # a carrier's single process moves its planned location too (ADR 0034)
            locations = self._single_process_locations(cfp, capability, resource)
            if locations is not None and locations[1] is not None:
                self.agent.chain_locations[cfp_id] = locations
        self.agent.offer_windows[cfp_id] = result.window
        if getattr(cfp, "keep_on_carrier", False):
            # carrier binding starts with the offer, so no other order gets the carrier
            self.agent.bind_carrier(
                cfp.related_order_id,
                provisional_cfp=cfp_id,
                carrier=resource,
                release_tick=getattr(cfp, "binding_release_tick", None),
            )
        if result.supply_needs:
            # Block 3 — Entity Request: park the branch, request the entities from the order's OA
            self.agent.supply_branches[cfp_id] = SupplyBranch(needs=result.supply_needs)
            self._request_supply(cfp, result, capability)
            return None
        return True

    def _evaluate(self, cfp: ProcessExecutionCFP, resource) -> "_Option":
        """Blocks 1 + 2 for one own resource, without side effects on the agent."""
        # Block 1 — Process Organisation: capability (Resource Group), duration, part demand
        planned = self._capability_for(cfp, resource)
        if planned is None:
            return _Option(resource, refuse_reason=RefuseReason.NOT_CAPABLE)
        capability, chain, locations = planned
        if (
            chain is None
            and self._single_process_locations(cfp, capability, resource) is None
        ):
            return _Option(resource, refuse_reason=RefuseReason.NO_LOCATION)
        if self.agent.is_bound_to_other_order(cfp.related_order_id, resource):
            return _Option(resource, refuse_reason=RefuseReason.CARRIER_BOUND)
        if self._needs_unbookable_resource(capability, cfp):
            return _Option(resource, refuse_reason=RefuseReason.NOT_CAPABLE)
        # Block 2 — Availability Check (configuration: time preference, commitment, allocation)
        result = self._check(cfp, capability, resource=resource)
        if result.refuse_reason is not None:
            return _Option(resource, refuse_reason=result.refuse_reason)
        return _Option(resource, capability, chain, locations, result)

    def _single_process_locations(self, cfp, capability, resource):
        """Origin / destination of a single process request (ADR 0032), None if none fits."""
        agent = self.agent
        return single_process_locations(
            capability.process,
            resource if resource is not None else capability.resource,
            origin=agent.find_resource(cfp.origin_id),
            destination=agent.find_resource(cfp.destination_id),
            main_entity=agent.find_part(cfp.main_part_id),
            carrier=agent.find_resource(getattr(cfp, "carrier_id", None)),
        )

    def _retry_after_tick(self, options: list) -> Optional[int]:
        """Earliest tick a capacity refusal can turn into an offer (ADR 0029).

        ``no_slot``: earliest end of a booking of the refused resource;
        ``carrier_bound``: the later of the bound carrier's last booking end
        and the order's estimate of the release. Other refusals give no tick.
        """
        now = self.agent.time_provider.current_tick
        ticks = []
        for option in options:
            schedule = self.agent.schedule_of(option.resource)
            if option.refuse_reason is RefuseReason.NO_SLOT:
                tick = schedule.earliest_planned_end_after(now)
            elif option.refuse_reason is RefuseReason.CARRIER_BOUND:
                ends = (
                    schedule.last_planned_end(),
                    self.agent.binding_release_tick(option.resource),
                    now + 1,
                )
                tick = max(t for t in ends if t is not None)
            else:
                continue
            if tick is not None:
                ticks.append(max(tick, now + 1))
        return min(ticks, default=None)

    def _note_retry_after(self, cfp_id: str, tick: Optional[int]) -> None:
        """Remember the retry tick the refusal of ``cfp_id`` carries."""
        if tick is not None:
            self.agent.retry_after_ticks[cfp_id] = tick

    def _choose(self, cfp: ProcessExecutionCFP, feasible: list) -> "_Option":
        """Choose the option for the request (ADR 0027, amends ADR 0023 rule 2).

        Order: the resource holding the main part, then the earliest window
        (latest with ``alap``), then fewer supply needs, then resource order.
        """
        preference, _ = effective_settings(
            self.agent.config, cfp.time_preference, cfp.commitment
        )
        sign = -1 if preference is TimePreference.ALAP else 1
        part = self.agent.find_part(cfp.main_part_id)
        return min(
            feasible,
            key=lambda o: (
                not (part is not None and part.check_situated_in(o.resource)),
                sign * o.result.window.start,
                len(o.result.supply_needs),
            ),
        )

    def _needs_unbookable_resource(
        self, capability: ProcessCapability, cfp: Optional[ProcessExecutionCFP] = None
    ) -> bool:
        """A further moving resource of another agent with allocation mode ``pre-planned``.

        Booking it needs a ResourceRequest (not built); with ``dispatched`` the
        simulation execution assigns it at start (ADR 0022). The carrier comes
        from the carrier binding and is not concerned: identified by a SUPPORT
        node or, for the Order's bound carrier, by its Entity Type (ADR 0034).
        """
        agent = self.agent
        bound = agent.find_resource(getattr(cfp, "carrier_id", None)) if cfp else None
        bound_type = getattr(bound, "entity_type", None)
        group = capability.resource_group
        if group is None or agent.state_model is None:
            return False
        mode = agent.config.allocation_mode.get(EntityGroup.FURTHER_RESOURCES)
        if mode is AllocationMode.DISPATCHED:
            return False
        main_ids = {id(t) for t in group.main_resources}
        own_types = [r.entity_type for r in agent.resources]
        for entity_type in group.resources:
            if (
                id(entity_type) in main_ids
                or (
                    capability.carrier_type is not None
                    and capability.carrier_type.check_entity_type_match(entity_type)
                )
                or (
                    bound_type is not None
                    and bound_type.check_entity_type_match(entity_type)
                )
            ):
                continue
            if any(t.check_entity_type_match(entity_type) for t in own_types):
                continue
            if agent.has_moving_resources_of(entity_type):
                logging.warning(
                    f"{capability.process.name}: further resource {entity_type.name} is "
                    "pre-planned but owned by another agent (ResourceRequests not "
                    "built); configure it as dispatched",
                    extra={"obj_id": agent.name},
                )
                return True
        return False

    def _chosen(self, cfp: ProcessExecutionCFP):
        """Resource chosen for the request (None: not chosen yet -> the first resource)."""
        return self.agent.cfp_resources.get(str(cfp.cfp_id))

    def _on_own_carrier(self, cfp: ProcessExecutionCFP, resource=None) -> bool:
        """The request names the carrier: the order's binding vouches for the part."""
        carrier = carrier_of(resource) if resource is not None else self.agent.carrier
        return carrier is not None and cfp.carrier_id == carrier.identification

    def _part_on_carrier(self, cfp: ProcessExecutionCFP, resource=None) -> bool:
        """True if the main part is already on the carrier."""
        carrier = carrier_of(resource) if resource is not None else self.agent.carrier
        part = self.agent.find_part(cfp.main_part_id)
        return carrier is not None and part is not None and location_of(part) is carrier

    def _capability_for(self, cfp: ProcessExecutionCFP, resource=None):
        """Block 1 result for the request on ``resource``; a transport books its whole chain.

        With a carrier (ADR 0022): access first if the carrier is elsewhere, no
        pick up if the part is on it, no drop off with ``keep_on_carrier``.

        Returns:
            (capability, chain, (carrier location, destination)) or None; chain
            and locations are None for a single process. A chain already chosen
            for the request is reused.
        """
        agent = self.agent
        capabilities = agent.capabilities_of(resource)
        capability = capabilities.get(cfp.subject)
        if capability is None:
            return None
        cfp_id = str(cfp.cfp_id)
        chain = agent.transport_chains.get(cfp_id)
        if chain is not None:
            return (
                replace(capability, duration_ticks=chain.duration_ticks),
                chain,
                agent.chain_locations.get(cfp_id),
            )
        if self._is_carrier_process(capability, resource):
            return self._carrier_process_capability(cfp, capability, resource)
        if cfp.origin_id is None or cfp.destination_id is None:
            if self._is_carrier_pick_up(capability, resource):
                return self._pick_up_capability(cfp, capability, resource)
            return capability, None, None
        carrier_location = agent.carrier_location(resource)
        origin = agent.find_resource(cfp.origin_id)
        destination = agent.find_resource(cfp.destination_id)
        chain = derive_transport_chain(
            capabilities.values(),
            capability,
            origin,
            destination,
            [resource] if resource is not None else agent.resources,
            part_on_carrier=self._part_on_carrier(cfp, resource),
            keep_on_carrier=getattr(cfp, "keep_on_carrier", False),
            carrier_location=carrier_location,
            part_type=getattr(agent.find_part(cfp.main_part_id), "entity_type", None),
        )
        if chain is None:
            return None  # the transport process does not connect origin and destination
        chain = with_step_durations(  # distance and approach per step (T-0128)
            chain,
            origin,
            destination,
            capability.resource,
            carrier_location,
            agent.time_provider.tick_duration,
        )
        return (
            replace(capability, duration_ticks=chain.duration_ticks),
            chain,
            (carrier_location, destination),
        )

    def _is_carrier_process(self, capability: ProcessCapability, resource=None) -> bool:
        """A process whose main resource is the carrier and that moves the
        main part off it (t_shirt: main part unloading, ADR 0022)."""
        carrier = carrier_of(resource) if resource is not None else self.agent.carrier
        return (
            carrier is not None and carrier in capability.process.get_possible_origins()
        )

    def _is_carrier_pick_up(self, capability: ProcessCapability, resource=None) -> bool:
        """A process that puts a part onto the carrier at a station (e.g. loading)."""
        carrier = carrier_of(resource) if resource is not None else self.agent.carrier
        process = capability.process
        return (
            carrier is not None
            and carrier in process.get_possible_destinations()
            and carrier not in process.get_possible_origins()
        )

    def _pick_up_capability(
        self, cfp: ProcessExecutionCFP, capability: ProcessCapability, resource=None
    ):
        """Move the empty carrier to the station first, then the pick up (T-0330).

        Without a known carrier location, at the station already or without an
        access process, the pick up stays a single process.
        """
        agent = self.agent
        single = capability, None, None
        locations = self._single_process_locations(cfp, capability, resource)
        if locations is None or not isinstance(locations[0], StationaryResource):
            return single
        station, carrier = locations
        location = agent.carrier_location(resource)
        if location is None or location is station:
            return single
        access = find_access(
            agent.capabilities_of(resource).values(),
            location,
            station,
            [resource] if resource is not None else agent.resources,
        )
        if access is None:
            return single
        chain = with_step_durations(  # distance per step (T-0128)
            TransportChain(steps=(access, capability), kinds=("access", "pick_up")),
            station,
            carrier,
            capability.resource,
            location,
            agent.time_provider.tick_duration,
        )
        # the carrier ends at the station; the submission takes it as origin
        return (
            replace(capability, duration_ticks=chain.duration_ticks),
            chain,
            (location, station),
        )

    def _carrier_process_capability(
        self, cfp: ProcessExecutionCFP, capability: ProcessCapability, resource=None
    ):
        """Move the carrier (with the part) to the process location first, then the process."""
        agent = self.agent
        destinations = [
            d
            for d in capability.process.get_possible_destinations()
            if isinstance(d, StationaryResource)
        ]
        if not destinations:
            return None
        # the destination the Order fixed wins, else the first one (E-025 F19)
        requested = agent.find_resource(getattr(cfp, "destination_id", None))
        destination = requested if requested in destinations else destinations[0]
        location = agent.carrier_location(resource)
        steps, kinds = [capability], ["process"]
        if location is not None and location is not destination:
            main_type = (
                capability.main_part_demand.entity_type
                if capability.main_part_demand is not None
                else None
            )
            move = next(
                (
                    c
                    for c in agent.capabilities_of(resource).values()
                    if c is not capability
                    and location in c.process.get_possible_origins()
                    and destination in c.process.get_possible_destinations()
                    and c.main_part_demand is not None
                    and main_type is not None
                    and main_type.check_entity_type_match(
                        c.main_part_demand.entity_type
                    )
                ),
                None,
            )
            if move is None:
                return None
            steps, kinds = [move, capability], ["transport", "process"]
        chain = with_step_durations(  # distance per step (T-0128)
            TransportChain(steps=tuple(steps), kinds=tuple(kinds)),
            location,
            destination,
            capability.resource,
            location,
            agent.time_provider.tick_duration,
        )
        return (
            replace(capability, duration_ticks=chain.duration_ticks),
            chain,
            (location, destination),
        )

    def _request_supply(
        self,
        cfp: ProcessExecutionCFP,
        result: AvailabilityResult,
        capability: ProcessCapability,
    ) -> None:
        """Block 3: one EntityRequest per VAP request with all missing parts (ADR 0064).

        The needs are grouped by the resource they are needed at; equal entity types
        without a bound part are merged into one item with an amount. The entity is
        needed at the latest start of the process inside the requested window; the
        resource re-plans from the promised delivery (all or nothing).
        """
        # the window's latest end minus the duration (half-open, ADR 0024)
        latest_start = cfp.preferred_tick_window[1] - capability.duration_ticks
        by_location: dict = {}
        for need in result.supply_needs:
            by_location.setdefault(need.location.identification, []).append(need)
        for needs in by_location.values():
            location = needs[0].location
            supply_cfp = EntityRequestCFP(
                subject="supply_"
                + "+".join(dict.fromkeys(n.entity_type.name for n in needs)),
                cfp_id=uuid4(),
                sender_id=str(self.agent.jid),
                deadline_tick=cfp.deadline_tick,
                related_order_id=cfp.related_order_id,
                order_identification=cfp.order_identification,
                predecessor_cfp_chain=[cfp.cfp_id],
                items=_requested_items(needs, capability),
                target_location=location.name,
                destination_ids=[location.identification],
                due_tick=max(latest_start, result.window.start),  # latest delivery
                consumed=True,
            )
            # the sub-request is linked to the parked request (branch tree)
            self.agent.negotiation_progress.add_record(
                supply_cfp, is_initiator=True, parent_id=cfp.cfp_id
            )
            self.agent.add_behaviour(
                ResourceInitiateCFP(supply_cfp, receivers=[cfp.sender_id])
            )

    def _resume_branch(
        self, cfp: ProcessExecutionCFP, branch: SupplyBranch
    ) -> bool | None:
        """Parked branch: wait, refuse (no supplier) or resume after the promised delivery."""
        cfp_id = str(cfp.cfp_id)
        negotiations = self.agent.negotiation_progress
        if negotiations.children_open(cfp.cfp_id):
            return None
        if not negotiations.children_covered(cfp.cfp_id):
            branch.state = BranchState.NOT_COVERED
            self.agent.refusals[cfp_id] = RefuseReason.NO_SUPPLY
            self._note_retry_after(
                cfp_id, negotiations.children_retry_after(cfp.cfp_id)
            )
            return False
        branch.state = BranchState.COVERED
        accepted = [
            ps.proposal
            for child_id in negotiations.get_record(cfp.cfp_id).child_ids
            for ps in negotiations.get_record(child_id).proposals.values()
            if ps.accepted
        ]
        branch.supply_tick = max(p.delivery_tick for p in accepted)
        branch.carrier_id = next(
            (p.carrier_id for p in accepted if getattr(p, "carrier_id", None)), None
        )
        earliest, latest = cfp.preferred_tick_window
        resource = self._chosen(cfp)
        result = self._check(
            cfp,
            self._capability_for(cfp, resource)[0],
            requested_window=(max(earliest, branch.supply_tick), latest),
            supplied=True,
            resource=resource,
        )
        if result.refuse_reason is not None:
            self.agent.refusals[cfp_id] = result.refuse_reason
            return False
        self.agent.offer_windows[cfp_id] = result.window
        return True

    def _check(
        self,
        cfp: ProcessExecutionCFP,
        capability: ProcessCapability,
        requested_window: Optional[tuple[int, int]] = None,
        supplied: bool = False,
        resource=None,
    ) -> AvailabilityResult:
        """Block 2 on ``resource`` (None: the first resource); ``supplied``: the
        entities are on their way, only the schedule is checked."""
        agent = self.agent
        carrier = carrier_of(resource) if resource is not None else agent.carrier
        return check_availability(
            capability,
            requested_window or cfp.preferred_tick_window,
            agent.schedule_of(resource),
            agent.config,
            now=agent.time_provider.current_tick,
            own_resources=agent.resources,
            main_part=None
            if supplied or self._on_own_carrier(cfp, resource)
            else agent.find_part(cfp.main_part_id),
            origin=carrier
            if self._part_on_carrier(cfp, resource)
            else agent.find_resource(cfp.origin_id),
            stock=None if supplied else agent.stock_count,
            time_preference=cfp.time_preference,
            commitment=cfp.commitment,
        )

    def build_proposal_fn(self, cfp: ProcessExecutionCFP) -> ProcessExecutionProposal:
        """Block 4: offer the earliest free window and hold it provisionally (RESERVED until valid_until)."""
        resource = self._chosen(cfp)
        state: LocalSchedule = self.agent.schedule_of(resource)
        scheduled_pe = state.find_process_execution_by_cfp(str(cfp.cfp_id))
        if scheduled_pe is None:  # first build for this CFP: reserve
            window = self.agent.offer_windows.pop(str(cfp.cfp_id), None)
            if window is None:
                planned = self._capability_for(cfp, resource)
                window = (
                    self._check(cfp, planned[0], resource=resource).window
                    if planned is not None
                    else None
                )
            if window is None:
                raise RuntimeError(
                    f"no window left for cfp {cfp.cfp_id} between evaluation and offer"
                )
            hold_ticks = int(self.agent.config.reservation_hold_time.total_seconds())
            valid_until = self.agent.time_provider.current_tick + hold_ticks
            try:
                scheduled_pe = state.reserve_time_window(
                    str(cfp.cfp_id), window, valid_until, requester_id=cfp.sender_id
                )
            except ValueError:
                # another request of the same pass reserved the window: check again
                earliest, latest = cfp.preferred_tick_window
                branch = self.agent.supply_branches.get(str(cfp.cfp_id))
                if branch is not None and branch.supply_tick is not None:
                    earliest = max(earliest, branch.supply_tick)
                window = self._check(
                    cfp,
                    self._capability_for(cfp, resource)[0],
                    requested_window=(earliest, latest),
                    supplied=True,
                    resource=resource,
                ).window
                if window is None:
                    raise RuntimeError(
                        f"no window left for cfp {cfp.cfp_id} after a parallel reservation"
                    ) from None
                scheduled_pe = state.reserve_time_window(
                    str(cfp.cfp_id), window, valid_until, requester_id=cfp.sender_id
                )
        proposed = (scheduled_pe.plan_start, scheduled_pe.plan_end)
        carrier = carrier_of(resource) if resource is not None else self.agent.carrier
        return ProcessExecutionProposal(
            proposal_id=uuid4(),
            sender_id=str(self.agent.jid),
            cfp_id=cfp.cfp_id,
            proposed_tick_window=proposed,
            carrier_id=carrier.identification
            if carrier is not None and getattr(cfp, "keep_on_carrier", False)
            else None,
        )

    def _other_station_named(self, cfp, candidates) -> bool:
        """True if the CFP names another station where the process itself can run.

        A process at a station starts and ends there; when the Order fixed the station
        (destination among the process's possible origins), only that station offers.
        """
        destination = self.agent.find_resource(getattr(cfp, "destination_id", None))
        if not isinstance(destination, StationaryResource) or destination in candidates:
            return False
        if not candidates or not all(
            isinstance(c, StationaryResource) for c in candidates
        ):
            return False
        capability = self.agent.capabilities_of(candidates[0]).get(cfp.subject)
        if capability is None:
            return False
        return destination in capability.process.get_possible_origins()


class ResourceProposalReaction(ParticipantProposalResponseBehaviour):
    """Block 4: commit on award (book the window)."""

    def __init__(self):
        super().__init__(msg_body_type=ProposalResponse)

    def handle_accepted(self, cfp: ProcessExecutionCFP, proposal: Proposal) -> None:
        """Commit the reservation (RESERVED -> PENDING); confirming sub-requests is done by the FSM."""
        state: LocalSchedule = self.agent.schedule_for(str(cfp.cfp_id))
        try:
            state.commit_process_execution(str(cfp.cfp_id), requester_id=cfp.sender_id)
        except ValueError:
            # reservation expired before the award: try to book the offered window directly
            start, end = proposal.proposed_tick_window
            try:
                state.book_time_window(
                    str(cfp.cfp_id),
                    TimeWindow(start=start, end=end),
                    requester_id=cfp.sender_id,
                )
            except ValueError as error:
                logging.error(
                    f"commit failed for cfp {cfp.cfp_id}: {error}",
                    extra={
                        "obj_id": self.agent.name,
                        "behav_id": self.get("behavior_id"),
                    },
                )
                return
        if getattr(cfp, "keep_on_carrier", False):
            self.agent.bind_carrier(  # ADR 0022
                cfp.related_order_id,
                carrier=self._chosen_resource(cfp.cfp_id),
                release_tick=getattr(cfp, "binding_release_tick", None),
            )
        # Block 5: hand the plan-PE(s) to the simulation execution right away; it
        # starts them at the planned start (or earlier after their predecessors)
        if hasattr(self.agent.change_handler, "submit"):
            _submit_commitment(self.agent, cfp)

    def _chosen_resource(self, cfp_id):
        return self.agent.cfp_resources.get(str(cfp_id))

    def handle_rejected(self, cfp: ProcessExecutionCFP, proposal: Proposal) -> list:
        """Block 4: the OA chose another offer -> release the reservation, cancel sub-requests."""
        return self._discard(cfp.cfp_id, reason="rejected")

    def handle_cancelled(self, cfp_id) -> list:
        """Block 4: the OA withdrew the awarded request -> free the booking, cancel sub-requests."""
        return self._discard(cfp_id, reason="cancelled")

    def _discard(self, cfp_id, reason: str) -> list:
        """Free the local schedule and cancel every awarded sub-request (downward)."""
        agent = self.agent
        agent.release_provisional_binding(str(cfp_id))
        agent.withdraw_plan_process_executions(str(cfp_id))
        agent.schedule_for(str(cfp_id)).cancel_process_execution(str(cfp_id))
        agent.cfp_resources.pop(str(cfp_id), None)
        agent.transport_chains.pop(str(cfp_id), None)
        agent.chain_locations.pop(str(cfp_id), None)
        agent.supply_branches.pop(str(cfp_id), None)
        agent.offer_windows.pop(str(cfp_id), None)
        negotiations = agent.negotiation_progress
        messages = []
        for child_id, participant in negotiations.awarded_children(cfp_id):
            messages.append(
                build_cancel_message(participant, child_id, str(agent.jid), reason)
            )
            negotiations.drop(child_id)
        return messages


# =====================================================================================================================
# Block 3 — initiator
# =====================================================================================================================


class ResourceInitiateCFP(InitiatorSendCFPBehaviour):
    """Sends one EntityRequest for a missing entity (spawned by ResourceCFPResponder, Block 3).

    The negotiation record is created by the responder (linked to the parked
    request), so STORE only picks it up; with ``receivers`` the CFP is addressed
    directly (per_order: the order's OA) instead of a DF search.
    """

    def __init__(self, cfp: EntityRequestCFP, receivers: Optional[list[str]] = None):
        super().__init__(cfp)
        self.add_state(
            InitiatorSendCFPStates.STORE.value,
            UseStoredCFP(next_state=InitiatorSendCFPStates.LOOKUP.value, cfp=cfp),
            initial=True,
        )
        if receivers is not None:
            self.add_state(
                InitiatorSendCFPStates.LOOKUP.value,
                DirectAddressing(
                    next_state=InitiatorSendCFPStates.SEND.value, receivers=receivers
                ),
            )
        bind_negotiation_context(self)  # parallel send FSMs keep their own CFP


class ResourceEvaluateProposals(InitiatorEvaluateProposalsBehaviour):
    """Rates supply offers from OAs."""

    def __init__(self):
        super().__init__(body_cls=EntityRequestProposal)

    def evaluate_proposals_fn(
        self, cfp: EntityRequestCFP, proposal_statuses: list[ProposalStatus]
    ) -> None:
        """Rule MVP: earliest delivery that meets the need wins; late offers are rejected.

        -> services/ OfferEvaluator (supply rating incl. price, Rule / ML).
        """
        if not proposal_statuses:
            return
        need = cfp.due_tick if cfp.due_tick is not None else -1
        for ps in proposal_statuses:
            ps.rating = -1
        in_time = [
            ps
            for ps in proposal_statuses
            if need < 0 or ps.proposal.delivery_tick <= need
        ]
        if in_time:
            min(in_time, key=lambda ps: ps.proposal.delivery_tick).rating = 1


# =====================================================================================================================
# Block 5 — execution (new)
# =====================================================================================================================

_IDLE, _DISPATCH, _REPORT, _FINAL = "IDLE", "DISPATCH", "REPORT", "FINAL"


class _DispatchState(LinearState):
    """DISPATCH: release expired reservations; without a simulation execution, start due
    bookings and finish them after their planned duration (agent-only runs).

    With a ``ChangeHandlerSimulationV2`` the bookings were submitted at commit and the
    simulation execution reports start / finish / failure (``ExecutionFeedback``).
    """

    async def run(self):
        now = self.agent.time_provider.current_tick
        for state in self.agent.local_schedules.values():
            for expired in state.release_expired(now):  # never awarded: free it
                self.agent.release_provisional_binding(expired.cfp_id)
        if hasattr(self.agent.change_handler, "submit"):
            self._goto_next()
            return
        for state in self.agent.local_schedules.values():
            self._run_without_simulation(state, now)
        self._goto_next()

    def _run_without_simulation(self, state: LocalSchedule, now: int) -> None:
        for scheduled_pe in state.get_due_process_executions(now):
            # TODO hand the plan-PE to the environment: change_handler.act(ProcessExecutionAction(...));
            #  the EnvInterface callbacks then call set_job_executing / set_execution_result.
            state.set_process_execution_executing(scheduled_pe.id, now)
        if (
            self.agent.change_handler is None
        ):  # agent-only run (tests): finish after the planned duration
            for scheduled_pe in state.get_process_executions_by_state(
                ScheduledProcessExecutionState.EXECUTING
            ):
                actual_end = scheduled_pe.actual_start + scheduled_pe.duration_planned
                if actual_end <= now:
                    state.set_execution_result(
                        scheduled_pe.id, actual_end, success=True
                    )


class _ReportState(LinearState):
    """REPORT: send an ExecutionResult per finished scheduled process execution and plan the next wake-up."""

    def __init__(self, next_state: str, add_tick_request_fn):
        super().__init__(next_state=next_state)
        self._add_tick_request = add_tick_request_fn

    async def run(self):
        now = self.agent.time_provider.current_tick
        wake_targets: list[str] = []
        for notice in self.agent.pop_start_notices():  # STARTED (simulation execution)
            await self.send(build_inform_message(notice.requester, notice.result))
            wake_targets.append(notice.requester)
        done = [
            scheduled_pe
            for state in self.agent.local_schedules.values()
            for scheduled_pe in state.pop_done_process_executions()
        ]
        for scheduled_pe in done:
            self.agent.cfp_resources.pop(scheduled_pe.cfp_id, None)
            requester = scheduled_pe.requester_id
            if requester is None:
                logging.warning(
                    f"scheduled process execution {scheduled_pe.id} done but its requester is unknown",
                    extra={"obj_id": self.agent.name},
                )
                continue
            result = ExecutionResult(
                cfp_id=UUID(scheduled_pe.cfp_id),
                sender_id=str(self.agent.jid),
                success=bool(scheduled_pe.successful),
                actual_start_tick=scheduled_pe.actual_start,
                actual_end_tick=scheduled_pe.actual_end,
                kind="FINISHED" if scheduled_pe.successful else "FAILED",
                reason=self.agent.failure_reasons.pop(scheduled_pe.cfp_id, None),
                actual_process_execution_ids=scheduled_pe.actual_process_execution_ids,
            )
            await self.send(build_inform_message(requester, result))
            wake_targets.append(requester)

        self._add_tick_request(
            TickRequest(
                client_id=self.agent.name,
                wake_self_at_tick=self._next_event_tick(now),
                wake_targets_immediately=wake_targets,
            )
        )
        self._goto_next()

    def _next_event_tick(self, now: int) -> int:
        """Next scheduled process execution start or (agent-only run) expected scheduled process execution end; -1 = passive."""
        ticks = []
        for state in self.agent.local_schedules.values():
            ticks += self._event_ticks(state, now)
        return max(min(ticks), now + 1) if ticks else -1

    def _event_ticks(self, state: LocalSchedule, now: int) -> list[int]:
        # with a simulation execution a start already past (e.g. delayed by a repair)
        # needs no wake: its start notice wakes the agent, not every following tick
        simulated = hasattr(self.agent.change_handler, "submit")
        ticks = [
            scheduled_pe.plan_start
            for scheduled_pe in state.get_process_executions_by_state(
                ScheduledProcessExecutionState.PENDING
            )
            if not simulated or scheduled_pe.plan_start > now
        ]
        ticks += [
            scheduled_pe.valid_until + 1
            for scheduled_pe in state.get_process_executions_by_state(
                ScheduledProcessExecutionState.RESERVED
            )
            if scheduled_pe.valid_until is not None
        ]
        if self.agent.change_handler is None:
            ticks += [
                scheduled_pe.actual_start + scheduled_pe.duration_planned
                for scheduled_pe in state.get_process_executions_by_state(
                    ScheduledProcessExecutionState.EXECUTING
                )
            ]
        return ticks


class ResourceExecutionBehaviour(DigitalTwinFSMBehaviour):
    """Cyclic FSM for Block 5: DISPATCH -> REPORT -> IDLE."""

    def __init__(self):
        super().__init__()
        self.add_state(
            _IDLE,
            Idle(
                primary_state=_DISPATCH,
                secondary_state=_FINAL,
                get_next_tick_request_fn=self.restart_tick_request_collection,
            ),
            initial=True,
        )
        self.add_state(_DISPATCH, _DispatchState(next_state=_REPORT))
        self.add_state(
            _REPORT,
            _ReportState(next_state=_IDLE, add_tick_request_fn=self.add_tick_request),
        )
        self.add_state(_FINAL, FinalState())
        for source, target in [
            (_IDLE, _DISPATCH),
            (_IDLE, _FINAL),
            (_DISPATCH, _REPORT),
            (_REPORT, _IDLE),
        ]:
            self.add_transition(source, target)


def _submit_commitment(agent, cfp) -> None:
    """Block 5: plan the ProcessExecutions of a committed request and submit them.

    Gathers the inputs from the agent and its context, plans with the service and
    hands the result to the agent's bookkeeping.
    """
    cfp_id = str(cfp.cfp_id)
    resource = agent.cfp_resources.get(cfp_id)
    booking = agent.schedule_of(resource).find_process_execution_by_cfp(cfp_id)
    capability = agent.capabilities_of(resource).get(cfp.subject)
    if booking is None or capability is None:
        return
    carrier_location, chain_end = agent.chain_locations.get(cfp_id, (None, None))
    branch = agent.supply_branches.get(cfp_id)
    order_carrier = agent.find_resource(getattr(cfp, "carrier_id", None))
    plan = plan_process_executions_of_commitment(
        capability,
        agent.transport_chains.get(cfp_id),
        booking,
        resource=resource,
        origin=agent.find_resource(cfp.origin_id),
        destination=agent.find_resource(cfp.destination_id),
        carrier_location=carrier_location,
        chain_end=chain_end,
        branch_carrier=agent.find_resource(branch.carrier_id) if branch else None,
        order_carrier=order_carrier,
        main_part=agent.find_part(cfp.main_part_id),
        order=agent.find_order(getattr(cfp, "order_identification", None)),
        time=agent.time_provider,
        bound_order_id=agent.bound_order_of(
            resource if resource is not None else agent.carrier
        ),
        related_order_id=cfp.related_order_id,
    )
    agent.register_and_submit(plan, booking, cfp_id, resource)
