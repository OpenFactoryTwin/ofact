# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the Resource Agent module.

A ResourceAgent asks: "Which task should I schedule on resource R at time T?"
It represents a functional unit on the shop floor (station, AGV, warehouse,
worker) and owns its local schedule (resource_agent.md, Blocks 1-5).

Assembly, transport and warehouse agents are instances of this class with
different config and capabilities, not subclasses (agents.md D2).

Usage example::

    agent = ResourceAgent(
        "assembly1_agent",
        config=ResourceAgentConfig(),
        possible_processes=["assemble_Handle_bar_42"],
    )
    await agent.setup()
"""

# Imports Part 1: Standard Imports
import warnings
from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Any, Optional
from uuid import UUID

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.agent_context.resource import (
    LocalSchedule,
    ScheduledProcessExecutionState,
)
from ofact.twin.agent_control_v2.agents.basic import DigitalTwinAgent
from ofact.twin.agent_control_v2.behaviours.resource import (
    ResourceCFPResponder,
    ResourceEvaluateProposals,
    ResourceExecutionBehaviour,
    ResourceProposalReaction,
)
from ofact.twin.agent_control_v2.config.agent_config import ResourceAgentConfig
from ofact.twin.agent_control_v2.agent_context.resource import TimeWindow
from ofact.twin.agent_control_v2.services.execution_planning import (
    build_plan_process_executions,
    single_process_locations,
)
from ofact.twin.agent_control_v2.utils.messaging_models import ExecutionResult
from ofact.twin.agent_control_v2.utils.transport_chain import (
    TransportChain,
    moves_carrier,
)
from ofact.twin.state_model.entities import (
    NonStationaryResource,
    StationaryResource,
    Storage,
)
from ofact.twin.agent_control_v2.agent_context.resource import SupplyBranch
from ofact.twin.agent_control_v2.services.process_organisation import (
    ProcessCapability,
    RefuseReason,
    location_of,
    derive_process_capabilities,
)
from ofact.twin.agent_control_v2.utils.contact_provider import (
    Capability,
    CapabilityType,
)

# setup
logger = setup_dual_logger()  # get (or setup) logger


def _parks(storage: Storage, carrier: Any) -> bool:
    """True if the storage is a place of its own for the carrier (e.g. a loading station).

    Such a storage is where the carrier stands before its first drive; the access
    drive starts there (T-0312). Storages on a resource (``situated_in``) are not.
    """
    allowed = getattr(storage, "allowed_entity_type", None)
    entity_type = getattr(carrier, "entity_type", None)
    if getattr(storage, "situated_in", None) is not None or allowed is None:
        return False
    return entity_type is not None and entity_type.check_entity_type_match(allowed)


@dataclass(frozen=True, slots=True)
class _SubmittedStep:
    """One submitted plan-PE of a booking (a single process or a transport chain step)."""

    booking_id: Any
    cfp_id: str
    requester: Optional[str]
    index: int
    count: int
    plan_pes: list
    ends_binding: bool = False  # finish ends the carrier binding (ADR 0022)
    resource: Optional[Any] = None  # resource of the booking (T-0123)


@dataclass(frozen=True, slots=True)
class _StartNotice:
    """A STARTED execution result waiting to be sent to the requester."""

    requester: str
    result: Any


class ResourceAgent(DigitalTwinAgent):
    """Plans its own schedule and requests missing entities from OrderAgents.

    :param name: agent name.
    :param config: RA config; defaults to ``ResourceAgentConfig()``.
    :param resources: State Model resources managed by this agent (resource group).
    :param possible_processes: names of further processes offered at the DF
        (legacy starter input; executable are only processes in ``processes``).
    :param processes: candidate processes of the State Model; the agent derives
        once which of them its resources can perform (Block 1, Process Organisation).
    :param state_model: State Model for part lookups (main part location, Block 2).
    """

    def __init__(
        self,
        name: str,
        config: Optional[ResourceAgentConfig] = None,
        resources: Optional[list[Any]] = None,
        possible_processes: Optional[list[str]] = None,
        processes: Optional[list[Any]] = None,
        state_model: Optional[Any] = None,
        **kwargs,
    ):
        super().__init__(name, config=config or ResourceAgentConfig(), **kwargs)
        self.resources: list[Any] = resources or []
        self.possible_processes: list[str] = possible_processes or []
        self.state_model = state_model
        processes = list(processes or [])
        # resource pool (T-0123): one local schedule and capability set per resource
        self.local_schedules: dict[Any, LocalSchedule] = {
            _key(resource): LocalSchedule(connected_agent_id=f"{self.name}/{i}")
            for i, resource in enumerate(self.resources)
        } or {None: LocalSchedule(connected_agent_id=self.name)}
        self.capabilities_by_resource: dict[Any, dict[str, ProcessCapability]] = {
            _key(resource): derive_process_capabilities(
                [resource],
                processes,
                self.time_provider.tick_duration,
                self.config.allocation_mode,
            )
            for resource in self.resources
        }
        # union for the DF (the first resource able to perform a process wins)
        self.process_capabilities: dict[str, ProcessCapability] = {}
        for capabilities in self.capabilities_by_resource.values():
            for process_name, capability in capabilities.items():
                self.process_capabilities.setdefault(process_name, capability)
        self.cfp_resources: dict[str, Any] = {}  # cfp id -> chosen resource
        # carrier binding per carrier: resource key -> [bound order, provisional cfp]
        self._bindings: dict[Any, list] = {}
        # carrier key -> optimal estimate of the binding's release (ADR 0029)
        self._binding_release_ticks: dict[Any, int] = {}
        # cfp id -> supply needs (Block 3), refuse reason, window checked in Block 2
        self.supply_branches: dict[str, SupplyBranch] = {}
        self.refusals: dict[str, RefuseReason] = {}
        self.retry_after_ticks: dict[str, int] = {}  # cfp id -> retry tick (ADR 0029)
        self.offer_windows: dict[str, TimeWindow] = {}
        self.transport_chains: dict[str, TransportChain] = {}  # cfp id -> booked chain
        # carrier (ADR 0022): cfp id -> (carrier location before, destination after)
        self.chain_locations: dict[str, tuple[Any, Any]] = {}
        # carrier key -> destination of its last finished step (E-018 Q13)
        self._last_destinations: dict[Any, Any] = {}
        # Block 5: submitted plan-PEs (id) -> step, STARTED notices, failure reasons
        self._submitted: dict[int, _SubmittedStep] = {}
        self._start_notices: list[_StartNotice] = []
        self.failure_reasons: dict[str, str] = {}  # cfp id -> reason
        self._parts_by_id: Optional[dict[int, Any]] = None
        self._resources_by_id: Optional[dict[int, Any]] = None
        self._orders_by_id: Optional[dict[int, Any]] = None

    def find_part(self, identification: Optional[int]) -> Optional[Any]:
        """Return the State Model part with this identification (index built once)."""
        if identification is None or self.state_model is None:
            return None
        if self._parts_by_id is None:
            self._parts_by_id = {
                part.identification: part for part in self.state_model.get_parts()
            }
        return self._parts_by_id.get(identification)

    def find_order(self, identification: Optional[int]) -> Optional[Any]:
        """Return the State Model Order with this identification (index built once)."""
        if identification is None or self.state_model is None:
            return None
        if self._orders_by_id is None:
            self._orders_by_id = {
                order.identification: order for order in self.state_model.get_orders()
            }
        return self._orders_by_id.get(identification)

    def find_resource(self, identification: Optional[int]) -> Optional[Any]:
        """Return the State Model resource with this identification (index built once)."""
        if identification is None or self.state_model is None:
            return None
        if self._resources_by_id is None:
            self._resources_by_id = {
                r.identification: r for r in self.state_model.get_all_resources()
            }
        return self._resources_by_id.get(identification)

    def stock_count(self, entity_type: Any, resource: Any) -> int:
        """Number of parts of ``entity_type`` at ``resource`` (pre-planned non-main parts)."""
        if self.state_model is None:
            return 0
        return sum(
            1
            for part in self.state_model.get_parts()
            if part.entity_type is entity_type and location_of(part) is resource
        )

    def copy(self):
        agent_copy = super().copy()
        agent_copy.resources = copy(self.resources)
        agent_copy.possible_processes = copy(self.possible_processes)
        agent_copy.process_capabilities = dict(self.process_capabilities)
        agent_copy.capabilities_by_resource = {
            key: dict(capabilities)
            for key, capabilities in self.capabilities_by_resource.items()
        }
        agent_copy.supply_branches = {}
        agent_copy.refusals = {}
        agent_copy.retry_after_ticks = {}
        agent_copy.offer_windows = {}
        agent_copy.transport_chains = {}
        agent_copy.chain_locations = {}
        agent_copy._last_destinations = {}
        agent_copy.cfp_resources = {}
        agent_copy._bindings = {}
        agent_copy._binding_release_ticks = {}
        agent_copy._submitted = {}
        agent_copy._start_notices = []
        agent_copy.failure_reasons = {}
        agent_copy.local_schedules = deepcopy(self.local_schedules)
        return agent_copy

    # ---------- resource pool (T-0123) ----------

    @property
    def local_schedule(self) -> LocalSchedule:
        """Local schedule of the first resource (single-resource agents)."""
        return next(iter(self.local_schedules.values()))

    def schedule_of(self, resource: Optional[Any]) -> LocalSchedule:
        """Local schedule of ``resource``; None = the first resource."""
        if resource is None:
            return self.local_schedule
        return self.local_schedules[_key(resource)]

    def schedule_for(self, cfp_id: str) -> LocalSchedule:
        """Local schedule of the resource chosen for a request."""
        return self.schedule_of(self.cfp_resources.get(str(cfp_id)))

    def capabilities_of(self, resource: Optional[Any]) -> dict[str, ProcessCapability]:
        """Processes ``resource`` can perform; None = the union of all resources."""
        if resource is None:
            return self.process_capabilities
        return self.capabilities_by_resource.get(_key(resource), {})

    def candidate_resources(
        self, process_name: str, carrier_id: Optional[int] = None
    ) -> list[Any]:
        """Own resources able to perform the process; a named carrier restricts to it."""
        candidates = [
            resource
            for resource in self.resources
            if process_name in self.capabilities_of(resource)
        ]
        if carrier_id is not None and any(
            isinstance(r, NonStationaryResource) for r in self.resources
        ):
            candidates = [r for r in candidates if r.identification == carrier_id]
        return candidates

    def derive_capabilities(self) -> list[Capability]:
        """Offer one ``PROCESS_EXECUTION`` capability per executable process."""
        names = list(self.process_capabilities)
        names += [
            n for n in self.possible_processes if n not in self.process_capabilities
        ]
        return [
            Capability(
                agent_id=str(self.jid),
                capability_type=CapabilityType.PROCESS_EXECUTION.value,
                capability_name=process_name,
            )
            for process_name in names
        ]

    # ---------- carrier (ADR 0022; one binding per carrier, T-0123) ----------

    @property
    def carrier(self) -> Optional[Any]:
        """The first resource if it can carry a main part (single-resource agents)."""
        return carrier_of(self.resources[0] if self.resources else None)

    @property
    def bound_order(self) -> Optional[Any]:
        """Order the first carrier is bound to (single-resource agents)."""
        return self.bound_order_of(self.carrier)

    @bound_order.setter
    def bound_order(self, order_id: Optional[Any]) -> None:
        self._bindings[_key(self.carrier)] = [order_id, None]

    def bound_order_of(self, carrier: Optional[Any]) -> Optional[Any]:
        """Order ``carrier`` is bound to, or None."""
        return self._bindings.get(_key(carrier), [None, None])[0]

    def has_moving_resources_of(self, entity_type: Any) -> bool:
        """True if the StateModel has moving resources of the type (or a sub type)."""
        if self.state_model is None:
            return False
        return any(
            isinstance(r, NonStationaryResource)
            and r.entity_type.check_entity_type_match(entity_type)
            for r in self.state_model.get_all_resources()
        )

    def bind_carrier(
        self,
        order_id: Any,
        provisional_cfp: Optional[str] = None,
        carrier: Optional[Any] = None,
        release_tick: Optional[int] = None,
    ) -> None:
        """Carrier binding: the carrier serves only this order until its unloading.

        Args:
            order_id: the order the carrier is bound to.
            provisional_cfp: the offer that holds the binding until it is awarded
                (released again if the offer is rejected, withdrawn or expires);
                None = the binding is confirmed.
            carrier: the bound carrier; None = the first resource.
            release_tick: the order's optimal estimate of the release (ADR 0029).
        """
        carrier = carrier if carrier is not None else self.carrier
        if carrier_of(carrier) is None or order_id is None:
            return
        binding = self._bindings.setdefault(_key(carrier), [None, None])
        if binding[0] is None:
            binding[:] = [order_id, provisional_cfp]
        elif binding[0] == order_id and provisional_cfp is None:
            binding[1] = None  # awarded: confirmed
        if binding[0] == order_id and release_tick is not None:
            self._binding_release_ticks[_key(carrier)] = release_tick

    def update_binding_estimate(
        self, order_id: Any, carrier_id: int, release_tick: int
    ) -> None:
        """The bound order updated when it releases the carrier (ADR 0029).

        Args:
            order_id: the order holding the binding.
            carrier_id: identification of the carrier.
            release_tick: the new optimal estimate of the release.
        """
        for resource in self.resources:
            if (
                resource.identification == carrier_id
                and self.bound_order_of(resource) == order_id
            ):
                self._binding_release_ticks[_key(resource)] = release_tick

    def binding_release_tick(self, carrier: Any) -> Optional[int]:
        """Optimal estimate of the release of the carrier's binding, if known."""
        return self._binding_release_ticks.get(_key(carrier))

    def release_provisional_binding(self, cfp_id: str) -> None:
        """Release the binding held by an offer that will not be awarded."""
        for binding in self._bindings.values():
            if binding[1] is not None and binding[1] == cfp_id:
                binding[:] = [None, None]

    def release_carrier(self, carrier: Optional[Any] = None) -> None:
        """End of the carrier binding (unloading finished); None = the first resource."""
        carrier = carrier if carrier is not None else self.carrier
        self._bindings.pop(_key(carrier), None)
        self._binding_release_ticks.pop(_key(carrier), None)

    def is_bound_to_other_order(
        self, order_id: Any, carrier: Optional[Any] = None
    ) -> bool:
        """True if the carrier is bound and the request belongs to another order."""
        bound = self.bound_order_of(carrier if carrier is not None else self.carrier)
        return bound is not None and order_id != bound

    def carrier_location(self, carrier: Optional[Any] = None) -> Optional[Any]:
        """Where the carrier is after its last booked chain, else from the StateModel.

        Args:
            carrier: the carrier; None = the first resource.

        Returns:
            The stationary resource, or None if unknown (no positions, ambiguous).
        """
        carrier = carrier_of(carrier if carrier is not None else self.carrier)
        if carrier is None:
            return None
        schedule = self.schedule_of(carrier)
        booked = []
        for cfp_id, (_, destination) in self.chain_locations.items():
            chosen = self.cfp_resources.get(cfp_id)
            if chosen is not None and chosen is not carrier:
                continue
            booking = schedule.find_process_execution_by_cfp(cfp_id)
            if booking is not None and booking.state is not (
                ScheduledProcessExecutionState.CANCELLED
            ):
                booked.append((booking.plan_end, destination))
        if booked:
            return max(booked, key=lambda entry: entry[0])[1]
        return self._located_in_state_model(carrier)

    def _located_in_state_model(self, carrier: Any) -> Optional[Any]:
        if self.state_model is None or carrier.physical_body.position is None:
            return None
        candidates = [
            resource
            for resource in self.state_model.get_all_resources()
            if isinstance(resource, StationaryResource)
            and (not isinstance(resource, Storage) or _parks(resource, carrier))
            and resource.physical_body.position is not None
            and resource.check_intersection_base_areas(carrier)
        ]
        if len(candidates) > 1:
            # a station a drive of the carrier starts from wins (T-0330)
            starts = self._drive_origins(carrier)
            candidates = [c for c in candidates if id(c) in starts] or candidates
        if len(candidates) <= 1:
            return candidates[0] if candidates else None
        destination = self.last_destination_of(carrier)
        chosen = next((c for c in candidates if c is destination), None)
        # warnings, not the dual logger: its console level is CRITICAL by default
        warnings.warn(
            f"{carrier.name} is at several stations "
            f"{[c.name for c in candidates]}; "
            + (
                f"taking the destination resource {chosen.name}"
                if chosen is not None
                else "no destination resource known, location unknown"
            ),
            RuntimeWarning,
            stacklevel=2,
        )
        return chosen

    def _drive_origins(self, carrier: Any) -> set[int]:
        """ids of the stations a drive of the carrier (station to station) starts from."""
        drives = [
            capability.process
            for capability in self.capabilities_of(carrier).values()
            if moves_carrier(capability, [carrier])
        ]
        return {
            id(origin)
            for process in drives
            if carrier not in process.get_possible_origins()
            and carrier not in process.get_possible_destinations()
            for origin in process.get_possible_origins()
        }

    def note_destination(self, carrier: Any, destination: Any) -> None:
        """Remember where the carrier was sent last (destination resource).

        Args:
            carrier: the carrier resource.
            destination: the stationary resource its last finished step ended at.
        """
        self._last_destinations[_key(carrier)] = destination

    def last_destination_of(self, carrier: Any) -> Optional[Any]:
        """Destination resource of the carrier's last finished step, if known.

        Args:
            carrier: the carrier resource.

        Returns:
            The stationary resource, or None.
        """
        return self._last_destinations.get(_key(carrier))

    # ---------- Block 5: execution through the simulation execution ----------

    def submit_plan_process_executions(self, cfp) -> None:
        """Build the plan-PE(s) of a committed request and submit them (one per chain step)."""
        cfp_id = str(cfp.cfp_id)
        resource = self.cfp_resources.get(cfp_id)
        booking = self.schedule_of(resource).find_process_execution_by_cfp(cfp_id)
        capability = self.capabilities_of(resource).get(cfp.subject)
        if booking is None or capability is None:
            return
        chain = self.transport_chains.get(cfp_id)
        carrier_location, chain_end = self.chain_locations.get(cfp_id, (None, None))
        origin = self.find_resource(cfp.origin_id)
        destination = self.find_resource(cfp.destination_id)
        if chain is not None and "process" in chain.kinds:  # carrier process
            origin, destination = carrier_location, chain_end
        elif chain is not None and chain.kinds == ("access", "pick_up"):
            origin = chain_end  # the station of the pick up (T-0330)
        branch = self.supply_branches.get(cfp_id)
        carrier = self.find_resource(branch.carrier_id) if branch else None
        if carrier is None and chain is None:
            carrier = _provided_carrier(self, cfp, capability, resource)
        plan_pes = build_plan_process_executions(
            capability,
            chain,
            booking,
            main_part=self.find_part(cfp.main_part_id),
            origin=origin,
            destination=destination,
            time=self.time_provider,
            carrier_location=carrier_location,
            support_resources=(carrier,) if carrier is not None else (),
            order_carrier=self.find_resource(getattr(cfp, "carrier_id", None)),
            order=self.find_order(getattr(cfp, "order_identification", None)),
        )
        bound = self.bound_order_of(resource if resource is not None else self.carrier)
        ends_binding = (
            chain is not None
            and chain.kinds[-1:] in (("drop_off",), ("process",))
            and bound is not None
            and cfp.related_order_id == bound
        ) or (
            chain is None
            and bound is not None
            and cfp.related_order_id == bound
            and _leaves(capability.process, resource, origin, destination, cfp, self)
        )
        for index, plan_pe in enumerate(plan_pes):
            self._submitted[id(plan_pe)] = _SubmittedStep(
                booking.id,
                cfp_id,
                booking.requester_id,
                index,
                len(plan_pes),
                plan_pes,
                ends_binding,
                resource,
            )
            self.change_handler.submit(plan_pe, receiver=self)

    def withdraw_plan_process_executions(self, cfp_id: str) -> int:
        """Cancel the submitted, not yet started plan-PEs of a withdrawn request.

        Returns:
            Number of plan-PEs the simulation execution cancelled.
        """
        steps = [key for key, step in self._submitted.items() if step.cfp_id == cfp_id]
        cancelled = 0
        for key in steps:
            step = self._submitted.pop(key)
            plan_pe = next(pe for pe in step.plan_pes if id(pe) == key)
            cancelled += bool(self.change_handler.cancel(plan_pe))
        return cancelled

    def pop_start_notices(self) -> list["_StartNotice"]:
        """STARTED notices for the requesters, collected since the last call."""
        notices, self._start_notices = self._start_notices, []
        return notices

    def on_started(self, process_execution, tick: int) -> None:
        """ExecutionFeedback: the first step started -> booking EXECUTING, STARTED to the OA."""
        step = self._submitted.get(id(process_execution))
        if step is None or step.index != 0:
            return
        self.schedule_of(step.resource).set_process_execution_executing(
            step.booking_id, tick
        )
        if step.requester is not None:
            self._start_notices.append(
                _StartNotice(
                    step.requester,
                    ExecutionResult(
                        cfp_id=UUID(step.cfp_id),
                        sender_id=str(self.jid),
                        success=True,
                        actual_start_tick=tick,
                        actual_end_tick=tick,
                        kind="STARTED",
                    ),
                )
            )
        self._wake()

    def on_finished(self, process_execution, actual, tick: int) -> None:
        """ExecutionFeedback: the last step finished -> booking DONE (REPORT sends FINISHED)."""
        step = self._submitted.pop(id(process_execution), None)
        if step is None:
            return
        booking = self.schedule_of(step.resource).get_process_execution(step.booking_id)
        if booking is not None and actual is not None:
            booking.actual_process_execution_ids.append(actual.identification)
        destination = getattr(actual or process_execution, "destination", None)
        if carrier_of(step.resource) is not None and isinstance(
            destination, StationaryResource
        ):
            self.note_destination(step.resource, destination)
        if step.index != step.count - 1:
            return
        self.schedule_of(step.resource).set_execution_result(
            step.booking_id, tick, success=True
        )
        if step.ends_binding:
            self.release_carrier(step.resource)
        self._wake()

    def on_failed(self, process_execution, reason, tick: int) -> None:
        """ExecutionFeedback: a step failed -> cancel the other steps, booking failed (REPORT sends FAILED)."""
        step = self._submitted.pop(id(process_execution), None)
        if step is None:
            return
        for sibling in step.plan_pes:
            if sibling is not process_execution and id(sibling) in self._submitted:
                self.change_handler.cancel(sibling)
                del self._submitted[id(sibling)]
        self.failure_reasons[step.cfp_id] = getattr(reason, "value", reason)
        self.schedule_of(step.resource).fail_process_execution(step.booking_id, tick)
        self._wake()

    def on_deadlock(self, report, tick: int) -> None:
        """ExecutionFeedback: log the deadlock report (agents react via the failures)."""
        logger.warning(
            f"execution deadlock at tick {tick}: {[r for _, r in report]}",
            extra={"obj_id": str(self.jid)},
        )

    def _wake(self) -> None:
        """Wake the own agent in the current tick (in-process runtime)."""
        try:
            self.time_provider.wake_now()
        except NotImplementedError:
            pass

    async def setup(self):
        await super().setup()

        # Blocks 1, 2, 4 (participant)
        self.add_behaviour(ResourceCFPResponder())
        self.add_behaviour(
            ResourceProposalReaction()
        )  # award / reject -> commit, confirm / cancel downward
        # Block 3 (initiator): ResourceInitiateCFP is added per entity request at runtime
        self.add_behaviour(ResourceEvaluateProposals())
        # Block 5: due jobs -> plan-PE -> ExecutionResult to the OA
        self.add_behaviour(ResourceExecutionBehaviour())

        logger.info(
            f"ResourceAgent behaviours wired ({len(self.capabilities)} capabilities)",
            extra={"obj_id": str(self.jid)},
        )


def _provided_carrier(agent, cfp, capability, resource) -> Optional[Any]:
    """The Order's bound carrier as further resource of a single process (ADR 0034).

    Only if its Entity Type is in the Resource Group and it is not the
    executing resource itself.
    """
    carrier = agent.find_resource(getattr(cfp, "carrier_id", None))
    group = capability.resource_group
    if carrier is None or carrier is resource or group is None:
        return None
    if any(t.check_entity_type_match(carrier.entity_type) for t in group.resources):
        return carrier
    return None


def _leaves(process, resource, origin, destination, cfp, agent) -> bool:
    """A single process that starts on the carrier and ends elsewhere (ADR 0034)."""
    resolved = single_process_locations(
        process,
        resource,
        origin,
        destination,
        agent.find_part(cfp.main_part_id),
        agent.find_resource(getattr(cfp, "carrier_id", None)),
    )
    return (
        resolved is not None
        and resolved[0] is resource
        and resolved[1] is not None
        and resolved[1] is not resource
    )


def _key(resource: Optional[Any]) -> Optional[Any]:
    """Key of a resource in the per-resource maps (None stays None)."""
    return None if resource is None else id(resource)


def carrier_of(resource: Optional[Any]) -> Optional[Any]:
    """The resource if it can carry a main part (a moving resource), else None."""
    return resource if isinstance(resource, NonStationaryResource) else None
