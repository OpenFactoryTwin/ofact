# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the v2 event-discrete simulation execution engine (ADR 0020).

Planned process executions (plan-PEs) enter through ``execute_process_execution``.
The engine keeps the planned order per entity (predecessor graph), starts a
plan-PE when it is next on all its entities and all its gates can be claimed at
once (at its planned start, or earlier after its predecessors in mode
``PULL_FORWARD``), lets blocked plan-PEs wait on exactly one gate, fails them
when the allowed start delay expires and reports everything to an
``ExecutionFeedback`` receiver. Plan-PEs can be cancelled, shifted (order kept)
and, after a failure, replaced. Time is driven from outside (``SimulationClock``)
through ``next_event_tick`` and ``run_until``.

Example:
    engine = SimulationExecution(ledgers, time=clock, feedback=change_handler)
    clock.add_event_source(engine)
    engine.execute_process_execution(plan_pe, deviation_tolerance_time_delta=timedelta(minutes=5))
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import heapq
from dataclasses import replace as dataclass_replace
from datetime import datetime, timedelta
from itertools import count
from typing import TYPE_CHECKING, Any, Callable, Hashable, Optional, Protocol

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.env.simulation.v2.claim import (
    BlockingReason,
    CarrierGate,
    ClaimEngine,
    Gate,
    PartGate,
    PoolGate,
    ResourcePoolGate,
    ResourceGate,
    ResourceTimeGate,
    CallOffGate,
    EnterGate,
    RouteGate,
    call_off_key,
    cell_freed_key,
    station_left_key,
    SequenceGate,
    StorageGate,
)
from ofact.env.simulation.v2.events import (
    EventKind,
    ExecutionFeedback,
    ExecutionState,
    NoFeedback,
    PlanView,
    read_plan,
)
from ofact.env.simulation.v2.policy import ExecutionPolicy, FailurePolicy, StartMode
from ofact.env.simulation.v2.routing import outermost_site
from ofact.env.simulation.v2.sequences import EntitySequences
from ofact.env.simulation.v2.watchers import WatcherIndex
from ofact.twin.state_model.entities import (
    NonStationaryResource,
    StationaryResource,
)

if TYPE_CHECKING:
    from ofact.env.simulation.v2.failures import ResourceFailureClock
    from ofact.env.simulation.v2.ledgers import Ledgers
    from ofact.env.simulation.v2.routing import RoutePlanner
    from ofact.twin.state_model.entities import Resource

_WAITING = (ExecutionState.ADMITTED, ExecutionState.BLOCKED)


class HandlingPlaceError(RuntimeError):
    """A handling starts where the moving resource is not (T-0312).

    A stationary and a non-stationary resource execute a process only at the same
    place; the approach drive must be planned before (e.g. ``transport access``).
    """


def _position(resource: Any) -> Optional[tuple]:
    body = getattr(resource, "physical_body", None)
    position = getattr(body, "position", None)
    return tuple(position) if position is not None else None


class TimeConversion(Protocol):
    """Tick conversion of the time master (satisfied by ``SimulationClock``)."""

    def to_tick(self, moment: datetime) -> int:
        """First tick at or after ``moment``."""

    def to_ticks(self, duration: timedelta) -> int:
        """Duration in whole ticks (0 stays 0)."""


class DurationModel(Protocol):
    """Duration of a process execution in ticks."""

    def ticks(self, process_execution: Any) -> int:
        """Return the duration of the process execution in ticks (>= 0)."""


class ExpectedDuration:
    """Deterministic expected lead time of the plan-PE (MVP, ADR 0020 section 5)."""

    def __init__(self, time: TimeConversion) -> None:
        self._time = time

    def ticks(self, process_execution: Any) -> int:
        """Return the expected lead time of the plan-PE in ticks."""
        seconds = process_execution.get_expected_process_lead_time()
        return self._time.to_ticks(timedelta(seconds=seconds))


class ResourceAvailability(Protocol):
    """Source of temporal unavailability (working time, failure)."""

    def unavailable_until(self, resource: Resource, tick: int) -> Optional[int]:
        """Return the tick until which the resource is unavailable, or None."""


class AlwaysAvailable:
    """Resources are always available (default until a calendar source is wired)."""

    def unavailable_until(self, resource: Resource, tick: int) -> Optional[int]:
        """Return None: no temporal unavailability."""
        return None


class _Handle:
    """Engine-internal record of one admitted plan-PE."""

    __slots__ = (
        "process_execution",
        "plan",
        "sequence",
        "planned_tick",
        "delay",
        "entities",
        "gates",
        "state",
        "blocker",
        "start_tick",
        "end_tick",
        "notification_time_delta",
        "follows_predecessor",
        "holes",
        "version",
        "expiry_deferred",
        "failures",
        "failure_events",
        "duration",
    )

    def __init__(
        self, process_execution, plan: PlanView, sequence: int, planned_tick: int
    ):
        self.process_execution = process_execution
        self.plan = plan
        self.sequence = sequence
        self.planned_tick = planned_tick
        self.delay: Optional[timedelta] = None
        self.entities: tuple = ()
        self.gates: list[Gate] = []
        self.state = ExecutionState.ADMITTED
        self.blocker: Optional[Gate] = None
        self.start_tick: Optional[int] = None
        self.end_tick: Optional[int] = None
        self.notification_time_delta: Optional[timedelta] = None
        self.follows_predecessor = False
        self.holes: set = set()
        self.version = 0
        # the expiry fired while waiting for a predecessor: count again once free
        self.expiry_deferred = False
        self.failures: tuple = ()  # failures pausing the run (ADR 0036)
        self.failure_events = 0  # failure / repair events already reported
        self.duration: Optional[int] = None  # ticks, fixed by the start rule (ADR 0055)

    @property
    def priority(self) -> tuple:
        """Planned start at full precision, then submission sequence."""
        return (self.plan.planned_start, self.sequence)


class SimulationExecution:
    """Event-discrete execution of plan-PEs with gates instead of a plan-event queue.

    Args:
        ledgers: state-now ledgers of the shop floor.
        time: tick conversion of the time master.
        feedback: receiver of started / finished / failed / deadlock.
        policy: start mode, delays and failure policy (ADR 0020 sections 3a, 4).
        duration_model: duration in ticks; defaults to the expected lead time.
        availability: temporal unavailability of resources; defaults to always available.
        plan_reader: builds the engine's ``PlanView`` from a plan-PE.
        completion: called at finish with (plan-PE, start tick, end tick, dispatched
            parts) and returns the actual-PE (``ActualCompletion``); without it,
            dispatched parts count as consumed.
        failure_clock: resource failures in operating time (ADR 0036); a failure
            pauses the running ProcessExecution. None: no failures.
        same_tick_factor: zero-time loop guard, events per tick per active plan-PE.
        route_planner: routes of active moving resources (ADR 0062); a routed
            transport takes its duration from the route; a failure due on the route
            happens at the arrival. None: no route planning.
    """

    def __init__(
        self,
        ledgers: Ledgers,
        time: TimeConversion,
        feedback: Optional[ExecutionFeedback] = None,
        policy: Optional[ExecutionPolicy] = None,
        duration_model: Optional[DurationModel] = None,
        availability: Optional[ResourceAvailability] = None,
        plan_reader: Callable[[Any], PlanView] = read_plan,
        completion: Optional[Callable[..., Any]] = None,
        same_tick_factor: int = 10,
        failure_clock: Optional[ResourceFailureClock] = None,
        route_planner: Optional[RoutePlanner] = None,
    ) -> None:
        self._ledgers = ledgers
        self._time = time
        self._feedback = feedback or NoFeedback()
        self._policy = policy or ExecutionPolicy()
        self._duration = duration_model or ExpectedDuration(time)
        self._availability = availability or AlwaysAvailable()
        self._read_plan = plan_reader
        self._completion = completion
        self._same_tick_factor = same_tick_factor
        self._failure_clock = failure_clock
        self._route_planner = route_planner
        self._handles: dict[int, _Handle] = {}  # id(process_execution) -> handle
        self._waiting: set[_Handle] = set()  # ADMITTED or BLOCKED
        self._running: set[_Handle] = set()
        self._sequences = EntitySequences(
            is_started=lambda h: h.state is ExecutionState.RUNNING
        )
        self._heap: list = []
        self._counter = count()
        self._watchers = WatcherIndex()
        # carrier -> station of its last transport (E-027 F29)
        self._carrier_stations: dict[Resource, Resource] = {}
        self._now = 0
        self._deadlock_reported = False

    # ---------- entry points ----------

    def execute_process_execution(
        self,
        process_execution: Any,
        deviation_tolerance_time_delta: Optional[timedelta] = None,
        notification_time_delta: Optional[timedelta] = None,
    ) -> None:
        """Admit a plan-PE (same signature as ``Environment.execute_process_execution``).

        Args:
            process_execution: the planned process execution.
            deviation_tolerance_time_delta: allowed start delay; falls back to ``max_delay``.
            notification_time_delta: stored for the later deviation feedback (not used yet).
        """
        self._admit(
            process_execution, deviation_tolerance_time_delta, notification_time_delta
        )

    def replace(
        self,
        failed_process_execution: Any,
        process_execution: Any,
        deviation_tolerance_time_delta: Optional[timedelta] = None,
        notification_time_delta: Optional[timedelta] = None,
    ) -> None:
        """Admit a replacement that takes over the held positions of a failed plan-PE.

        Raises:
            ValueError: if the first plan-PE is not a failed one of this engine.
        """
        failed = self._handles.get(id(failed_process_execution))
        if failed is None or failed.state is not ExecutionState.FAILED:
            raise ValueError("only a failed plan-PE can be replaced")
        self._admit(
            process_execution,
            deviation_tolerance_time_delta,
            notification_time_delta,
            take_over=failed,
        )

    def cancel(self, process_execution: Any) -> bool:
        """Remove a plan-PE that has not started, or the held positions of a failed one.

        Returns:
            False if the plan-PE already started or is unknown.
        """
        handle = self._handles.get(id(process_execution))
        if handle is None:
            return False
        if handle.state is ExecutionState.FAILED and handle.holes:
            self._wake(self._leave_sequences(handle, handle.holes))
            return True
        if handle.state not in _WAITING:
            return False
        self._set_state(handle, ExecutionState.CANCELLED)
        self._watchers.unregister(handle)
        self._wake(self._leave_sequences(handle, handle.entities))
        return True

    def shift(self, process_execution: Any, planned_start: datetime) -> bool:
        """Move a plan-PE that has not started to a new planned start; its order stays.

        Returns:
            False if the plan-PE already started or is unknown.
        """
        handle = self._handles.get(id(process_execution))
        if handle is None or handle.state not in _WAITING:
            return False
        handle.plan = dataclass_replace(handle.plan, planned_start=planned_start)
        handle.planned_tick = self._time.to_tick(planned_start)
        handle.version += 1  # earlier start / expiry events become stale
        self._schedule(handle)
        return True

    def state_of(self, process_execution: Any) -> Optional[ExecutionState]:
        """Return the engine state of a plan-PE, or None if unknown."""
        handle = self._handles.get(id(process_execution))
        return handle.state if handle else None

    def blocking_reason(self, process_execution: Any) -> Optional[BlockingReason]:
        """Return why a blocked plan-PE waits, or None."""
        handle = self._handles.get(id(process_execution))
        if handle is None or handle.state is not ExecutionState.BLOCKED:
            return None
        return handle.blocker.reason

    def planned_events_queue_empty(self) -> bool:
        """True if nothing is admitted, blocked or running and no event is pending."""
        return (
            self.next_event_tick() is None and not self._waiting and not self._running
        )

    # ---------- ExternalEventSource ----------

    def next_event_tick(self) -> Optional[int]:
        """Return the tick of the next relevant engine event, or None."""
        while self._heap and self._is_stale(self._heap[0]):
            heapq.heappop(self._heap)
        return self._heap[0][0] if self._heap else None

    def run_until(self, tick: int) -> None:
        """Process all engine events up to and including ``tick``."""
        processed_at_tick = 0
        while self._heap and self._heap[0][0] <= tick:
            entry = heapq.heappop(self._heap)
            if self._is_stale(entry):
                continue
            event_tick, kind, _, _, handle, _ = entry
            if event_tick != self._now:
                self._now = event_tick
                processed_at_tick = 0
            processed_at_tick += 1
            active = len(self._waiting) + len(self._running)
            if processed_at_tick > self._same_tick_factor * max(active, 1):
                raise RuntimeError(f"zero-time loop at tick {event_tick}")
            self._handle_event(EventKind(kind), handle)
        self._now = max(self._now, tick)
        self._check_deadlock()

    # ---------- admission ----------

    def _admit(self, process_execution, tolerance, notification, take_over=None):
        plan = self._read_plan(process_execution)
        planned_tick = self._time.to_tick(plan.planned_start)
        handle = _Handle(process_execution, plan, next(self._counter), planned_tick)
        handle.notification_time_delta = notification
        handle.delay = tolerance if tolerance is not None else self._policy.max_delay
        handle.entities = self._sequence_entities(plan)
        for entity in handle.entities:
            taken_over = take_over is not None and entity in take_over.holes
            if taken_over:
                self._sequences.replace(entity, take_over, handle)
            else:
                self._sequences.insert(entity, handle, handle.priority)
            if self._sequences.has_predecessor(entity, handle):
                handle.follows_predecessor = True
        if take_over is not None:
            take_over.holes.clear()
            self._sequences.forget(take_over)
        handle.gates = ClaimEngine.order(self._gates_of(handle))
        self._handles[id(process_execution)] = handle
        self._waiting.add(handle)
        self._schedule(handle)
        self._deadlock_reported = False
        if (
            self._policy.start_mode is StartMode.PULL_FORWARD
            and handle.follows_predecessor
            and self._now < handle.planned_tick
        ):
            self._try_start(
                handle
            )  # waits on its predecessor's sequence to be pulled forward

    def _schedule(self, handle: _Handle) -> None:
        """Push the start and expiry events of a waiting plan-PE."""
        start_tick = max(handle.planned_tick, self._now)
        self._push(start_tick, EventKind.START_DUE, handle)
        if handle.delay is not None:
            expire_tick = start_tick + self._time.to_ticks(handle.delay)
            self._push(expire_tick, EventKind.EXPIRE, handle)

    @staticmethod
    def _sequence_entities(plan: PlanView) -> tuple:
        entities = list(plan.exclusive_resources)
        for planned in plan.parts:
            if not planned.created and planned.part not in entities:
                entities.append(planned.part)
        return tuple(entities)

    # ---------- events ----------

    def _handle_event(self, kind: EventKind, handle: _Handle) -> None:
        if kind is EventKind.FINISH:
            self._finish(handle)
        elif kind is EventKind.RESOURCE_FAILURE:
            self._report_failure_event(handle)
        elif kind in (EventKind.START_DUE, EventKind.RETRY):
            self._try_start(handle)
        elif kind is EventKind.EXPIRE:
            if (
                handle.blocker is not None
                and handle.blocker.reason is BlockingReason.PREDECESSOR_NOT_FINISHED
            ):
                # a late predecessor delays its successors (ADR 0020 section 4);
                # the allowed delay counts again once the predecessor is finished
                handle.expiry_deferred = True
                return
            self._fail(handle)

    def _may_start_now(self, handle: _Handle) -> bool:
        """Start mode: before the planned start only after predecessors (pull forward)."""
        if self._now >= handle.planned_tick:
            return True
        if self._policy.start_mode is not StartMode.PULL_FORWARD:
            return False
        if not handle.follows_predecessor:
            return False
        limit = self._policy.max_pull_forward
        if limit is None:
            return True
        earliest = handle.planned_tick - self._time.to_ticks(limit)
        if self._now >= earliest:
            return True
        self._push(earliest, EventKind.START_DUE, handle)
        return False

    def _try_start(self, handle: _Handle) -> bool:
        """Claim all gates; start or let the plan-PE wait on its blocking gate."""
        if not self._may_start_now(handle):
            return False
        start_rule = getattr(self._availability, "start_wait_until", None)
        if start_rule is not None and handle.duration is None:
            # the start rule needs the duration; the start uses the same (ADR 0055)
            handle.duration = self._duration.ticks(handle.process_execution)
        for resource in handle.plan.working_time_resources:
            if start_rule is None:
                until = self._availability.unavailable_until(resource, self._now)
            else:
                until = start_rule(
                    resource,
                    self._now,
                    handle.duration,
                    self._policy.working_time_start,
                )
            self._ledgers.resources.set_unavailable_until(resource, until)
        result = ClaimEngine.try_claim(handle, handle.gates, self._now)
        if result.ok:
            self._start(handle)
            return True
        self._set_state(handle, ExecutionState.BLOCKED)
        handle.blocker = result.blocker
        if (
            handle.expiry_deferred
            and result.blocker.reason is not BlockingReason.PREDECESSOR_NOT_FINISHED
            and handle.delay is not None
        ):
            handle.expiry_deferred = False
            self._push(
                self._now + self._time.to_ticks(handle.delay), EventKind.EXPIRE, handle
            )
        key = result.blocker.watch_key
        if key is not None:
            self._watchers.register(key, handle, handle.priority)
        else:
            self._watchers.unregister(handle)
            self._push(result.blocker.retry_at, EventKind.RETRY, handle)
        return False

    def _start(self, handle: _Handle) -> None:
        self._check_handling_place(handle)
        self._set_state(handle, ExecutionState.RUNNING)
        handle.blocker = None
        handle.start_tick = self._now
        self._watchers.unregister(handle)
        freed = []
        if handle.plan.origin is not None:
            for planned in handle.plan.parts:
                # the part leaves its origin: moved elsewhere or destroyed there
                leaves = handle.plan.moves_parts or not planned.exists_after
                if planned.created or not leaves:
                    continue
                entity_type = planned.part.entity_type
                if self._ledgers.storage.is_constrained(
                    handle.plan.origin, entity_type
                ):
                    self._ledgers.storage.vacate(handle.plan.origin, entity_type)
                    freed.append(("storage", handle.plan.origin, entity_type))
        duration = (
            handle.duration
            if handle.duration is not None
            else self._duration.ticks(handle.process_execution)
        )
        route = self._route_of(handle)
        if route is not None:
            duration = route.duration
            if route.left is not None:
                # capacity is free again: wake the Processes waiting to enter
                freed.append(station_left_key(route.left))
            if route.left_hold is not None:
                freed.append(cell_freed_key(route.left_hold[0]))
        duration += self._entering_ticks(handle)
        entering = self._entering_of(handle)
        if entering is not None and entering.site is not None:
            if entering.displaced is None:  # a displaced resource takes the cell
                freed.append(cell_freed_key(entering.site))
            else:
                freed += self._park_displaced(entering.displaced, entering.site)
        freed += self._call_off_keys(handle.entities)
        if duration < 0:
            raise ValueError(f"negative duration {duration}")
        handle.end_tick = self._now + duration
        if self._failure_clock is not None:
            # a routed transport keeps its reservations: failures at the arrival
            arrival = handle.end_tick if route is not None else None
            self._plan_pauses(handle, duration, not_before=arrival)
        if route is None:
            self._plan_working_time_pauses(handle)
        self._push(handle.end_tick, EventKind.FINISH, handle)
        self._deadlock_reported = False
        self._feedback.on_started(handle.process_execution, self._now)
        self._wake(freed)

    def _plan_working_time_pauses(self, handle: _Handle) -> None:
        """Extend the end by the blocked times of its resources (ADR 0055).

        A failure-extended run counts its repair times as work here
        (approximation: failure events keep their ticks).
        """
        end_with_pauses = getattr(self._availability, "end_with_pauses", None)
        if end_with_pauses is None or self._policy.max_overtime is None:
            return
        resources = list(handle.plan.working_time_resources)
        resources += [
            g.bound_resource for g in handle.gates if isinstance(g, ResourcePoolGate)
        ]
        handle.end_tick = end_with_pauses(
            resources,
            self._now,
            handle.end_tick - self._now,
            self._time.to_ticks(self._policy.max_overtime),
        )

    def _plan_pauses(
        self, handle: _Handle, duration: int, not_before: Optional[int] = None
    ) -> None:
        """Extend the end by the failures of the participating resources (ADR 0036).

        With ``not_before`` (arrival of a route, ADR 0062) the failures move to that
        tick, one after the other; the resources age as without it.
        """
        resources = list(handle.plan.exclusive_resources)
        resources += [
            g.bound_resource for g in handle.gates if isinstance(g, ResourcePoolGate)
        ]
        pause_plan = self._failure_clock.plan(resources, self._now, duration)
        handle.end_tick = pause_plan.end_tick
        failures = pause_plan.failures
        if not_before is not None:
            moved, tick = [], not_before
            for failure in failures:
                repair = failure.repair_end_tick - failure.failure_tick
                moved.append(
                    dataclass_replace(
                        failure, failure_tick=tick, repair_end_tick=tick + repair
                    )
                )
                tick += repair
            failures = tuple(moved)
        handle.failures = failures
        handle.failure_events = 0
        for failure in handle.failures:
            self._push(failure.failure_tick, EventKind.RESOURCE_FAILURE, handle)
            self._push(failure.repair_end_tick, EventKind.RESOURCE_FAILURE, handle)

    def _report_failure_event(self, handle: _Handle) -> None:
        """Report the next failure or repair end of the paused ProcessExecution."""
        failure = handle.failures[handle.failure_events // 2]
        if handle.failure_events % 2 == 0:
            self._feedback.on_resource_failed(failure, self._now)
        else:
            self._feedback.on_resource_repaired(failure, self._now)
        handle.failure_events += 1

    def _finish(self, handle: _Handle) -> None:
        # a repair that ends with the run (failure at a route's arrival) comes first
        while handle.failure_events < 2 * len(handle.failures):
            self._report_failure_event(handle)
        plan = handle.plan
        if plan.moves_parts:
            for planned in plan.parts:
                if not planned.created:
                    destination = plan.destination if planned.exists_after else None
                    self._ledgers.material.move(planned.part, destination)
        for gate in handle.gates:
            gate.release(handle)
        moved = self._record_carrier_stations(handle)
        self._set_state(handle, ExecutionState.DONE)
        self._deadlock_reported = False
        freed = self._leave_sequences(handle, handle.entities)
        pool_gates = [g for g in handle.gates if isinstance(g, PoolGate)]
        assigned = [
            g.bound_resource for g in handle.gates if isinstance(g, ResourcePoolGate)
        ]
        # a pool resource used by name is free for the waiters of its type too
        named = [g.resource for g in handle.gates if isinstance(g, ResourceGate)]
        for resource in assigned + named:  # waiters of the type may take it now
            freed.append(("resource_pool", resource.entity_type))
            if resource.entity_type.super_entity_type is not None:
                freed.append(("resource_pool", resource.entity_type.super_entity_type))
        actual = None
        if self._completion is not None:
            dispatched = [(g.bound_part, g.node) for g in pool_gates]
            actual = self._completion(
                handle.process_execution,
                handle.start_tick,
                handle.end_tick,
                dispatched,
                dispatched_resources=assigned,
            )
        else:
            for gate in pool_gates:  # without the StateModel: consumed by the process
                self._ledgers.material.move(gate.bound_part, None)
        self._settle_dispatched_parts(pool_gates)
        self._feedback.on_finished(handle.process_execution, actual, self._now)
        freed += self._process_finished(handle)
        freed += [g.watch_key for g in handle.gates if g.watch_key is not None]
        self._wake(freed + moved)

    def _check_handling_place(self, handle: _Handle) -> None:
        """Stop the run if a handling starts where the moving resource is not (T-0312).

        Handling: origin or destination is a non-stationary resource (e.g. the AGV
        loaded at the warehouse), the other one is stationary. The moving resource is
        at the destination of its last transport; before its first transport at its
        own position.

        Raises:
            HandlingPlaceError: The moving resource is at another place.
        """
        process_execution = handle.process_execution
        origin, destination = process_execution.origin, process_execution.destination
        if origin is None or destination is None:
            return
        origin_moves = isinstance(origin, NonStationaryResource)
        if origin_moves == isinstance(destination, NonStationaryResource):
            return
        moving, station = (
            (origin, destination) if origin_moves else (destination, origin)
        )
        station_position = _position(station)
        last_station = self._carrier_stations.get(moving)
        if last_station is not None:
            if last_station is station or _position(last_station) == station_position:
                return
            place = f"{last_station.name} {_position(last_station)}"
        else:
            position = _position(moving)
            if position is None or station_position is None:
                return
            if position == station_position:
                return
            place = str(position)
        raise HandlingPlaceError(
            f"'{process_execution.process.name}' starts at tick {self._now}: "
            f"{moving.name} is at {place}, {station.name} at {station_position}"
            " — the approach drive is missing (e.g. 'transport access')."
        )

    def _record_carrier_stations(self, handle: _Handle) -> list[Hashable]:
        """A transport puts its moving resources at its destination station."""
        plan = handle.plan
        if not plan.is_transport or plan.destination is None:
            return []
        moving = [r for r in plan.exclusive_resources if r is not plan.origin]
        moving += [
            g.bound_resource for g in handle.gates if isinstance(g, ResourcePoolGate)
        ]
        for resource in moving:
            self._carrier_stations[resource] = plan.destination
        return [("carrier", resource) for resource in moving]

    def _settle_dispatched_parts(self, pool_gates: list) -> None:
        """Free the storage slot of every dispatched part that left its location."""
        for gate in pool_gates:
            part = gate.bound_part
            if self._ledgers.material.location(part) is gate.location:
                continue
            if self._ledgers.storage.is_constrained(gate.location, part.entity_type):
                self._ledgers.storage.vacate(gate.location, part.entity_type)

    def _fail(self, handle: _Handle) -> None:
        self._set_state(handle, ExecutionState.FAILED)
        self._watchers.unregister(handle)
        advance = [
            e
            for e in handle.entities
            if self._policy.failure_policy_for(e) is FailurePolicy.ADVANCE
        ]
        handle.holes = set(handle.entities) - set(advance)
        freed = self._leave_sequences(handle, advance, forget=not handle.holes)
        reason = handle.blocker.reason if handle.blocker else None
        self._feedback.on_failed(handle.process_execution, reason, self._now)
        self._wake(freed)

    def _call_off_keys(self, entities) -> list:
        """Return the call-off keys of the stations a Process left as waiting member.

        The call-off counts the next waiting Processes of a station, not only its
        head: each start, finish or removal moves the others up (ADR 0063).
        """
        if self._route_planner is None:
            return []
        return [
            call_off_key(entity)
            for entity in entities
            if isinstance(entity, StationaryResource)
        ]

    def _leave_sequences(self, handle: _Handle, entities, forget: bool = True) -> list:
        """Remove the plan-PE from the given sequences; return keys of changed heads."""
        changed = [
            ("sequence", entity)
            for entity in list(entities)
            if self._sequences.remove(entity, handle)
        ]
        changed += self._call_off_keys(entities)
        handle.holes.difference_update(entities)
        if forget:
            self._sequences.forget(handle)
        return changed

    def _wake(self, keys: list[Hashable]) -> None:
        """Wake waiters of released gates; continue while the gate is still free."""
        keys = list(keys) + self._return_called(list(keys))
        for key in self._with_call_off(keys):
            if key[0] == "call_off":
                # the planned order decides who is called, not the waiting order
                self._wake_all(key)
                continue
            while (handle := self._watchers.pop(key)) is not None:
                if handle.state not in _WAITING:
                    continue
                started = self._try_start(handle)
                if not started and self._watchers.waiting_on(handle) == key:
                    break  # the released gate is busy again

    def _wake_all(self, key: Hashable) -> None:
        """Try every waiter of the key once; the failing ones register again."""
        handles = []
        while (handle := self._watchers.pop(key)) is not None:
            handles.append(handle)
        for handle in handles:
            if handle.state in _WAITING:
                self._try_start(handle)

    def _with_call_off(self, keys: list[Hashable]) -> list[Hashable]:
        """An advancing planned order of a station may call transports to it."""
        if self._route_planner is None:
            return keys
        extra = [
            call_off_key(key[1])
            for key in keys
            if isinstance(key, tuple) and key and key[0] == "sequence"
        ]
        return list(keys) + extra

    def _set_state(self, handle: _Handle, state: ExecutionState) -> None:
        handle.state = state
        self._waiting.discard(handle)
        self._running.discard(handle)
        if state in _WAITING:
            self._waiting.add(handle)
        elif state is ExecutionState.RUNNING:
            self._running.add(handle)

    # ---------- gates ----------

    @staticmethod
    def _needs_carrier_at_origin(plan) -> bool:
        """A step on a carrier at another location than the carrier itself."""
        return (
            plan.carrier is not None
            and not plan.is_transport
            and plan.origin is not None
            and plan.origin is not plan.carrier
        )

    def _gates_of(self, handle: _Handle) -> list[Gate]:
        plan, ledgers = handle.plan, self._ledgers
        gates: list[Gate] = [SequenceGate(e, self._sequences) for e in handle.entities]
        for resource in plan.exclusive_resources:
            gates.append(ResourceTimeGate(resource, ledgers.resources))
            gates.append(ResourceGate(resource, ledgers.resources))
        if not isinstance(self._availability, AlwaysAvailable):
            # locations keep their working times too, without being occupied
            for resource in plan.working_time_resources:
                if resource not in plan.exclusive_resources:
                    gates.append(ResourceTimeGate(resource, ledgers.resources))
        for planned in plan.parts:
            if planned.created:
                continue
            origin = plan.part_origin(planned)  # carrier, rides along, or origin
            gates.append(PartGate(planned.part, origin, ledgers.material))
            if planned.main and self._needs_carrier_at_origin(plan):
                gates.append(
                    CarrierGate(plan.carrier, plan.origin, self._carrier_stations)
                )
            if plan.moves_parts and planned.exists_after:
                gates.append(
                    StorageGate(
                        plan.destination, planned.part.entity_type, ledgers.storage
                    )
                )
        for demand in plan.dispatched_resources:
            if ledgers.resources.has_pool_resources(demand.entity_type):
                gates.append(ResourcePoolGate(demand.entity_type, ledgers.resources))
            # other open types (e.g. the warehouse as location) need no claim
        for demand in plan.dispatched:
            gates.append(
                PoolGate(
                    demand.entity_type, demand.location, ledgers.material, demand.node
                )
            )
        route_gate = self._route_gate_of(plan, gates)
        if route_gate is not None:
            if route_gate.resource is not None and self._route_planner.counts(
                route_gate.resource, plan.destination
            ):
                # before the route gate: no search while the resource is not called
                gates.append(self._call_off_gate(route_gate.resource, plan.destination))
            gates.append(route_gate)
        enter_gate = self._enter_gate_of(plan)
        if enter_gate is not None:
            gates.append(enter_gate)
        return gates

    def _call_off_gate(self, resource, station) -> CallOffGate:
        """Return the call-off gate of a transport to a station (ADR 0063)."""
        return CallOffGate(station, lambda: self._is_called(resource, station))

    def _is_called(self, resource, station) -> bool:
        """Is the next Process of the resource at the station within the places?

        Counts the waiting Processes of active moving resources at the station in
        planned order; without such a Process the resource is called.
        """
        planner = self._route_planner
        places = planner.slots(station)
        position = 0
        for member in self._sequences.members(station):
            plan = member.plan
            if plan.is_transport or member.state not in _WAITING:
                continue
            known = [r for r in plan.exclusive_resources if planner.knows(r)]
            if not known:
                continue
            if resource in known:
                return position < places
            position += 1
        return True

    def _enter_gate_of(self, plan: PlanView) -> Optional[EnterGate]:
        """Return the enter gate of a Process at a stationary resource (ADR 0063)."""
        planner = self._route_planner
        if planner is None or plan.is_transport:
            return None
        known = [r for r in plan.exclusive_resources if planner.knows(r)]
        stations = [
            r
            for r in (plan.origin, plan.destination)
            if isinstance(r, StationaryResource)
        ]
        if not known or not stations:
            return None
        return EnterGate(planner, known[0], stations[0])

    def _process_finished(self, handle: _Handle) -> list[Hashable]:
        """After a Process at a station its resource makes way (ADR 0063).

        It parks if its next Process is at the same station but not called yet;
        else it makes way for waiters.
        """
        planner = self._route_planner
        for gate in handle.gates:
            if not isinstance(gate, EnterGate):
                continue
            resource, station = gate.resource, gate.station
            # waiting places are for resources that enter: one that leaves parks
            leaves = planner.waiting(station) and not self._next_at(resource, station)
            if self._parks(resource, station) or (
                leaves and planner.counts(resource, station)
            ):
                route = planner.park(resource, station, self._now)
                if route is not None:
                    freed = []
                    if route.left is not None:
                        freed.append(station_left_key(route.left))
                    if route.left_hold is not None:
                        freed.append(cell_freed_key(route.left_hold[0]))
                    return freed
            if planner.process_finished(gate.resource, gate.station, self._now):
                return [station_left_key(gate.station)]
            return []
        return []

    def _park_displaced(self, resource, site) -> list[Hashable]:
        """A displaced resource parks unless it is called for its next Process there."""
        if self._next_at(resource, site) and not self._parks(resource, site):
            return []
        route = self._route_planner.park(resource, site, self._now)
        if route is None or route.left_hold is None:
            return []
        return [cell_freed_key(route.left_hold[0])]

    def _next_at(self, resource, station) -> bool:
        """Is the next waiting Process of the resource one at the station?"""
        following = self._following(resource)
        if following is None or following.plan.is_transport:
            return False
        return outermost_site(station) in {
            outermost_site(r)
            for r in (following.plan.origin, following.plan.destination)
            if isinstance(r, StationaryResource)
        }

    def _following(self, resource) -> Optional[_Handle]:
        """Return the next waiting plan-PE of the resource in its planned order."""
        return next(
            (
                member
                for member in self._sequences.members(resource)
                if member.state in _WAITING
            ),
            None,
        )

    def _parks(self, resource, station) -> bool:
        """Is the next Process of the resource at the station, but not called?"""
        if not self._route_planner.counts(resource, station):
            return False
        following = next(
            (
                member
                for member in self._sequences.members(resource)
                if member.state in _WAITING
            ),
            None,
        )
        if following is None or following.plan.is_transport:
            return False
        site = outermost_site(station)
        sites = {
            outermost_site(r)
            for r in (following.plan.origin, following.plan.destination)
            if isinstance(r, StationaryResource)
        }
        return site in sites and not self._is_called(resource, site)

    def _return_called(self, keys: list[Hashable]) -> list[Hashable]:
        """Call parked resources back whose station advanced or freed a cell."""
        planner = self._route_planner
        if planner is None:
            return []
        sites = []
        for key in keys:
            if not (isinstance(key, tuple) and len(key) == 2):
                continue
            if key[0] in ("sequence", "call_off", "station_cell_freed"):
                site = key[1]
                if site not in sites and planner.parked(site):
                    sites.append(site)
        returned = []
        for site in sites:
            for resource in planner.parked(site):
                # a resource leaving the station drives on from its parking cell
                if not self._next_at(resource, site):
                    continue
                if not self._is_called(resource, site):
                    continue
                if planner.return_parked(resource, site, self._now) is None:
                    freed = self._park_not_called(site)
                    if not freed:
                        break  # no free entry cell: the next freed cell calls again
                    returned += freed
                    if planner.return_parked(resource, site, self._now) is None:
                        break
                returned.append(station_left_key(site))
        return returned

    def _park_not_called(self, site) -> list[Hashable]:
        """Park the last queued resource that is not called any more (ADR 0063).

        The planned order at a station can change after the call-off: a queued
        resource whose Process is no longer among the next ones gives its entry
        cell to a called resource.
        """
        planner = self._route_planner
        for queued in reversed(planner.waiting(site)):
            if self._next_at(queued, site) and self._is_called(queued, site):
                continue
            route = planner.park(queued, site, self._now)
            if route is not None and route.left_hold is not None:
                return [cell_freed_key(route.left_hold[0])]
        return []

    @staticmethod
    def _entering_of(handle: _Handle):
        for gate in handle.gates:
            if isinstance(gate, EnterGate):
                return gate.entering
        return None

    @staticmethod
    def _entering_ticks(handle: _Handle) -> int:
        for gate in handle.gates:
            if isinstance(gate, EnterGate) and gate.entering is not None:
                return gate.entering.ticks
        return 0

    def _route_gate_of(self, plan: PlanView, gates: list[Gate]) -> Optional[RouteGate]:
        """Return the route gate of a transport by an active moving resource."""
        planner = self._route_planner
        if planner is None or not plan.is_transport:
            return None
        if plan.origin is None or plan.destination is None:
            return None
        known = [r for r in plan.exclusive_resources if planner.knows(r)]
        pools = [g for g in gates if isinstance(g, ResourcePoolGate)]
        if not known and not pools:
            return None
        return RouteGate(
            planner,
            plan.origin,
            plan.destination,
            resource=known[0] if known else None,
            pool_gate=None if known else pools[0],
            retry_ticks=self._time.to_ticks(self._policy.route_retry),
        )

    @staticmethod
    def _route_of(handle: _Handle):
        for gate in handle.gates:
            if isinstance(gate, RouteGate):
                return gate.route
        return None

    # ---------- heap ----------

    def _push(self, tick: int, kind: EventKind, handle: _Handle) -> None:
        # same tick and kind: planned order (full precision), then push sequence
        entry = (
            tick,
            int(kind),
            handle.priority,
            next(self._counter),
            handle,
            handle.version,
        )
        heapq.heappush(self._heap, entry)

    @staticmethod
    def _is_stale(entry) -> bool:
        _, kind, _, _, handle, version = entry
        if kind in (EventKind.FINISH, EventKind.RESOURCE_FAILURE):
            return handle.state is not ExecutionState.RUNNING
        if version != handle.version:
            return True
        if kind == EventKind.RETRY:
            return handle.state is not ExecutionState.BLOCKED
        return handle.state not in _WAITING

    def _in_deadlock(self) -> bool:
        """Every admitted plan-PE is blocked, nothing runs and only expiries are left."""
        if not self._waiting or self._running:
            return False
        return not any(
            entry[1] != EventKind.EXPIRE
            for entry in self._heap
            if not self._is_stale(entry)
        )

    # blockers that nothing can resolve once the engine is in a deadlock
    _UNRESOLVABLE_IN_DEADLOCK = (
        BlockingReason.PART_NOT_AVAILABLE,  # T-0209
        BlockingReason.STORAGE_FULL,  # E-025 F22b
        BlockingReason.PART_NOT_AT_ORIGIN,  # E-025 F22b
    )

    def _fail_starved(self) -> bool:
        """Fail plan-PEs that nothing in the engine can unblock any more (T-0209, F22b).

        In a deadlock no running process can bring a part, free a storage place or move
        a part to the origin, so a plan-PE blocked by one of these reasons would wait
        forever; it fails with its reason and its Order can be deferred. Successors that
        block the same way fail as well.

        Returns:
            True if at least one plan-PE failed.
        """
        failed = False
        while self._in_deadlock():
            starved = [
                h
                for h in self._waiting
                if h.state is ExecutionState.BLOCKED
                and h.blocker is not None
                and h.blocker.reason in self._UNRESOLVABLE_IN_DEADLOCK
            ]
            if not starved:
                break
            for handle in sorted(starved, key=lambda h: h.priority):
                self._fail(handle)
            failed = True
        return failed

    def _check_deadlock(self) -> None:
        """Report once when only blocked plan-PEs remain; then fail the unresolvable ones."""
        if not self._deadlock_reported and self._in_deadlock():
            self._deadlock_reported = True
            report = [
                (h.process_execution, h.blocker.reason if h.blocker else None)
                for h in sorted(self._waiting, key=lambda h: h.priority)
            ]
            self._feedback.on_deadlock(report, self._now)
        self._fail_starved()
