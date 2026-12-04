# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the Availability Check service of the ResourceAgent (Block 2).

It answers "are the required entities available?" for one process on one
resource and works in every configuration of the ResourceAgent:

- time preference ``asap`` / ``none`` (earliest window) or ``alap`` (latest
  window inside the requested one),
- commitment ``fix`` (inside the requested window) or ``estimate`` (earliest
  free window, also after the requested one; a counter-offer),
- allocation mode per entity group: ``pre-planned`` parts are checked (main part
  at the own resource, other parts in stock there), ``dispatched`` parts are
  skipped (the simulation execution picks them at start).

Example:
    result = check_availability(capability, (0, 500), local_schedule, config, ...)
    if result.refuse_reason is None and not result.supply_needs:
        offer(result.window)
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.agent_context.resource import TimeWindow
from ofact.twin.agent_control_v2.config.agent_config import (
    AllocationMode,
    Commitment,
    TimePreference,
)
from ofact.twin.agent_control_v2.services.process_organisation import (
    RefuseReason,
    location_of,
)

if TYPE_CHECKING:
    from ofact.twin.agent_control_v2.agent_context.resource import LocalSchedule
    from ofact.twin.agent_control_v2.config.agent_config import ResourceAgentConfig
    from ofact.twin.agent_control_v2.services.process_organisation import (
        ProcessCapability,
    )


@dataclass(frozen=True, slots=True)
class SupplyNeed:
    """An entity the resource needs supplied before it can offer (Block 3)."""

    entity_type: Any
    location: Any  # resource where the entity is needed
    part: Optional[Any] = None  # concrete part (main part), or None = any instance


@dataclass(frozen=True, slots=True)
class AvailabilityResult:
    """Outcome of the Availability Check."""

    window: Optional[TimeWindow] = None
    refuse_reason: Optional[RefuseReason] = None
    supply_needs: tuple[SupplyNeed, ...] = field(default_factory=tuple)


def effective_settings(
    config: ResourceAgentConfig,
    time_preference: Optional[str],
    commitment: Optional[str],
) -> tuple[TimePreference, Commitment]:
    """Request values override the agent's defaults; unsupported commitments fall back to fix."""
    preference = (
        TimePreference(time_preference)
        if time_preference
        else config.negotiation.time_preference
    )
    chosen = Commitment(commitment) if commitment else config.negotiation.commitment
    if chosen not in config.supported_commitments:
        chosen = Commitment.FIX
    return preference, chosen


def select_window(
    schedule: LocalSchedule,
    earliest: int,
    latest: int,
    duration: int,
    time_preference: TimePreference,
    commitment: Commitment,
) -> Optional[TimeWindow]:
    """Pick a free window of ``duration`` ticks for the given preference and commitment."""
    if time_preference is TimePreference.ALAP:
        window = _latest_window(schedule, earliest, latest, duration)
        if window is not None or commitment is Commitment.FIX:
            return window
        earliest = latest  # estimate: nothing inside, offer the earliest after
    if commitment is Commitment.ESTIMATE:
        last_end = schedule.last_planned_end()
        latest = max(latest, last_end if last_end is not None else latest) + duration
    try:
        windows = schedule.get_possible_time_windows(earliest, latest, duration)
    except ValueError:
        return None
    return windows[0] if windows else None


def _latest_window(
    schedule: LocalSchedule, earliest: int, latest: int, duration: int
) -> Optional[TimeWindow]:
    start = latest - duration  # half-open: the window ends at latest (ADR 0024)
    while start >= earliest:
        window = TimeWindow(start=start, end=start + duration)
        conflicts = schedule.get_conflicting_process_executions(window)
        if not conflicts:
            return window
        start = min(c.plan_start for c in conflicts) - duration
    return None


# Re-selections of a window for the working times before it is given up
_WORKING_TIME_ATTEMPTS = 8


def _within_working_times(
    window: TimeWindow,
    resource: Any,
    schedule: LocalSchedule,
    latest: int,
    duration: int,
    preference: TimePreference,
    commitment: Commitment,
) -> Optional[TimeWindow]:
    """Move a window to the working times of the resource (ADR 0055).

    The start follows the execution's start rule; the window spans the pauses
    over blocked times. Without working times the window stays as it is.

    Returns:
        The window, or None when no window inside ``latest`` follows the rule.
    """
    from ofact.twin.agent_control_v2.services.working_time_planning import (
        WorkingTimePlanning,
    )

    planning = WorkingTimePlanning.current()
    if planning is None or duration <= 0:
        return window
    for _ in range(_WORKING_TIME_ATTEMPTS):
        wait = planning.start_wait_until(resource, window.start, duration)
        span = (
            duration
            if wait is not None
            else planning.end(resource, window.start, duration) - window.start
        )
        if wait is None and span == window.end - window.start:
            return window
        earliest = wait if wait is not None else window.start
        found = select_window(
            schedule, earliest, max(latest, earliest), span, preference, commitment
        )
        if found is None:
            return None
        if wait is None and found.start == window.start:
            return found
        window = found
    return window


def check_availability(
    capability: ProcessCapability,
    requested_window: tuple[int, int],
    schedule: LocalSchedule,
    config: ResourceAgentConfig,
    now: int,
    own_resources: Iterable[Any],
    main_part: Optional[Any] = None,
    stock: Optional[Callable[[Any, Any], int]] = None,
    origin: Optional[Any] = None,
    time_preference: Optional[str] = None,
    commitment: Optional[str] = None,
) -> AvailabilityResult:
    """Block 2: own schedule and pre-planned parts.

    Args:
        capability: Block 1 result (resource, duration, part demand).
        requested_window: (earliest, latest) tick of the request.
        schedule: the agent's local schedule.
        config: the agent's configuration (allocation mode, commitments, defaults).
        now: current tick.
        own_resources: resources of the agent (where the main part has to be).
        origin: where the main part has to be instead (e.g. the origin of a
            transport); None = at one of the own resources.
        main_part: the main part named in the request, if any.
        stock: number of free parts of an entity type at a resource (pre-planned
            non-main parts); None = not checked.
        time_preference: request value or None (agent default).
        commitment: request value or None (agent default).

    Returns:
        The selected window, a refuse reason, or the supply needs.
    """
    preference, chosen_commitment = effective_settings(
        config, time_preference, commitment
    )
    earliest, latest = requested_window
    earliest = max(earliest, now)
    duration = capability.duration_ticks  # zero duration allowed (ADR 0024)
    window = select_window(
        schedule, earliest, latest, duration, preference, chosen_commitment
    )
    if window is not None:
        window = _within_working_times(
            window,
            capability.resource,
            schedule,
            latest,
            duration,
            preference,
            chosen_commitment,
        )
    if window is None:
        return AvailabilityResult(refuse_reason=RefuseReason.NO_SLOT)
    return AvailabilityResult(
        window=window,
        supply_needs=tuple(
            _supply_needs(
                capability,
                [origin] if origin is not None else own_resources,
                main_part,
                stock,
            )
        ),
    )


def _supply_needs(capability, own_resources, main_part, stock) -> list[SupplyNeed]:
    own_resources = list(own_resources)
    needs: list[SupplyNeed] = []
    required: Counter = Counter()
    for demand in capability.part_demand:
        if demand.allocation is not AllocationMode.PRE_PLANNED:
            continue  # dispatched: picked by the simulation execution at start
        if demand.main_part:
            if main_part is not None and location_of(main_part) not in own_resources:
                needs.append(
                    SupplyNeed(demand.entity_type, capability.resource, main_part)
                )
        else:
            required[demand.entity_type] += 1
    if stock is not None:
        for entity_type, amount in required.items():
            missing = amount - stock(entity_type, capability.resource)
            needs.extend(
                SupplyNeed(entity_type, capability.resource)
                for _ in range(max(missing, 0))
            )
    return needs
