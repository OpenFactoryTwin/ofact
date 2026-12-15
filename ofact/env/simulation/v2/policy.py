# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file holds the execution policy of the v2 simulation execution (ADR 0020 sections 3a, 4).

Example:
    policy = ExecutionPolicy(
        start_mode=StartMode.PULL_FORWARD,
        failure_policy=FailurePolicy.ADVANCE,
        failure_policy_overrides={printer: FailurePolicy.HOLD},
    )
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from enum import Enum
from typing import Any, Mapping, Optional

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports


class StartMode(str, Enum):
    """When a plan-PE may start relative to its planned start."""

    PULL_FORWARD = "pull_forward"  # after its predecessors, also before planned start
    AS_PLANNED = "as_planned"  # never before planned start


class FailurePolicy(str, Enum):
    """What a failed plan-PE does to the planned order of an entity."""

    ADVANCE = "advance"  # successors move up
    HOLD = "hold"  # the position stays as a hole until replaced or cancelled


class WorkingTimeStart(str, Enum):
    """Start rule before the end of a working time (ADR 0055)."""

    MAJORITY = "majority"  # start if the larger part lies in the working time
    FITS = "fits"  # start only if it ends in the working time
    ANY = "any"  # start whenever the resource is in its working time


@dataclass(frozen=True)
class ExecutionPolicy:
    """Engine settings for start, delay and order (frozen value object).

    Args:
        start_mode: pull forward after predecessors (default) or as planned.
        max_pull_forward: limit for starting before the planned start; None = no limit.
        max_delay: allowed start delay if the plan-PE brings no tolerance; None = no
            limit (default: the execution waits for every delay, user 2026-11-01).
            Waiting for a predecessor never counts towards it.
        failure_policy: default failure policy for all entities.
        failure_policy_overrides: failure policy per resource.
        working_time_start: start rule before the end of a working time (ADR 0055).
        max_overtime: how long a started process may run into a blocked time before
            it pauses until the working time begins; None = no limit (ADR 0055).
        route_retry: how long a transport blocked by its route waits before it
            searches again (ADR 0062).
    """

    start_mode: StartMode = StartMode.PULL_FORWARD
    max_pull_forward: Optional[timedelta] = None
    max_delay: Optional[timedelta] = None
    failure_policy: FailurePolicy = FailurePolicy.ADVANCE
    failure_policy_overrides: Mapping[Any, FailurePolicy] = field(default_factory=dict)
    working_time_start: WorkingTimeStart = WorkingTimeStart.MAJORITY
    max_overtime: Optional[timedelta] = timedelta(minutes=5)
    route_retry: timedelta = timedelta(seconds=5)

    def failure_policy_for(self, entity: Any) -> FailurePolicy:
        """Return the failure policy for an entity (resource override or default)."""
        return self.failure_policy_overrides.get(entity, self.failure_policy)
