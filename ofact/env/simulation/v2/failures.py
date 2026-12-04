# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the resource failure clock of the v2 simulation execution (ADR 0036).

Failures count in operating time: a resource ages only while it executes a
ProcessExecution. ``plan_pauses`` walks the work of one ProcessExecution and returns
its extended end and failures; ``ResourceFailureClock`` holds the per-resource state
and samples the failures in an isolated random state (common random numbers).

Usage example:
    clock = ResourceFailureClock.from_resources(
        resources, seed=7, to_ticks=simulation_clock.to_ticks
    )
    plan = clock.plan(participating_resources, start_tick=100, work_ticks=60)
    plan.end_tick, plan.failures
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable, Iterable, Mapping

# Imports Part 2: PIP Imports
import numpy as np

# Imports Part 3: Project Imports

# Number of (time to failure, repair duration) pairs sampled per resource at once
_CHUNK = 16

# Remaining operating ticks to the next failure and index of that failure's cycle
FailureState = tuple[int, int]
# (repair ticks of cycle i, operating ticks from the repair end to failure i + 1)
CycleProvider = Callable[[Any, int], tuple[int, int]]


@dataclass(frozen=True)
class ResourceFailure:
    """One failure inside a running ProcessExecution; repair is [failure, repair_end)."""

    resource: Any
    failure_tick: int
    repair_end_tick: int


@dataclass(frozen=True)
class PausePlan:
    """Extended end of a ProcessExecution, its failures and the states afterwards."""

    end_tick: int
    failures: tuple[ResourceFailure, ...]
    states: dict[Any, FailureState]


def plan_pauses(
    start_tick: int,
    work_ticks: int,
    states: Mapping[Any, FailureState],
    cycle: CycleProvider,
) -> PausePlan:
    """Walk the work of a ProcessExecution through the failures of its resources.

    All participating resources age while the work runs. The resource with the least
    remaining operating time fails first (ties: order of ``states``); the work pauses
    for its repair on all resources, nobody ages during the pause, then the work goes on.
    A failure due exactly when the work ends does not interrupt it.

    Args:
        start_tick: start of the ProcessExecution.
        work_ticks: duration of the work without pauses.
        states: per participating resource with failures its (remaining operating
            ticks, cycle index); not changed.
        cycle: returns for (resource, cycle index) the repair ticks of that failure
            and the operating ticks to the next failure; deterministic.

    Returns:
        The end tick (start + work + pauses), the failures in time order and the
        states after the work.
    """
    remaining = dict(states)
    now, left = start_tick, work_ticks
    failures = []
    while remaining:
        resource = min(remaining, key=lambda key: remaining[key][0])
        until_failure, index = remaining[resource]
        if until_failure >= left:
            break
        now += until_failure
        left -= until_failure
        remaining = {
            key: (ticks - until_failure, i) for key, (ticks, i) in remaining.items()
        }
        repair_ticks, next_failure_ticks = cycle(resource, index)
        failures.append(ResourceFailure(resource, now, now + repair_ticks))
        now += repair_ticks
        remaining[resource] = (next_failure_ticks, index + 1)
    remaining = {key: (ticks - left, i) for key, (ticks, i) in remaining.items()}
    return PausePlan(now + left, tuple(failures), remaining)


class ResourceFailureClock:
    """Per-resource failure state in operating time, sampled reproducibly.

    Only resources with a ResourceFailureController take part. Each resource samples
    from its own random state, seeded from the scenario seed and its identification;
    the global ``random`` / ``np.random`` state is restored after every sampling.
    """

    def __init__(
        self,
        models: Mapping[Any, Any],
        seed: int,
        to_ticks: Callable[[timedelta], int],
    ) -> None:
        """Create the clock.

        Args:
            models: ResourceFailureModel per resource that can fail.
            seed: scenario seed (``engine.failures.seed``).
            to_ticks: converts a duration into whole ticks (simulation clock).
        """
        self._models = dict(models)
        self._seed = seed
        self._to_ticks = to_ticks
        self._random_states: dict[Any, tuple] = {}
        self._draws: dict[Any, list[tuple[int, int]]] = {}
        self._states: dict[Any, FailureState] = {}

    @classmethod
    def from_resources(
        cls,
        resources: Iterable[Any],
        seed: int,
        to_ticks: Callable[[timedelta], int],
    ) -> "ResourceFailureClock":
        """Create the clock for the resources that have a ResourceFailureController.

        Args:
            resources: all resources of the StateModel; those without
                ResourceFailureController are ignored.
            seed: scenario seed (``engine.failures.seed``).
            to_ticks: converts a duration into whole ticks (simulation clock).

        Returns:
            The clock.
        """
        models = {
            resource: resource.resource_failure_controller.get_model()
            for resource in resources
            if getattr(resource, "resource_failure_controller", None) is not None
        }
        return cls(models, seed, to_ticks)

    def has_failures(self, resource: Any) -> bool:
        """Return True if the resource can fail."""
        return resource in self._models

    def expected_repair_ticks(self, resource: Any) -> int:
        """Return the expected repair duration of the resource in ticks (MTTR mean)."""
        return self._seconds_to_ticks(
            self._models[resource].get_expected_repair_duration()
        )

    def plan(
        self, resources: Iterable[Any], start_tick: int, work_ticks: int
    ) -> PausePlan:
        """Plan the pauses of a ProcessExecution that starts now and commit them.

        Args:
            resources: participating resources of the ProcessExecution.
            start_tick: start of the ProcessExecution.
            work_ticks: duration of the work without pauses.

        Returns:
            The pause plan; its states are stored as the new state of the resources.
        """
        states = {
            resource: self._state(resource)
            for resource in resources
            if resource in self._models
        }
        if not states:
            return PausePlan(start_tick + work_ticks, (), {})
        pause_plan = plan_pauses(start_tick, work_ticks, states, self._cycle)
        self._states.update(pause_plan.states)
        return pause_plan

    def _state(self, resource: Any) -> FailureState:
        """Return the current state, starting with the first sampled time to failure."""
        if resource not in self._states:
            self._states[resource] = (self._draw(resource, 0)[0], 0)
        return self._states[resource]

    def _cycle(self, resource: Any, index: int) -> tuple[int, int]:
        """Return the repair ticks of failure ``index`` and the ticks to the next one."""
        repair_ticks = self._draw(resource, index)[1]
        next_failure_ticks = self._draw(resource, index + 1)[0]
        return repair_ticks, next_failure_ticks

    def _draw(self, resource: Any, index: int) -> tuple[int, int]:
        """Return the sampled (time to failure, repair) ticks of cycle ``index``."""
        draws = self._draws.setdefault(resource, [])
        while len(draws) <= index:
            draws.extend(self._sample_chunk(resource))
        return draws[index]

    def _sample_chunk(self, resource: Any) -> list[tuple[int, int]]:
        """Sample the next pairs of the resource in its own random state."""
        saved = random.getstate(), np.random.get_state()
        try:
            self._enter_random_state(resource)
            model = self._models[resource]
            chunk = [
                (
                    # at least one tick of operation, else a failure loop never ends
                    max(1, self._seconds_to_ticks(model.get_time_to_next_failure())),
                    self._seconds_to_ticks(model.get_repair_duration()),
                )
                for _ in range(_CHUNK)
            ]
            self._random_states[resource] = random.getstate(), np.random.get_state()
        finally:
            random.setstate(saved[0])
            np.random.set_state(saved[1])
        return chunk

    def _enter_random_state(self, resource: Any) -> None:
        """Switch the global random state to the resource's own state."""
        state = self._random_states.get(resource)
        if state is None:
            identification = abs(int(getattr(resource, "identification", 0) or 0))
            seed = np.random.SeedSequence([self._seed, identification])
            resource_seed = int(seed.generate_state(1)[0])
            random.seed(resource_seed)
            np.random.seed(resource_seed)
        else:
            random.setstate(state[0])
            np.random.set_state(state[1])

    def _seconds_to_ticks(self, seconds: float) -> int:
        """Convert sampled seconds into ticks (negative samples count as zero)."""
        return self._to_ticks(timedelta(seconds=max(0.0, float(seconds))))
