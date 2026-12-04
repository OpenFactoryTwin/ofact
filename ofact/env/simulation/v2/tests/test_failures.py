# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test module of the resource failure clock (ADR 0036).

Usage example:
    pytest -q ofact/env/simulation/v2/tests/test_failures.py
"""

import math
import random
from datetime import timedelta

import numpy as np

import ofact.twin.state_model.entities as ent
from ofact.env.simulation.v2.failures import (
    ResourceFailure,
    ResourceFailureClock,
    plan_pauses,
)
from ofact.twin.state_model.probabilities import (
    NormalDistribution,
    SingleValueDistribution,
)
from ofact.twin.state_model.resource_models import (
    ResourceFailureController,
    ResourceFailureModel,
)


def _to_ticks(duration: timedelta) -> int:
    """One tick per second, like the simulation clock (zero stays zero)."""
    seconds = duration.total_seconds()
    return 0 if seconds <= 0 else max(1, math.ceil(seconds))


def _station(name, time_to_failure=None, repair=None):
    controller = None
    if time_to_failure is not None:
        controller = ResourceFailureController(
            ResourceFailureModel(_distribution(time_to_failure), _distribution(repair))
        )
    return ent.WorkStation(
        name,
        ent.EntityType("station"),
        buffer_stations={},
        resource_failure_controller=controller,
    )


def _distribution(value):
    return (
        value if not isinstance(value, (int, float)) else SingleValueDistribution(value)
    )


def _fixed_cycle(repair, next_failure):
    return lambda resource, index: (repair, next_failure)


def _failure_ticks(plan):
    return [(f.failure_tick, f.repair_end_tick) for f in plan.failures]


def test_plan_pauses_without_failure_in_the_work_keeps_the_end():
    plan = plan_pauses(100, 30, {"a": (50, 0)}, _fixed_cycle(5, 50))

    assert (plan.end_tick, plan.failures, plan.states) == (130, (), {"a": (20, 0)})


def test_plan_pauses_adds_the_repair_of_one_failure():
    plan = plan_pauses(100, 30, {"a": (10, 0)}, _fixed_cycle(5, 50))

    assert plan.end_tick == 135
    assert plan.failures == (ResourceFailure("a", 110, 115),)


def test_plan_pauses_adds_up_several_failures():
    plan = plan_pauses(0, 25, {"a": (10, 0)}, _fixed_cycle(5, 10))

    assert plan.end_tick == 35
    assert _failure_ticks(plan) == [(10, 15), (25, 30)]


def test_plan_pauses_lets_the_resource_with_less_operating_time_fail_first():
    plan = plan_pauses(0, 30, {"a": (20, 0), "b": (8, 0)}, _fixed_cycle(5, 100))

    assert [f.resource for f in plan.failures] == ["b", "a"]
    assert _failure_ticks(plan) == [(8, 13), (25, 30)]


def test_plan_pauses_does_not_age_resources_during_a_pause():
    plan = plan_pauses(0, 10, {"a": (20, 0), "b": (8, 0)}, _fixed_cycle(5, 100))

    assert plan.states["a"] == (10, 0)


def test_plan_pauses_ignores_a_failure_due_when_the_work_ends():
    plan = plan_pauses(0, 30, {"a": (30, 0)}, _fixed_cycle(5, 100))

    assert (plan.end_tick, plan.failures, plan.states["a"]) == (30, (), (0, 0))


def test_plan_pauses_leaves_the_given_states_unchanged():
    states = {"a": (10, 0)}

    plan_pauses(0, 30, states, _fixed_cycle(5, 100))

    assert states == {"a": (10, 0)}


def test_clock_ignores_a_resource_without_failure_controller():
    station = _station("printer")
    clock = ResourceFailureClock.from_resources([station], seed=1, to_ticks=_to_ticks)

    plan = clock.plan([station], start_tick=0, work_ticks=1_000)

    assert (clock.has_failures(station), plan.end_tick, plan.failures) == (
        False,
        1_000,
        (),
    )


def test_clock_counts_only_operating_time():
    station = _station("printer", time_to_failure=10, repair=5)
    clock = ResourceFailureClock.from_resources([station], seed=1, to_ticks=_to_ticks)
    clock.plan([station], start_tick=0, work_ticks=6)

    plan = clock.plan([station], start_tick=1_000, work_ticks=6)

    assert _failure_ticks(plan) == [(1_004, 1_009)]


def test_clock_with_equal_seed_samples_equal_failures():
    station = _station("printer", NormalDistribution(50, 20), NormalDistribution(9, 3))
    plans = [
        _failure_ticks(
            ResourceFailureClock.from_resources([station], 7, _to_ticks).plan(
                [station], 0, 2_000
            )
        )
        for _ in range(2)
    ]

    assert plans[0] == plans[1] and plans[0]


def test_clock_with_another_seed_samples_other_failures():
    station = _station("printer", NormalDistribution(50, 20), NormalDistribution(9, 3))
    plans = [
        _failure_ticks(
            ResourceFailureClock.from_resources([station], s, _to_ticks).plan(
                [station], 0, 2_000
            )
        )
        for s in (7, 8)
    ]

    assert plans[0] != plans[1]


def test_clock_failures_of_a_resource_do_not_depend_on_other_resources():
    printer = _station("printer", NormalDistribution(50, 20), NormalDistribution(9, 3))
    agv = _station("agv", NormalDistribution(40, 10), NormalDistribution(4, 1))
    alone = ResourceFailureClock.from_resources([printer], 7, _to_ticks).plan(
        [printer], 0, 2_000
    )
    clock = ResourceFailureClock.from_resources([printer, agv], 7, _to_ticks)
    clock.plan([agv], 0, 2_000)

    together = clock.plan([printer], 0, 2_000)

    assert _failure_ticks(together) == _failure_ticks(alone)


def test_clock_restores_the_global_random_state():
    station = _station("printer", NormalDistribution(50, 20), NormalDistribution(9, 3))
    clock = ResourceFailureClock.from_resources([station], seed=7, to_ticks=_to_ticks)
    random.seed(3)
    np.random.seed(3)
    expected = (random.random(), np.random.random())
    random.seed(3)
    np.random.seed(3)

    clock.plan([station], 0, 2_000)

    assert (random.random(), np.random.random()) == expected


def test_clock_expected_repair_is_the_mean_of_the_repair_distribution():
    station = _station("printer", NormalDistribution(50, 20), NormalDistribution(9, 3))
    clock = ResourceFailureClock.from_resources([station], 7, _to_ticks)

    assert clock.expected_repair_ticks(station) == 9
