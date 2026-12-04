# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that a plan-PE waiting for a part nothing can deliver fails (T-0209).

When the engine is in a deadlock (nothing runs, only expiries are left), a plan-PE blocked
because no part of its type is available fails with ``PART_NOT_AVAILABLE`` instead of
waiting forever; its Order can then be deferred by the agents.

Example:
    pytest -q ofact/env/simulation/v2/tests/test_part_deadlock.py
"""

from datetime import timedelta

from ofact.env.simulation.v2.claim import BlockingReason
from ofact.env.simulation.v2.events import DispatchedDemand, PlanView
from ofact.env.simulation.v2.tests.test_engine import START, _failed_reasons, _Run


def _print_with_ink_from(run, location, start_s=0):
    """The printer needs one ink part at ``location`` (dispatched)."""
    f = run.factory
    plan = PlanView(
        planned_start=START + timedelta(seconds=start_s),
        exclusive_resources=(f.workstation,),
        origin=f.workstation,
        destination=f.workstation,
        dispatched=(DispatchedDemand(f.ink, f.print_ink_node, location),),
    )
    return run.submit(plan, 2)


def test_plan_without_any_available_part_fails_with_the_reason(mini_factory):
    run = _Run(mini_factory)
    plan = _print_with_ink_from(run, mini_factory.warehouse)  # no ink there
    run.run(10)
    assert _failed_reasons(run, plan) == [BlockingReason.PART_NOT_AVAILABLE]


def test_plan_with_an_available_part_still_starts(mini_factory):
    run = _Run(mini_factory)
    plan = _print_with_ink_from(run, mini_factory.workstation)
    assert [e for e, _ in run.run(10).of(plan)] == ["started", "finished"]


def test_a_part_that_arrives_meanwhile_is_waited_for(mini_factory):
    run = _Run(mini_factory)
    shirt = sorted(mini_factory.shirts, key=lambda s: s.identification)[0]
    run.transport(shirt, start_s=0, duration=5)  # still running at tick 2
    plan = _print_with_ink_from(run, mini_factory.warehouse)
    run.run(2)
    assert _failed_reasons(run, plan) == []


def test_part_not_at_origin_in_a_deadlock_fails_after_one_report(mini_factory):
    run = _Run(mini_factory)
    shirt = sorted(mini_factory.shirts, key=lambda s: s.identification)[0]
    plan = run.print_(
        shirt, start_s=0, duration=1
    )  # the shirt never reaches the printer
    run.run(5)
    run.run(6)
    assert _failed_reasons(run, plan) == [BlockingReason.PART_NOT_AT_ORIGIN]
    assert len([e for e in run.feedback.events if e[0] == "deadlock"]) == 1


def test_a_full_storage_in_a_deadlock_fails(mini_factory):
    run = _Run(mini_factory)
    first, second = sorted(mini_factory.shirts, key=lambda s: s.identification)
    run.transport(first, start_s=0, duration=2)  # fills the printer's one-place buffer
    blocked = run.transport(second, start_s=1, duration=2)
    run.run(20)
    assert _failed_reasons(run, blocked) == [BlockingReason.STORAGE_FULL]
