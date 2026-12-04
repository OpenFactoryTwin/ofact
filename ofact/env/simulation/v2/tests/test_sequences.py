# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the planned order per entity and the execution policy.

Example:
    pytest -q ofact/env/simulation/v2/tests/test_sequences.py
"""

from ofact.env.simulation.v2.policy import ExecutionPolicy, FailurePolicy
from ofact.env.simulation.v2.sequences import EntitySequences

AGV = "agv"


def _sequences(started=()):
    return EntitySequences(is_started=lambda member: member in started)


def test_members_are_ordered_by_priority():
    sequences = _sequences()
    sequences.insert(AGV, "b", priority=(2, 1))
    sequences.insert(AGV, "a", priority=(1, 2))
    assert sequences.members(AGV) == ["a", "b"]


def test_new_member_is_never_inserted_before_a_started_one():
    sequences = _sequences(started={"running"})
    sequences.insert(AGV, "running", priority=(5, 1))
    sequences.insert(AGV, "earlier", priority=(1, 2))
    assert sequences.members(AGV) == ["running", "earlier"]


def test_head_has_no_predecessor_follower_has_one():
    sequences = _sequences()
    sequences.insert(AGV, "a", priority=(1, 1))
    sequences.insert(AGV, "b", priority=(2, 2))
    assert (sequences.is_head(AGV, "a"), sequences.has_predecessor(AGV, "b")) == (
        True,
        True,
    )


def test_removing_the_head_reports_a_head_change():
    sequences = _sequences()
    sequences.insert(AGV, "a", priority=(1, 1))
    sequences.insert(AGV, "b", priority=(2, 2))
    assert (sequences.remove(AGV, "a"), sequences.is_head(AGV, "b")) == (True, True)


def test_removing_a_follower_keeps_the_head():
    sequences = _sequences()
    sequences.insert(AGV, "a", priority=(1, 1))
    sequences.insert(AGV, "b", priority=(2, 2))
    assert sequences.remove(AGV, "b") is False


def test_replacement_takes_over_the_position():
    sequences = _sequences()
    sequences.insert(AGV, "failed", priority=(1, 1))
    sequences.insert(AGV, "b", priority=(2, 2))
    sequences.replace(AGV, "failed", "new")
    assert sequences.members(AGV) == ["new", "b"]


def test_failure_policy_override_applies_to_its_resource_only():
    policy = ExecutionPolicy(failure_policy_overrides={AGV: FailurePolicy.HOLD})
    assert (policy.failure_policy_for(AGV), policy.failure_policy_for("printer")) == (
        FailurePolicy.HOLD,
        FailurePolicy.ADVANCE,
    )
