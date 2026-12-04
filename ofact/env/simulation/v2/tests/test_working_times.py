# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the working time calendar (ADR 0055).

Usage example:
    pytest -q ofact/env/simulation/v2/tests/test_working_times.py
"""

import pytest

from ofact.env.simulation.v2.policy import ExecutionPolicy, WorkingTimeStart
from ofact.env.simulation.v2.working_times import WorkingTimeCalendar

# working time 0..100, blocked 100..200, working time from 200
_CALENDAR = WorkingTimeCalendar({"printer": [(100, 200)]})


def test_a_blocked_resource_is_unavailable_until_the_working_time():
    assert _CALENDAR.unavailable_until("printer", 150) == 200
    assert _CALENDAR.unavailable_until("printer", 50) is None
    assert _CALENDAR.unavailable_until("other", 150) is None


@pytest.mark.parametrize(
    "rule, tick, duration, expected",
    [
        # 30 inside, 10 outside: the larger part lies in the working time
        (WorkingTimeStart.MAJORITY, 70, 40, None),
        # 10 inside, 30 outside: wait for the next working time
        (WorkingTimeStart.MAJORITY, 90, 40, 200),
        (WorkingTimeStart.FITS, 70, 40, 200),
        (WorkingTimeStart.FITS, 50, 40, None),
        (WorkingTimeStart.ANY, 90, 40, None),
        # at the begin of a working time waiting cannot help (process > shift)
        (WorkingTimeStart.FITS, 200, 500, None),
    ],
)
def test_the_start_rule_before_the_end_of_a_working_time(
    rule, tick, duration, expected
):
    calendar = WorkingTimeCalendar({"printer": [(0, 200), (300, 400)]})
    shifted = {70: 270, 90: 290, 50: 250, 200: 200}[tick]

    assert calendar.start_wait_until("printer", shifted, duration, rule) == (
        None if expected is None else 400
    )


def test_a_process_runs_into_the_overtime_and_then_pauses():
    # 90 + 40 work: 10 until 100, 5 overtime, pause until 200, 25 left
    assert _CALENDAR.end_with_pauses(["printer"], 90, 40, 5) == 225


def test_a_process_ending_within_the_overtime_does_not_pause():
    assert _CALENDAR.end_with_pauses(["printer"], 90, 14, 5) == 104


def test_a_process_of_a_resource_without_blocked_times_never_pauses():
    assert _CALENDAR.end_with_pauses(["other"], 90, 400, 5) == 490


def test_the_default_policy_is_majority_with_five_minutes_overtime():
    from datetime import timedelta

    policy = ExecutionPolicy()

    assert policy.working_time_start is WorkingTimeStart.MAJORITY
    assert policy.max_overtime == timedelta(minutes=5)
