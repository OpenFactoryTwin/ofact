# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the agents' planning against working times (ADR 0055).

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_working_time_planning.py
"""

import pytest

from ofact.env.simulation.v2.policy import WorkingTimeStart
from ofact.env.simulation.v2.working_times import WorkingTimeCalendar
from ofact.twin.agent_control_v2.agent_context.resource import (
    LocalSchedule,
    TimeWindow,
)
from ofact.twin.agent_control_v2.config.agent_config import (
    Commitment,
    TimePreference,
)
from ofact.twin.agent_control_v2.services.availability_check import (
    _within_working_times,
)
from ofact.twin.agent_control_v2.services.working_time_planning import (
    WorkingTimePlanning,
)


@pytest.fixture(autouse=True)
def _planning():
    # working time until 100, blocked 100..200; 5 ticks overtime
    WorkingTimePlanning(
        WorkingTimeCalendar({"printer": [(100, 200)]}), WorkingTimeStart.MAJORITY, 5
    ).activate()
    yield
    WorkingTimePlanning.deactivate()


def _window(start, duration, resource="printer"):
    return _within_working_times(
        TimeWindow(start=start, end=start + duration),
        resource,
        LocalSchedule("printer_agent"),
        1000,
        duration,
        TimePreference.ASAP,
        Commitment.ESTIMATE,
    )


def test_a_window_mostly_after_the_working_time_moves_to_the_next_one():
    assert _window(90, 40) == TimeWindow(start=200, end=240)


def test_a_window_mostly_inside_spans_the_pause():
    # 30 until 100, 5 overtime, pause until 200, 5 left
    assert _window(70, 40) == TimeWindow(start=70, end=205)


def test_a_window_inside_the_working_time_stays():
    assert _window(10, 40) == TimeWindow(start=10, end=50)


def test_a_resource_without_working_times_keeps_its_window():
    assert _window(90, 40, resource="other") == TimeWindow(start=90, end=130)


def test_without_working_times_the_planning_is_unchanged():
    WorkingTimePlanning.deactivate()

    assert _window(90, 40) == TimeWindow(start=90, end=130)
