# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the next wake tick of the ResourceAgent (T-0275).

A booking whose planned start is already past (e.g. delayed by a repair) must not
wake the agent every tick; the start notice of the simulation execution wakes it.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_resource_wake_tick.py
"""

from types import SimpleNamespace

from ofact.twin.agent_control_v2.agent_context.resource import (
    LocalSchedule,
    TimeWindow,
)
from ofact.twin.agent_control_v2.behaviours.resource import _ReportState


def _report_state(*bookings, simulated=True):
    schedule = LocalSchedule("resource_agent")
    for cfp_id, start, end in bookings:
        schedule.book_time_window(cfp_id, TimeWindow(start=start, end=end))
    state = _ReportState(next_state="IDLE", add_tick_request_fn=lambda request: None)
    change_handler = SimpleNamespace(submit=lambda *args: None) if simulated else None
    state.agent = SimpleNamespace(
        local_schedules={"resource": schedule}, change_handler=change_handler
    )
    return state


def test_a_past_planned_start_does_not_wake_every_tick():
    state = _report_state(("cfp_late", 100, 160))

    assert state._next_event_tick(now=500) == -1


def test_a_future_planned_start_still_wakes_the_agent():
    state = _report_state(("cfp_late", 100, 160), ("cfp_next", 600, 660))

    assert state._next_event_tick(now=500) == 600


def test_without_simulation_a_past_start_wakes_the_next_tick():
    state = _report_state(("cfp_late", 100, 160), simulated=False)

    assert state._next_event_tick(now=500) == 501
