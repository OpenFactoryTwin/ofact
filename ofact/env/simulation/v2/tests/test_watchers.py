# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the WatcherIndex (T-0096).

Example:
    pytest -q ofact/env/simulation/v2/tests/test_watchers.py
"""

from ofact.env.simulation.v2.watchers import WatcherIndex

KEY, OTHER = ("resource", "agv"), ("storage", "printer", "t_shirt")


def test_pop_returns_waiter_with_highest_priority():
    watchers = WatcherIndex()
    watchers.register(KEY, "late", priority=(20, 1))
    watchers.register(KEY, "early", priority=(10, 2))
    assert watchers.pop(KEY) == "early"


def test_equal_planned_start_is_ordered_by_submission_sequence():
    watchers = WatcherIndex()
    watchers.register(KEY, "second", priority=(10, 2))
    watchers.register(KEY, "first", priority=(10, 1))
    assert watchers.pop(KEY) == "first"


def test_pop_returns_one_waiter_per_call():
    watchers = WatcherIndex()
    watchers.register(KEY, "a", priority=(1, 1))
    watchers.register(KEY, "b", priority=(2, 2))
    assert [watchers.pop(KEY), watchers.pop(KEY), watchers.pop(KEY)] == ["a", "b", None]


def test_new_registration_replaces_earlier_wait():
    watchers = WatcherIndex()
    watchers.register(KEY, "a", priority=(1, 1))
    watchers.register(OTHER, "a", priority=(1, 1))
    assert (watchers.pop(KEY), watchers.waiting_on("a")) == (None, OTHER)


def test_unregistered_waiter_is_skipped():
    watchers = WatcherIndex()
    watchers.register(KEY, "a", priority=(1, 1))
    watchers.register(KEY, "b", priority=(2, 2))
    watchers.unregister("a")
    assert watchers.pop(KEY) == "b"


def test_length_counts_waiting_process_executions():
    watchers = WatcherIndex()
    watchers.register(KEY, "a", priority=(1, 1))
    watchers.register(OTHER, "b", priority=(1, 2))
    watchers.unregister("a")
    assert len(watchers) == 1
