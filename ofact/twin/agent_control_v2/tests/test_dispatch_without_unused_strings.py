# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the in-process message dispatch of a DigitalTwinAgent (E-026 T-0244).

The message reaches the same behaviours as with SPADE; log strings and message traces
are only built when debug logging of ``spade.Agent`` is enabled.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_dispatch_without_unused_strings.py
"""

import logging
from types import SimpleNamespace

from ofact.twin.agent_control_v2.agents.basic import DigitalTwinAgent


class _Behaviour:
    def __init__(self, matches: bool):
        self.matches = matches

    def match(self, msg) -> bool:
        return self.matches

    async def enqueue(self, msg) -> None:
        pass


class _Message:
    def __init__(self):
        self.rendered = 0

    def __str__(self):
        self.rendered += 1
        return "message"


class _Traces:
    def __init__(self):
        self.entries = []

    def append(self, event, category=None):
        self.entries.append(category)


def _agent(behaviours):
    submitted = []

    def submit(coroutine):
        coroutine.close()
        submitted.append(coroutine)
        return coroutine

    return SimpleNamespace(
        in_process=True,
        behaviours=behaviours,
        submit=submit,
        traces=_Traces(),
        time_provider=SimpleNamespace(wake_now=lambda: None),
        submitted=submitted,
    )


def test_only_matching_behaviours_get_the_message():
    agent = _agent([_Behaviour(True), _Behaviour(False), _Behaviour(True)])
    tasks = DigitalTwinAgent.dispatch(agent, _Message())
    assert len(tasks) == 2


def test_without_debug_no_string_and_no_trace_is_built():
    agent, message = _agent([_Behaviour(True)]), _Message()
    logging.getLogger("spade.Agent").setLevel(logging.WARNING)
    DigitalTwinAgent.dispatch(agent, message)
    assert message.rendered == 0 and agent.traces.entries == []


def test_with_debug_the_message_is_logged_and_traced(caplog):
    agent, message = _agent([_Behaviour(True)]), _Message()
    with caplog.at_level(logging.DEBUG, logger="spade.Agent"):
        DigitalTwinAgent.dispatch(agent, message)
    assert "Got message: message" in caplog.text
    assert len(agent.traces.entries) == 1
