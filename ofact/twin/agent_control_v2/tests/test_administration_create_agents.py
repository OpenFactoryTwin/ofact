# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is a test module for the agent administration start path.

Usage example:
    pytest ofact/twin/agent_control_v2/tests/test_administration_create_agents.py -q
"""

import asyncio
from unittest.mock import patch

from ofact.twin.agent_control_v2.administration import create_agents


class _FakeBehaviour:
    is_running = True


class _FakeAgent:
    def __init__(self, name):
        self.name = name

    def is_alive(self):
        return True

    @property
    def behaviours(self):
        return [_FakeBehaviour()]


def test_create_agents_starts_every_agent_exactly_once():
    """spade.start_agents must be called once with all agents, not twice.

    A second start re-runs spade's setup() and duplicates every wired
    behaviour (observed live: OPA count behav 4 -> 8, 'Agent was
    instantiated' 2x per jid).
    """
    agents = {"OrderPoolAgent": [_FakeAgent("a1"), _FakeAgent("a2")]}

    with (
        patch("spade.start_agents", new_callable=_StartRecorder) as recorder,
        patch("ofact.twin.agent_control_v2.administration._wait_for_behaviours_ready"),
    ):
        result = asyncio.run(create_agents(agents))

    assert recorder.calls == [
        [agent for agent_list in agents.values() for agent in agent_list]
    ]
    assert result == [agent for agent_list in agents.values() for agent in agent_list]


class _StartRecorder:
    """Callable stand-in for spade.start_agents recording its arguments."""

    def __init__(self):
        self.calls = []

    def __call__(self, agent_list):
        self.calls.append(list(agent_list))
        return asyncio.sleep(0)
