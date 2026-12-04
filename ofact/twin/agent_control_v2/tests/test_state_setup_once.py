# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that an FSM state is set up once, not on every step (E-026 T-0243).

SPADE's ``FSMBehaviour._run`` calls ``state.set_agent`` before every step; the state
keeps its queue and done event after the first call and is only marked running again.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_state_setup_once.py
"""

import asyncio
from types import SimpleNamespace

from ofact.twin.agent_control_v2.states.basic import LinearState


class _Step(LinearState):
    async def run(self):
        self._goto_next()


def _agent():
    return SimpleNamespace(loop=asyncio.new_event_loop(), presence=None, web=None)


def test_the_second_step_keeps_queue_and_done_event():
    state, agent = _Step("next"), _agent()
    state.set_agent(agent)
    queue, done = state.queue, state._is_done
    done.clear()  # end of the first step
    state.set_agent(agent)
    assert state.queue is queue and state._is_done is done
    assert done.is_set()


def test_another_agent_sets_the_state_up_again():
    state = _Step("next")
    state.set_agent(_agent())
    queue = state.queue
    other = _agent()
    state.set_agent(other)
    assert state.agent is other and state.queue is not queue
