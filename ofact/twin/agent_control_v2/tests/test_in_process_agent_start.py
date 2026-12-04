# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the in-process agent start and wake on message (T-0092).

Real SPADE agents are started without an XMPP server (ADR 0019).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_in_process_agent_start.py
"""

import asyncio
from datetime import datetime
from itertools import count

import pytest

from spade.behaviour import CyclicBehaviour, OneShotBehaviour
from spade.message import Message
from spade.template import Template

import ofact.twin.agent_control_v2.agents.basic as basic
from ofact.twin.agent_control_v2.utils.contact_provider import InProcessDirectory
from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
from ofact.twin.agent_control_v2.utils.time_provider import TickRequest

_ids = count()


class _Agent(basic.DigitalTwinAgent):
    def copy(self):
        return self


class _Collect(CyclicBehaviour):
    def __init__(self, inbox):
        super().__init__()
        self.inbox = inbox

    async def run(self):
        msg = await self.receive(timeout=1)
        if msg is not None:
            self.inbox.append(msg.body)


class _SendOnce(OneShotBehaviour):
    def __init__(self, msg, errors):
        super().__init__()
        self.msg = msg
        self.errors = errors

    async def run(self):
        try:
            await self.send(self.msg)
        except RuntimeError as error:
            self.errors.append(error)


@pytest.fixture
def in_process(monkeypatch):
    monkeypatch.setattr(basic, "TIME_PROVIDER_KIND", "in-process")
    monkeypatch.setattr(basic, "CONTACT_PROVIDER_KIND", "in-process")
    SimulationClock(datetime(2025, 7, 4, 7)).activate()
    InProcessDirectory().activate()
    yield
    SimulationClock.deactivate()
    InProcessDirectory.deactivate()


def _name(prefix: str) -> str:
    return f"{prefix}{next(_ids)}"


def _jid(agent) -> str:
    return str(agent.jid)


def test_agent_starts_and_stops_without_xmpp(in_process):
    agent = _Agent(_name("solo"))

    async def scenario():
        await agent.start()
        alive = agent.is_alive()
        await agent.stop()
        return alive, agent.is_alive()

    assert asyncio.run(scenario()) == (True, False)


def test_message_reaches_only_matching_behaviour(in_process):
    sender, receiver = _Agent(_name("snd")), _Agent(_name("rcv"))
    matching, other = [], []

    async def scenario():
        receiver.add_behaviour(_Collect(matching), Template(metadata={"kind": "a"}))
        receiver.add_behaviour(_Collect(other), Template(metadata={"kind": "b"}))
        await receiver.start()
        await sender.start()
        msg = Message(to=_jid(receiver), body="hello", metadata={"kind": "a"})
        sender.add_behaviour(_SendOnce(msg, []))
        await asyncio.sleep(0.05)
        await sender.stop()
        await receiver.stop()

    asyncio.run(scenario())
    assert (matching, other) == (["hello"], [])


def test_message_to_agent_outside_process_fails_fast(in_process):
    sender = _Agent(_name("snd"))
    errors = []

    async def scenario():
        await sender.start()
        msg = Message(to="nobody@localhost", body="lost")
        sender.add_behaviour(_SendOnce(msg, errors))
        await asyncio.sleep(0.05)
        await sender.stop()

    asyncio.run(scenario())
    assert len(errors) == 1


def test_dispatched_message_wakes_waiting_agent_in_current_tick(in_process):
    receiver = _Agent(_name("rcv"))

    async def scenario():
        waiting = receiver.time_provider.await_tick(
            TickRequest(_jid(receiver), wake_self_at_tick=50)
        )
        receiver.dispatch(Message(to=_jid(receiver), body="wake up"))
        return await waiting

    assert asyncio.run(scenario()) == 0


def test_agent_with_other_time_provider_is_not_in_process(monkeypatch):
    monkeypatch.setattr(basic, "TIME_PROVIDER_KIND", "test")
    assert _Agent(_name("xmpp")).in_process is False
