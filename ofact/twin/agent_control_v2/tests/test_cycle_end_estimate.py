# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the end of a planning cycle of an OrderAgent (ADR 0045).

A refused cycle sleeps until capacity can be free (ADR 0029); after every cycle an Order
that holds a carrier sends its new release estimate to the carrier's agent.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_cycle_end_estimate.py
"""

import asyncio
import json
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import ofact.twin.agent_control_v2.behaviours.order as order_behaviour


class _State:
    def __init__(self):
        self.agent = SimpleNamespace(
            name="order_agent",
            jid="order_agent@localhost",
            time_provider=SimpleNamespace(tick_duration=timedelta(seconds=1)),
        )
        self.sent = []

    async def send(self, message):
        self.sent.append(message)


def _end_cycle(record, monkeypatch, refused=True, retry_ticks=None):
    monkeypatch.setattr(order_behaviour, "_binding_release_tick", lambda *_: 777)
    state, wake_ups = _State(), []
    config = SimpleNamespace(retry_shift=timedelta(minutes=1))
    asyncio.run(
        order_behaviour._on_cycle_end(
            state, record, refused, config, 100, retry_ticks or {}, wake_ups.append
        )
    )
    return state, wake_ups


def _record(carrier: bool):
    return SimpleNamespace(
        order_id=uuid4(),
        next_request_tick=-1,
        carrier_id=7 if carrier else None,
        carrier_agent_id="agv_agent@localhost" if carrier else None,
    )


def test_an_order_with_a_carrier_sends_its_new_estimate(monkeypatch):
    state, _ = _end_cycle(_record(carrier=True), monkeypatch)
    assert [str(m.to) for m in state.sent] == ["agv_agent@localhost"]
    assert json.loads(state.sent[0].body)["release_tick"] == 777


def test_an_awarded_cycle_sends_the_estimate_without_a_wake_up(monkeypatch):
    record = _record(carrier=True)
    state, wake_ups = _end_cycle(record, monkeypatch, refused=False)
    assert len(state.sent) == 1 and wake_ups == []
    assert record.next_request_tick == -1


def test_an_order_without_a_carrier_sends_nothing(monkeypatch):
    state, _ = _end_cycle(_record(carrier=False), monkeypatch)
    assert state.sent == []


def test_the_order_sleeps_until_the_named_retry_tick(monkeypatch):
    record = _record(carrier=True)
    _, wake_ups = _end_cycle(record, monkeypatch, retry_ticks={1: 900})
    assert record.next_request_tick == 900
    assert wake_ups[0].wake_self_at_tick == 900
