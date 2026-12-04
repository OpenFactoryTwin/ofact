# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the pytest module for the ListenAndRegisterMessages mailbox guard.

SPADE delivers incoming messages into the *parent FSM behaviour's* queue and
delegates only ``receive`` to the states (the state's own queue is re-created
empty by ``set_agent`` on every FSM step). The state's guard must therefore
probe the delegated ``receive``, not ``mailbox_size()`` which reads the
state's own always-empty queue.

Usage example::

    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control_v2/tests/test_listen_and_register_messages.py -q
"""

import asyncio

import ofact.settings

# Pre-existing env import block: v2's agent base reads XMPP/TIME/CONTACT settings
# at import/instantiation time. Stub them BEFORE importing the state so no
# XMPP server is required (same pattern as test_release_behaviours.py).
for _name, _default in {
    "XMPP_ALL_AGENTS_PASSWORD": "test",
    "XMPP_SERVER_IP_ADDRESS": "127.0.0.1",
    "CONTACT_PROVIDER_KIND": "rest",
    "CONTACT_PROVIDER_PORT": 0,
    "CONTACT_PROVIDER_URL": "localhost",
    "TIME_PROVIDER_KIND": "test",
    "TIME_PROVIDER_PORT": 0,
    "TIME_PROVIDER_URL": "localhost",
    "TIME_PROVIDER_TIMEOUT": 1,
}.items():
    if not hasattr(ofact.settings, _name):
        setattr(ofact.settings, _name, _default)

from pydantic import BaseModel  # noqa: E402

from ofact.twin.agent_control_v2.states.common import (  # noqa: E402
    ListenAndRegisterMessages,
)
from ofact.twin.agent_control_v2.utils.messaging_models import Refusal  # noqa: E402


# ----------------------------
# Test helpers (collaborator stubs only)
# ----------------------------


class _Message:
    """Minimal spade.Message stand-in: body + performative metadata."""

    def __init__(self, body: str, performative: str):
        self.body = body
        self.metadata = {"performative": performative}


class _CFPBody(BaseModel):
    """Body model for the queued negotiation messages."""

    cfp_id: str


class _NegotiationProgressRecorder:
    """Records the negotiation_progress calls the state performs."""

    def __init__(self):
        self.records = []
        self.proposals = []
        self.decisions = []
        self.refusals = []

    def add_record(self, body, is_initiator):
        self.records.append((body, is_initiator))

    def add_proposal(self, body):
        self.proposals.append(body)

    def set_proposal_decision(self, cfp_id, jid, accepted=True):
        self.decisions.append((cfp_id, jid, accepted))

    def add_refusal(self, cfp_id, sender_id, reason, retry_after_tick=None):
        self.refusals.append((cfp_id, sender_id, reason))


class _FakeAgent:
    """Agent stand-in: negotiation progress + knowledge base only."""

    def __init__(self):
        self.name = "order_agent_test"
        self.jid = "order_agent_test@localhost"
        self.negotiation_progress = _NegotiationProgressRecorder()
        self._kb = {}

    def set(self, key, value):
        self._kb[key] = value

    def get(self, key):
        return self._kb.get(key)


class _FakeFsmBehaviour:
    """Stand-in for the parent spade FSMBehaviour.

    Holds the queue SPADE actually delivers into and mirrors spade's
    ``receive`` semantics: non-blocking ``get_nowait`` for falsy timeouts,
    ``wait_for`` with ``TimeoutError -> None`` otherwise.
    """

    def __init__(self, messages):
        self.queue = asyncio.Queue()
        for msg in messages:
            self.queue.put_nowait(msg)

    async def receive(self, timeout=None):
        if timeout:
            try:
                return await asyncio.wait_for(self.queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                return None
        try:
            return self.queue.get_nowait()
        except asyncio.QueueEmpty:
            return None


def _make_state(agent, messages, next_state="NEXT"):
    """Build the real state bound like spade does at runtime.

    Emulates what ``FSMBehaviour._run`` does per step: the state gets an
    agent, a fresh (empty) own queue, and the parent's ``receive`` delegated.
    """
    state = ListenAndRegisterMessages(expected_body_cls=_CFPBody, next_state=next_state)
    state.agent = agent
    state.queue = asyncio.Queue()
    parent = _FakeFsmBehaviour(messages)
    state.receive = parent.receive
    return state, parent


def _cfp_message(cfp_id):
    return _Message(_CFPBody(cfp_id=cfp_id).model_dump_json(), "cfp")


# =============================
# Guard probes the delegated receive, not the state's own queue
# =============================


def test_consumes_message_waiting_in_parent_fsm_queue():
    """A message delivered into the FSM queue must be consumed and registered."""
    agent = _FakeAgent()
    state, parent = _make_state(agent, [_cfp_message("cfp-1")])

    asyncio.run(state.run())

    assert len(agent.negotiation_progress.records) == 1
    assert agent.negotiation_progress.records[0][1] is False
    assert parent.queue.qsize() == 0
    assert state.next_state == "NEXT"


def test_empty_fsm_queue_goes_to_next_state():
    """Without messages the state transitions on without touching progress."""
    agent = _FakeAgent()
    state, parent = _make_state(agent, [])

    asyncio.run(state.run())

    assert agent.negotiation_progress.records == []
    assert agent.negotiation_progress.proposals == []
    assert state.next_state == "NEXT"


def test_drains_all_messages_from_parent_fsm_queue():
    """All queued messages are consumed in order before transitioning."""
    agent = _FakeAgent()
    state, parent = _make_state(agent, [_cfp_message("cfp-1"), _cfp_message("cfp-2")])

    asyncio.run(state.run())

    consumed_ids = [body.cfp_id for body, _ in agent.negotiation_progress.records]
    assert consumed_ids == ["cfp-1", "cfp-2"]
    assert parent.queue.qsize() == 0


def test_unparsable_body_is_skipped_not_stuck():
    """A malformed message takes the warning path; the drain continues."""
    agent = _FakeAgent()
    broken = _Message("{not valid json}", "cfp")
    state, parent = _make_state(agent, [broken, _cfp_message("cfp-2")])

    asyncio.run(state.run())

    consumed_ids = [body.cfp_id for body, _ in agent.negotiation_progress.records]
    assert consumed_ids == ["cfp-2"]
    assert parent.queue.qsize() == 0
    assert state.next_state == "NEXT"


def test_drain_does_not_wait_for_further_messages():
    """Draining reads only queued messages; it never waits on an empty queue."""
    agent = _FakeAgent()
    state, parent = _make_state(agent, [_cfp_message("cfp-1"), _cfp_message("cfp-2")])
    timeouts = []

    async def receive(timeout=None):
        timeouts.append(timeout)
        return await parent.receive(timeout=timeout)

    state.receive = receive
    asyncio.run(state.run())

    assert not any(timeouts)


def test_refuse_message_is_registered_as_refusal():
    """A refuse is registered with its reason, whatever body the state expects."""
    agent = _FakeAgent()
    cfp_id = "8b3e7c1e-5d0a-4f43-9a3e-0d1f2b3c4d5e"
    refuse = _Message(
        Refusal(
            cfp_id=cfp_id, sender_id="ra@localhost", reason="no_slot"
        ).model_dump_json(),
        "refuse",
    )
    state, _ = _make_state(agent, [refuse])
    asyncio.run(state.run())
    assert [(str(c), s, r) for c, s, r in agent.negotiation_progress.refusals] == [
        (cfp_id, "ra@localhost", "no_slot")
    ]


def test_binding_estimate_is_handed_to_the_agent():
    from uuid import uuid4

    from ofact.twin.agent_control_v2.utils.messaging_models import BindingEstimate

    class _CarrierAgent(_FakeAgent):
        def __init__(self):
            super().__init__()
            self.estimates = []

        def update_binding_estimate(self, order_id, carrier_id, release_tick):
            self.estimates.append((order_id, carrier_id, release_tick))

    agent = _CarrierAgent()
    order_id = uuid4()
    message = _Message(
        BindingEstimate(
            order_id=order_id, carrier_id=7, release_tick=420, sender_id="oa@localhost"
        ).model_dump_json(),
        "inform",
    )
    message.metadata["ontology"] = "PLAN"
    state, _ = _make_state(agent, [message])
    asyncio.run(state.run())
    assert agent.estimates == [(order_id, 7, 420)]
