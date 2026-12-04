# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the pytest module for the participant states (T-0085/M2).

Regression tests for the participant side of the CFP workflow in
``states/participant.py``. ``EvaluateCFPs`` crashed on every non-deferred
decision because its logging lines read ``record.subject``, an attribute that
``NegotiationRecord`` does not have (it is ``record.cfp.subject``), killing
every ``OrderCFPResponder`` behaviour before ``accept_cfp`` could run — the
proven root cause of the "no proposal ever accepted" loop in the live t_shirt
v2 run of 2026-10-26. ``BuildProposals`` used an outdated API
(``negotiation_record`` instead of ``negotiation_progress``,
``record.pe_cfp`` instead of ``record.cfp``, tuple iteration instead of
``dict.items()``). One behaviour per test; real states driven with a
lightweight agent stub and a real ``NegotiationProgress``.

Usage example::

    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control_v2/tests/test_participant_states.py -q
"""

import asyncio

from spade.message import Message
from uuid import uuid4

import pytest
import ofact.settings

# Pre-existing env import block: v2 modules read XMPP/TIME/CONTACT settings at
# import time and conftest only patches setup_dual_logger. Stub the settings
# BEFORE importing the states so no server is required.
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

from ofact.twin.agent_control_v2.agent_context.shared import (  # noqa: E402
    NegotiationProgress,
)
from ofact.twin.agent_control_v2.states.participant import (  # noqa: E402
    BuildProposals,
    EvaluateCFPs,
    ProcessProposalDecisions,
    SendProposals,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (  # noqa: E402
    EntityRequestCFP,
    EntityRequestProposal,
)


def _make_cfp():
    """Build an entity-supply CFP as the live OrderPoolAgent does."""
    return EntityRequestCFP(
        subject="release_order",
        cfp_id=uuid4(),
        sender_id="test_opa@localhost",
        deadline_tick=999_999,
        target_location="",
    )


def _make_proposal(cfp):
    """Build the proposal a participant's ``build_proposal_fn`` returns."""
    return EntityRequestProposal(
        proposal_id=uuid4(),
        sender_id="test_oa@localhost",
        cfp_id=cfp.cfp_id,
        delivery_tick=1,
    )


def _add_received_cfp(agent, cfp):
    """Register an externally received CFP as a participant record."""
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    return agent.negotiation_progress.get_record(cfp.cfp_id)


class _FakeTimeProvider:
    """Exposes a fixed ``current_tick``."""

    def __init__(self, current_tick=0):
        self.current_tick = current_tick


class _TraceSink:
    """Discards spade trace entries."""

    def append(self, *args, **kwargs):
        pass


class _RecordingContainer:
    """Stands in for spade's container; records outgoing messages."""

    def __init__(self, agent):
        self._agent = agent

    async def send(self, msg, behaviour):
        self._agent.sent_messages.append(msg)


class _FakeParticipantAgent:
    """Minimal participant stand-in with a real ``NegotiationProgress``."""

    def __init__(self, current_tick=0):
        self.name = "test_oa"
        self.jid = "test_oa@localhost"
        self.negotiation_progress = NegotiationProgress(owner_agent_id=self.name)
        self.time_provider = _FakeTimeProvider(current_tick)
        self.sent_messages = []
        self.container = _RecordingContainer(self)
        self.traces = _TraceSink()


def _run(state, agent):
    """Bind ``agent`` to ``state`` and run it once; return ``state``."""
    state.agent = agent
    asyncio.run(state.run())
    return state


# =====================================================================================================================
# EvaluateCFPs
# =====================================================================================================================


def test_evaluate_cfps_accepts_cfp_and_transitions_to_build():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    _add_received_cfp(agent, cfp)

    state = _run(
        EvaluateCFPs(
            primary_state="BUILD",
            secondary_state="IDLE",
            add_tick_request_fn=lambda t: None,
        ),
        agent,
    )

    record = agent.negotiation_progress.get_record(cfp.cfp_id)
    assert record.accepted is True
    assert state.next_state == "BUILD"


def test_evaluate_cfps_skips_already_accepted_cfp():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    _add_received_cfp(agent, cfp)
    agent.negotiation_progress.accept_cfp(cfp.cfp_id)
    evaluated = []

    _run(
        EvaluateCFPs(
            primary_state="BUILD",
            secondary_state="IDLE",
            add_tick_request_fn=lambda t: None,
            eval_fn=lambda c: evaluated.append(c) or False,
        ),
        agent,
    )

    assert evaluated == []


def test_evaluate_cfps_sends_refusal_for_rejected_cfp():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    _add_received_cfp(agent, cfp)

    _run(
        EvaluateCFPs(
            primary_state="BUILD",
            secondary_state="IDLE",
            add_tick_request_fn=lambda t: None,
            eval_fn=lambda c: False,
        ),
        agent,
    )

    assert [m.metadata["performative"] for m in agent.sent_messages] == ["refuse"]


def test_evaluate_cfps_rejects_cfp_and_transitions_to_idle():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    _add_received_cfp(agent, cfp)

    state = _run(
        EvaluateCFPs(
            primary_state="BUILD",
            secondary_state="IDLE",
            add_tick_request_fn=lambda t: None,
            eval_fn=lambda cfp: False,
        ),
        agent,
    )

    with pytest.raises(KeyError):
        agent.negotiation_progress.get_record(cfp.cfp_id)
    assert state.next_state == "IDLE"


def test_evaluate_cfps_defers_cfp_and_registers_deadline_wakeup():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    _add_received_cfp(agent, cfp)
    tick_requests = []

    state = _run(
        EvaluateCFPs(
            primary_state="BUILD",
            secondary_state="IDLE",
            add_tick_request_fn=tick_requests.append,
            eval_fn=lambda cfp: None,
        ),
        agent,
    )

    record = agent.negotiation_progress.get_record(cfp.cfp_id)
    assert record.accepted is None
    assert [t.wake_self_at_tick for t in tick_requests] == [cfp.deadline_tick]
    assert state.next_state == "IDLE"


def test_evaluate_cfps_without_records_transitions_to_idle():
    agent = _FakeParticipantAgent()

    state = _run(
        EvaluateCFPs(
            primary_state="BUILD",
            secondary_state="IDLE",
            add_tick_request_fn=lambda t: None,
        ),
        agent,
    )

    assert state.next_state == "IDLE"


# =====================================================================================================================
# BuildProposals
# =====================================================================================================================


def test_build_proposals_stores_proposal_for_accepted_cfp():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    record = _add_received_cfp(agent, cfp)
    agent.negotiation_progress.accept_cfp(cfp.cfp_id)

    built = []
    state = _run(
        BuildProposals(
            next_state="SEND",
            build_proposal_fn=lambda c: built.append(c) or _make_proposal(c),
        ),
        agent,
    )

    assert built == [cfp]
    assert list(record.proposals.keys()) == ["test_oa@localhost"]
    assert state.next_state == "SEND"


def test_build_proposals_skips_unaccepted_cfp():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    record = _add_received_cfp(agent, cfp)

    state = _run(
        BuildProposals(next_state="SEND", build_proposal_fn=_make_proposal), agent
    )

    assert record.proposals == {}
    assert state.next_state == "SEND"


def test_build_proposals_skips_cfp_with_existing_proposal():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    record = _add_received_cfp(agent, cfp)
    agent.negotiation_progress.accept_cfp(cfp.cfp_id)
    record.proposals["test_oa@localhost"] = None  # placeholder, count matters

    state = _run(
        BuildProposals(next_state="SEND", build_proposal_fn=_make_proposal), agent
    )

    assert len(record.proposals) == 1  # no second proposal built
    assert state.next_state == "SEND"


# =====================================================================================================================
# SendProposals
# =====================================================================================================================


def test_send_proposals_sends_built_proposal_to_initiator():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    record = _add_received_cfp(agent, cfp)
    agent.negotiation_progress.accept_cfp(cfp.cfp_id)
    agent.negotiation_progress.add_proposal(_make_proposal(cfp))

    state = _run(SendProposals(next_state="IDLE"), agent)

    assert len(agent.sent_messages) == 1
    assert str(agent.sent_messages[0].to) == "test_opa@localhost"
    assert record.proposals["test_oa@localhost"].sent is True
    assert state.next_state == "IDLE"


def test_send_proposals_skips_proposal_already_sent():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    record = _add_received_cfp(agent, cfp)
    agent.negotiation_progress.accept_cfp(cfp.cfp_id)
    agent.negotiation_progress.add_proposal(_make_proposal(cfp))
    record.proposals["test_oa@localhost"].sent = True

    state = _run(SendProposals(next_state="IDLE"), agent)

    assert agent.sent_messages == []
    assert state.next_state == "IDLE"


def test_process_proposal_decisions_sends_messages_of_the_reject_hook():
    agent = _FakeParticipantAgent()
    cfp = _make_cfp()
    _add_received_cfp(agent, cfp)
    proposal = _make_proposal(cfp)
    agent.negotiation_progress.add_proposal(proposal)
    agent.negotiation_progress.set_proposal_decision(
        cfp.cfp_id, proposal.sender_id, accepted=False
    )
    cancel = Message(to="sub_supplier@localhost")
    cancel.set_metadata("performative", "cancel")

    _run(
        ProcessProposalDecisions(
            on_accept_fn=lambda c, p: None,
            next_state="IDLE",
            on_reject_fn=lambda c, p: [cancel],
        ),
        agent,
    )

    assert [m.metadata["performative"] for m in agent.sent_messages] == ["cancel"]


def test_process_proposal_decisions_passes_withdrawn_awards_to_the_cancel_hook():
    agent = _FakeParticipantAgent()
    cfp_id = uuid4()
    agent.negotiation_progress.add_cancellation(cfp_id)
    cancelled = []

    _run(
        ProcessProposalDecisions(
            on_accept_fn=lambda c, p: None,
            next_state="IDLE",
            on_cancel_fn=lambda c: cancelled.append(c),
        ),
        agent,
    )

    assert cancelled == [cfp_id]
