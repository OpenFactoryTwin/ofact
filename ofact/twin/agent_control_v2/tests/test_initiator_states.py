# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the pytest module for the initiator dispatch state chain (T-0085).

Regression tests for the negotiation-id handover between the dispatch states
``StoreCFP`` → ``LookUpCandidates`` → ``SendCFPs`` and for the receiver-field
consistency towards ``CollectProposals``. ``StoreCFP`` publishes the
negotiation id under the agent-knowledge-base key ``"neg_id"``;
``SendCFPs`` must read the same key (pre-existing bug B1: it read ``"cfp_id"``,
which is never set, so ``Agent.get`` returned ``None`` and
``NegotiationProgress.get_record(None)`` raised ``KeyError(None)`` on every
dispatch). ``LookUpCandidates`` must write the *declared*
``NegotiationRecord.receivers`` field, ``SendCFPs`` must read it (B1b/B1c:
it read the undeclared dynamic ``recipients`` and wrote an undeclared
``sent_to``, making ``CollectProposals`` see an empty receiver set and mark
records ready before any proposal arrived). One behaviour per test; real
states driven with a lightweight agent and contact-provider stub (external
collaborator doing HTTP in production).

Usage example::

    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control_v2/tests/test_initiator_states.py -q
"""

import asyncio
from uuid import uuid4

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
    ProposalStatus,
)
from ofact.twin.agent_control_v2.behaviours.order_pool import (  # noqa: E402
    OrderReleaseSendCFP,
)
from ofact.twin.agent_control_v2.states.initiator import (  # noqa: E402
    CollectProposals,
    DirectAddressing,
    LookUpCandidates,
    SendCFPs,
    SendProposalResponses,
    StoreCFP,
)
from ofact.twin.agent_control_v2.utils.contact_provider import (  # noqa: E402
    Capability,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (  # noqa: E402
    EntityRequestCFP,
    EntityRequestProposal,
)


def _make_cfp():
    """Build a release CFP like ``OrderPoolAgent._build_cfp`` does."""
    return EntityRequestCFP(
        subject="release_order",
        cfp_id=uuid4(),
        sender_id="test_opa@localhost",
        deadline_tick=999_999,
        target_location="",
    )


class _FakeContactProvider:
    """Stand-in for the REST ContactProvider: not set up, finds nobody.

    Reproduces the live-run situation of an OPA without own capabilities:
    ``find_candidates`` raises the not-initialized RuntimeError, which
    ``LookUpCandidates`` swallows into an empty candidate list.
    """

    def supports(self, feature):
        return False

    def find_candidates(self, search):
        raise RuntimeError("ContactProvider not initialized. Call setup() first.")


class _CandidatesContactProvider:
    """Stand-in for a working ContactProvider: resolves preset agent ids."""

    def __init__(self, agent_ids):
        self._agent_ids = list(agent_ids)

    def supports(self, feature):
        return False

    def find_candidates(self, search):
        return [
            Capability(
                agent_id=agent_id,
                capability_type="ENTITY_SUPPLY",
                capability_name=search.capability_name,
            )
            for agent_id in self._agent_ids
        ]


class _FakeContainer:
    """Collects outgoing messages instead of routing them through XMPP."""

    def __init__(self, outbox):
        self._outbox = outbox

    async def send(self, msg, behaviour=None):
        self._outbox.append(msg)


class _FakeTraces:
    """Discards spade message traces."""

    def append(self, msg, category=None):
        pass


class _FakeTimeProvider:
    """Exposes a fixed ``current_tick``."""

    def __init__(self, current_tick=0):
        self.current_tick = current_tick


class _FakeInitiatorAgent:
    """Minimal agent stand-in: shared KB and a real ``NegotiationProgress``."""

    def __init__(self, contact_provider=None, current_tick=0):
        self.name = "test_opa"
        self.jid = "test_opa@localhost"
        self.negotiation_progress = NegotiationProgress(owner_agent_id=self.name)
        self.contact_provider = contact_provider or _FakeContactProvider()
        self.time_provider = _FakeTimeProvider(current_tick)
        self.outbox = []
        self.container = _FakeContainer(self.outbox)
        self.traces = _FakeTraces()
        self._kb = {}

    def set(self, key, value):
        self._kb[key] = value

    def get(self, key):
        return self._kb.get(key)


def _run(state, agent):
    """Bind ``agent`` to ``state`` and run it once; return ``state``."""
    state.agent = agent
    asyncio.run(state.run())
    return state


def test_store_cfp_publishes_negotiation_id_via_agent_knowledge_base():
    agent = _FakeInitiatorAgent()
    cfp = _make_cfp()

    state = _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)

    assert agent.get("neg_id") == cfp.cfp_id
    assert state.next_state == "LOOKUP"


def test_send_cfps_reads_stored_negotiation_id_and_drops_without_recipients():
    agent = _FakeInitiatorAgent()
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    record = agent.negotiation_progress.get_record(agent.get("neg_id"))

    _run(LookUpCandidates(next_state="SEND"), agent)

    assert record.receivers == []
    state = _run(
        SendCFPs(next_state="FINAL", add_tick_request_fn=lambda t: None), agent
    )

    assert state.next_state == "FINAL"


def test_lookup_candidates_writes_declared_receivers_field():
    agent = _FakeInitiatorAgent(
        contact_provider=_CandidatesContactProvider(["oa1@localhost", "oa2@localhost"])
    )
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    record = agent.negotiation_progress.get_record(agent.get("neg_id"))

    _run(LookUpCandidates(next_state="SEND"), agent)

    assert record.receivers == ["oa1@localhost", "oa2@localhost"]
    assert not hasattr(record, "recipients")


def test_send_cfps_sends_to_all_declared_receivers():
    agent = _FakeInitiatorAgent(
        contact_provider=_CandidatesContactProvider(["oa1@localhost", "oa2@localhost"])
    )
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    _run(LookUpCandidates(next_state="SEND"), agent)
    tick_requests = []

    state = _run(
        SendCFPs(next_state="FINAL", add_tick_request_fn=tick_requests.append), agent
    )

    assert sorted(str(msg.to) for msg in agent.outbox) == [
        "oa1@localhost",
        "oa2@localhost",
    ]
    assert [tick.wake_targets_immediately for tick in tick_requests] == [
        ["oa1@localhost", "oa2@localhost"]
    ]
    assert state.next_state == "FINAL"


def test_collect_proposals_waits_until_all_receivers_answered():
    agent = _FakeInitiatorAgent(
        contact_provider=_CandidatesContactProvider(["oa1@localhost", "oa2@localhost"])
    )
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    _run(LookUpCandidates(next_state="SEND"), agent)
    _run(SendCFPs(next_state="FINAL", add_tick_request_fn=lambda t: None), agent)
    record = agent.negotiation_progress.get_record(agent.get("neg_id"))
    record.proposals["oa1@localhost"] = ProposalStatus(
        proposal=EntityRequestProposal(
            proposal_id=uuid4(),
            sender_id="oa1@localhost",
            cfp_id=cfp.cfp_id,
            delivery_tick=1,
        )
    )
    tick_requests = []

    state = _run(
        CollectProposals(
            add_tick_request_fn=tick_requests.append,
            primary_state="IDLE",
            secondary_state="EVALUATE",
        ),
        agent,
    )

    assert record.ready is False
    assert state.next_state == "IDLE"
    assert [tick.wake_self_at_tick for tick in tick_requests] == [cfp.deadline_tick]


def test_collect_proposals_ready_when_all_receivers_answered():
    agent = _FakeInitiatorAgent(
        contact_provider=_CandidatesContactProvider(["oa1@localhost"])
    )
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    _run(LookUpCandidates(next_state="SEND"), agent)
    _run(SendCFPs(next_state="FINAL", add_tick_request_fn=lambda t: None), agent)
    record = agent.negotiation_progress.get_record(agent.get("neg_id"))
    record.proposals["oa1@localhost"] = ProposalStatus(
        proposal=EntityRequestProposal(
            proposal_id=uuid4(),
            sender_id="oa1@localhost",
            cfp_id=cfp.cfp_id,
            delivery_tick=1,
        )
    )

    state = _run(
        CollectProposals(
            add_tick_request_fn=lambda t: None,
            primary_state="IDLE",
            secondary_state="EVALUATE",
        ),
        agent,
    )

    assert record.ready is True
    assert state.next_state == "EVALUATE"


# --- F-2: direct addressing for per_order release CFPs -------------------------
#
# Direct addressing replaces the discovery LOOKUP with a fixed-receiver state,
# so a release CFP reaches the ensured per_order OrderAgent without any
# ContactProvider setup (discovery is bypassed entirely).


def test_direct_addressing_writes_fixed_receivers_field():
    agent = _FakeInitiatorAgent()  # not-initialized provider on purpose
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    record = agent.negotiation_progress.get_record(agent.get("neg_id"))

    state = _run(
        DirectAddressing(next_state="SEND", receivers=["oa_1@localhost"]), agent
    )

    assert record.receivers == ["oa_1@localhost"]
    assert state.next_state == "SEND"
    assert not hasattr(record, "recipients")


def test_order_release_send_cfp_with_receivers_bypasses_contact_provider():
    agent = _FakeInitiatorAgent()  # not-initialized provider on purpose
    cfp = _make_cfp()
    behaviour = OrderReleaseSendCFP(cfp, receivers=["oa_1@localhost"])
    assert isinstance(behaviour.get_state("LOOKUP"), DirectAddressing)

    # drive the real state objects manually on the fake agent (no spade loop)
    behaviour.agent = agent
    for name in ["STORE", "LOOKUP", "SEND"]:
        state = behaviour.get_state(name)
        state.agent = agent
        asyncio.run(state.run())

    assert sorted(str(msg.to) for msg in agent.outbox) == ["oa_1@localhost"]
    assert behaviour._cfp is cfp


def test_order_release_send_cfp_without_receivers_keeps_discovery_lookup():
    behaviour = OrderReleaseSendCFP(_make_cfp())
    assert isinstance(behaviour.get_state("LOOKUP"), LookUpCandidates)


# --- F-A/F-B: premature-ready race between dispatch and evaluation -------------
#
# Attempt4 crash: CollectProposals marked a not-yet-sent CFP record ready
# (empty receivers, empty proposals -> the subset check trivially held), the
# evaluator dropped that record ("no proposals received") and the one-shot
# dispatcher then died with a bare KeyError(UUID) in SEND when fetching the
# vanished record. F-A keeps unsent records out of collection via a ``cfp_sent``
# flag that only SendCFPs sets after dispatch; F-B makes SEND tolerate a record
# that vanished anyway (warn and skip instead of crashing the one-shot FSM).


def test_collect_proposals_does_not_mark_unsent_cfp_ready():
    agent = _FakeInitiatorAgent()
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    record = agent.negotiation_progress.get_record(agent.get("neg_id"))
    assert record.cfp_sent is False

    state = _run(
        CollectProposals(
            add_tick_request_fn=lambda t: None,
            primary_state="IDLE",
            secondary_state="EVALUATE",
        ),
        agent,
    )

    record = agent.negotiation_progress.get_record(agent.get("neg_id"))
    assert record.ready is False
    assert record.cfp_sent is False
    assert state.next_state == "IDLE"


def test_send_cfps_marks_record_as_cfp_sent():
    agent = _FakeInitiatorAgent(
        contact_provider=_CandidatesContactProvider(["oa1@localhost"])
    )
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    _run(LookUpCandidates(next_state="SEND"), agent)
    record = agent.negotiation_progress.get_record(agent.get("neg_id"))

    _run(SendCFPs(next_state="FINAL", add_tick_request_fn=lambda t: None), agent)

    assert record.cfp_sent is True


def test_send_cfps_skips_vanished_record_without_crash():
    agent = _FakeInitiatorAgent(
        contact_provider=_CandidatesContactProvider(["oa1@localhost"])
    )
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    _run(LookUpCandidates(next_state="SEND"), agent)
    agent.negotiation_progress.drop(agent.get("neg_id"))

    state = _run(
        SendCFPs(next_state="FINAL", add_tick_request_fn=lambda t: None), agent
    )

    assert state.next_state == "FINAL"
    assert agent.outbox == []  # nothing must be sent for the vanished record


def test_send_cfps_without_recipients_drops_the_negotiation_record():
    agent = _FakeInitiatorAgent()
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    _run(LookUpCandidates(next_state="SEND"), agent)
    neg_id = agent.get("neg_id")

    _run(SendCFPs(next_state="FINAL", add_tick_request_fn=lambda t: None), agent)

    assert neg_id not in agent.negotiation_progress.get_records()


def test_send_proposal_responses_answers_each_proposal_once():
    agent = _FakeInitiatorAgent(
        contact_provider=_CandidatesContactProvider(["oa1@localhost"])
    )
    cfp = _make_cfp()
    _run(StoreCFP(next_state="LOOKUP", cfp=cfp), agent)
    record = agent.negotiation_progress.get_record(agent.get("neg_id"))
    record.ready = True
    record.proposals["oa1@localhost"] = ProposalStatus(
        proposal=EntityRequestProposal(
            proposal_id=uuid4(),
            sender_id="oa1@localhost",
            cfp_id=cfp.cfp_id,
            delivery_tick=1,
        ),
        accepted=True,
    )

    for _ in range(2):  # a second pass (e.g. after a wake) must not resend
        _run(SendProposalResponses(next_state="IDLE"), agent)

    assert len(agent.outbox) == 1


# ---------- negotiation id per send FSM (E-017 T-0122 finding) ----------


def test_two_send_fsms_keep_their_own_negotiation_id():
    from types import SimpleNamespace

    from ofact.twin.agent_control_v2.states.initiator import (
        _get_neg_id,
        _set_neg_id,
        bind_negotiation_context,
    )

    def fsm():
        states = {"a": SimpleNamespace(), "b": SimpleNamespace()}
        return SimpleNamespace(get_states=lambda: states, states=states)

    first, second = fsm(), fsm()
    bind_negotiation_context(first)
    bind_negotiation_context(second)
    _set_neg_id(first.states["a"], "cfp_1")
    _set_neg_id(second.states["a"], "cfp_2")
    assert (_get_neg_id(first.states["b"]), _get_neg_id(second.states["b"])) == (
        "cfp_1",
        "cfp_2",
    )
