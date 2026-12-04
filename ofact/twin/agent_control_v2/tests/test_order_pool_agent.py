# tests/test_order_pool_agent.py — tests for OrderPoolAgent (T-0039)
# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the test module for the Order Pool Agent and its behaviours (T-0039).

Covers agent construction, proposal evaluation, and CFP dispatch construction.
The env-interface shim tests were retired in T-0056 (the shim was removed per
ADR 0011); the release-FSM wiring is covered in test_release_behaviours.py.

Usage example:
    pytest ofact/twin/agent_control_v2/tests/test_order_pool_agent.py -q
"""

from types import SimpleNamespace
from uuid import uuid4

import ofact.settings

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

import ofact.twin.agent_control_v2.agent_context as _agent_context  # noqa: E402
from ofact.twin.agent_control_v2.agent_context.shared import (  # noqa: E402
    NegotiationProgress,
    ProposalStatus,
)

_agent_context.NegotiationProgress = NegotiationProgress


class _WorkOrderStub:
    """Stub injected into the ``agent_context`` package.

    ``basic.py`` imports ``WorkOrder`` from ``agent_context`` (whose
    ``__init__.py`` re-exports the submodules, not ``WorkOrder``). We inject a
    lightweight stub so the import resolves without pulling the heavy
    domain ``WorkOrder`` from ``ofact.twin.state_model.processes``.
    """


_agent_context.WorkOrder = _WorkOrderStub

from ofact.twin.agent_control_v2.utils.time_provider import (  # noqa: E402
    TestTimeProvider,
    TimeProvider,
)


def _patched_test_time_provider_init(self, agent):
    """Fix pre-existing bug: TestTimeProvider lacks __init__, inherits one requiring provider_type."""
    TimeProvider.__init__(self, agent=agent, provider_type="test")


TestTimeProvider.__init__ = _patched_test_time_provider_init

from ofact.twin.agent_control_v2.agents.order_pool import OrderPoolAgent  # noqa: E402
from ofact.twin.agent_control_v2.behaviours.order_pool import (  # noqa: E402
    OrderReleaseEvaluateProposals,
    OrderReleaseSendCFP,
)
from ofact.twin.agent_control_v2.agent_context.order_pool import OrderPoolContext  # noqa: E402
from ofact.twin.agent_control_v2.utils.messaging_models import (  # noqa: E402
    EntityRequestCFP,
    EntityRequestProposal,
)


# ----------------------------
# Test helpers
# ----------------------------


class _FakeOrder:
    """Lightweight stand-in for ``Order`` with the attributes the tests inspect."""

    def __hash__(self):
        return id(self)

    def __init__(self, delivery_date_actual=None):
        self.delivery_date_actual = delivery_date_actual


def _make_cfp():
    return EntityRequestCFP(
        subject="release_order",
        cfp_id=uuid4(),
        sender_id="test_opa@localhost",
        deadline_tick=999_999,
        target_location="",
    )


def _make_proposal(cfp_id):
    return EntityRequestProposal(
        proposal_id=uuid4(),
        sender_id="test_order_agent@localhost",
        cfp_id=cfp_id,
        delivery_tick=0,
    )


# ----------------------------
# Tests: OrderPoolAgent construction
# ----------------------------


class TestOrderPoolAgentCreation:
    """Agent __init__ stores state_model and creates a fresh OrderPoolContext."""

    def test_agent_holds_state_model(self):
        sm = SimpleNamespace()
        agent = OrderPoolAgent("test_opa", state_model=sm)
        assert agent.state_model is sm
        assert isinstance(agent.context, OrderPoolContext)

    def test_agent_default_state_model_is_none(self):
        agent = OrderPoolAgent("test_opa")
        assert agent.state_model is None
        assert isinstance(agent.context, OrderPoolContext)

    def test_copy_independent_context_shared_state_model(self):
        sm = SimpleNamespace()
        agent = OrderPoolAgent("test_opa", state_model=sm)
        agent.context.order_queue.append(_FakeOrder())
        agent_copy = agent.copy()
        assert agent_copy.state_model is sm
        assert agent_copy.context is not agent.context
        assert len(agent_copy.context.order_queue) == 1
        agent_copy.context.order_queue.clear()
        assert len(agent.context.order_queue) == 1


# ----------------------------
# Tests: proposal evaluation
# ----------------------------


class TestEvaluateProposals:
    """OrderReleaseEvaluateProposals rates proposals using the MVP random-pick."""

    def test_rates_all_negative_except_one(self):
        cfp = _make_cfp()
        statuses = [
            ProposalStatus(proposal=_make_proposal(cfp.cfp_id)) for _ in range(3)
        ]
        behaviour = OrderReleaseEvaluateProposals()
        behaviour.agent = SimpleNamespace(name="test_opa")
        behaviour.get = lambda key: "dummy"
        behaviour.evaluate_proposals_fn(cfp, statuses)
        ratings = [ps.rating for ps in statuses]
        assert ratings.count(1) == 1
        assert ratings.count(-1) == 2

    def test_empty_proposals_noop(self):
        cfp = _make_cfp()
        behaviour = OrderReleaseEvaluateProposals()
        behaviour.agent = SimpleNamespace(name="test_opa")
        behaviour.get = lambda key: "dummy"
        behaviour.evaluate_proposals_fn(cfp, [])

    def test_rating_wakes_the_order_pool_agent(self):
        cfp = _make_cfp()
        statuses = [ProposalStatus(proposal=_make_proposal(cfp.cfp_id))]
        wakes = []
        behaviour = OrderReleaseEvaluateProposals()
        behaviour.agent = SimpleNamespace(
            name="test_opa",
            time_provider=SimpleNamespace(wake_now=lambda: wakes.append(1)),
        )
        behaviour.get = lambda key: "dummy"
        behaviour.evaluate_proposals_fn(cfp, statuses)
        assert wakes == [1]

    def test_single_proposal_rated_one(self):
        cfp = _make_cfp()
        statuses = [ProposalStatus(proposal=_make_proposal(cfp.cfp_id))]
        behaviour = OrderReleaseEvaluateProposals()
        behaviour.agent = SimpleNamespace(name="test_opa")
        behaviour.get = lambda key: "dummy"
        behaviour.evaluate_proposals_fn(cfp, statuses)
        assert statuses[0].rating == 1


# ----------------------------
# Tests: OrderReleaseSendCFP construction
# ----------------------------


class TestOrderReleaseSendCFP:
    """The one-shot CFP dispatcher stores the CFP passed via constructor."""

    def test_stores_cfp(self):
        cfp = _make_cfp()
        behaviour = OrderReleaseSendCFP(cfp)
        assert behaviour._cfp is cfp


def test_configured_wip_measure_counts_the_wip():
    from ofact.twin.agent_control_v2.agents.order_pool import OrderPoolAgent
    from ofact.twin.agent_control_v2.config.release_config import (
        ReleaseConfig,
        WipMeasure,
    )

    config = ReleaseConfig.from_dict(
        {
            "criterion": {
                "type": "CONWIP",
                "target_con_wip": 4,
                "wip_measure": "ACTIVE_ORDER_AGENTS",
            }
        }
    )
    agent = OrderPoolAgent("order_pool_agent_wip_measure", release_config=config)
    assert agent.context.wip_state.measure is WipMeasure.ACTIVE_ORDER_AGENTS
