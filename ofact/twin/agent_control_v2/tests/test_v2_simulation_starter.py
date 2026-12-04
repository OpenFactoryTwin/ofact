# tests/test_v2_simulation_starter.py — tests for the v2 SimulationStarter (T-0052)
# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the pytest module for the v2 SimulationStarter (T-0052, ADR 0012).

Covers the three NEW, testable integration points the v2 starter adds:

* AC#7 -- the BicycleWorld v2 subclass sets the v2 class attributes and the v2
  ``MappingAgents`` maps the v2 non-order agent class (``ResourceAgent``) and
  maps the order types to a non-``DigitalTwinAgent`` sentinel (R7/M2 interim:
  the OPA is built explicitly, OrderAgents are created on release by the OPA via
  ``OrderAgentFactory``, so no order agent is pre-created by ``AgentsObjects``).
* AC#8 -- ``build_order_pool_agent`` constructs an ``OrderPoolAgent`` wired with
  the given ``ReleaseConfig`` + ``OrderAgentFactory`` (ADR 0012 Decision 2: the
  OPA is NOT built via the generic mapping path; it is built here with its config
  + factory so it can create Order Agents on release).
* AC#9 -- an OPA built by the starter, carrying a ``SpadeOrderAgentFactory``,
  constructs an Order Agent on release: the ``ENSURE_ORDER_AGENT`` release state
  delegates to the OPA's factory and the factory spawns + starts an Order Agent
  named ``order_agent_<identification>`` (the T-0057 spawn path, exercised here at
  the starter -> OPA -> factory -> Order Agent integration level against a fake
  SPADE-like platform; the real SPADE platform cannot run in the test env).

The lifecycle shell (``simulate`` -> ``run_agent_simulation``) needs a live XMPP
server and is NOT exercised here (ADR 0012 Decision 4: not run in CI).

Usage example::

    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control_v2/tests/test_v2_simulation_starter.py -q
"""

import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest

import ofact.settings

# Pre-existing env import block: v2's agent base reads XMPP/TIME/CONTACT settings
# and imports WorkOrder/NegotiationProgress from the agent_context namespace
# package at import time. conftest patches setup_dual_logger but not these; stub
# them here BEFORE importing any v2 agent/behaviour.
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
)


_agent_context.NegotiationProgress = NegotiationProgress


class _WorkOrderStub:
    """Stub injected into the ``agent_context`` namespace package.

    ``basic.py`` imports ``WorkOrder`` from ``agent_context`` (a namespace
    package without an ``__init__.py`` re-exporting it). We inject a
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

from ofact.env.simulation.event_discrete import EventDiscreteSimulation  # noqa: E402
from ofact.twin.agent_control.organization import (  # noqa: E402
    Agents,
    ThreePhasedAgents,
)
from ofact.twin.agent_control_v2.agents.order_pool import OrderPoolAgent  # noqa: E402
from ofact.twin.agent_control_v2.simulate import SimulationStarter  # noqa: E402
from ofact.twin.agent_control_v2.states.release import (  # noqa: E402
    DISPATCH,
    EnsureOrderAgentState,
)
from ofact.twin.agent_control_v2.utils.order_agent_factory import (  # noqa: E402
    OrderAgentFactory,
    SpadeOrderAgentFactory,
)
from ofact.twin.agent_control_v2.config.release_config import (  # noqa: E402
    ReleaseConfig,
)
from ofact.twin.state_model.sales import Order  # noqa: E402
from projects.bicycle_world.twin.agent_control_v2.simulate import (  # noqa: E402
    MappingAgents,
    SimulationStarterBicycleWorld,
)


# ----------------------------
# Test helpers (collaborator stubs only)
# ----------------------------


def _fake_agent_class():
    """Return a fresh fake ``OrderAgent``-shaped class with its own instance list.

    The real ``OrderAgent`` connects to XMPP in ``start()``; this fake records
    construction + start so the factory's spawn path is testable without SPADE.
    A fresh class per test avoids shared mutable state across tests.
    """

    class _FakeOrderAgent:
        instances = []

        def __init__(self, name):
            self.name = name
            self.start_called = False
            _FakeOrderAgent.instances.append(self)

        async def start(self):
            self.start_called = True

    return _FakeOrderAgent


def _order(identification):
    """Build a real ``Order`` with only an identification (the factory reads only that)."""
    return Order(identification=identification)


class _FakeReleaseAgent:
    """Minimal agent stand-in: shared KB + context (mirrors test_release_states)."""

    def __init__(self, context):
        self.context = context
        self._kb = {}

    def set(self, key, value):
        self._kb[key] = value

    def get(self, key):
        return self._kb.get(key)


async def _run_state(state, agent):
    """Drive a release state once, then drain the loop so a scheduled start() runs."""
    state.agent = agent
    await state.run()
    await asyncio.sleep(0)
    return state


def _starter():
    """Construct the base v2 SimulationStarter with dummy XMPP params."""
    return SimulationStarter(
        xmpp_server_ip_address="127.0.0.1",
        xmpp_server_rest_api_port=":5280",
        xmpp_server_shared_secret="secret",
        xmpp_server_rest_api_users_endpoint="/users",
        project_path=".",
    )


def _immediate_release_config():
    """Minimal valid ReleaseConfig: ImmediateConfig criterion, other sections default."""
    return ReleaseConfig.from_dict({"criterion": {"type": "IMMEDIATE"}})


# =============================
# Tests: AC#7 -- BicycleWorld v2 class attributes + R7 mapping
# =============================


class TestSimulationStarterBicycleWorldV2Attributes:
    """The v2 BicycleWorld starter sets the v2 class attributes (ADR 0012)."""

    def test_sets_v2_class_attributes(self):
        assert SimulationStarterBicycleWorld.mapping_class_agents is MappingAgents
        assert (
            SimulationStarterBicycleWorld.environment_class is EventDiscreteSimulation
        )
        assert SimulationStarterBicycleWorld.agents_organization is ThreePhasedAgents

    def test_mapping_omits_order_types_r7(self):
        # R7: the OPA is built explicitly (Decision 2); OrderAgents are created on
        # release by the OPA via OrderAgentFactory. The generic mapping must not
        # pre-create any order agent via AgentsObjects, which filters constructed
        # objects by isinstance(..., DigitalTwinAgent). Order types are mapped to
        # a non-DigitalTwinAgent sentinel (M2 interim: the v1 Excel deserializer
        # would KeyError on unmapped order-type rows), so no order agent is
        # pre-created.
        from ofact.twin.agent_control_v2.agents.basic import DigitalTwinAgent

        mappings = MappingAgents.mappings
        assert "ResourceAgent" in mappings  # the only v2 non-order agent class
        for order_type in ("OrderPoolAgent", "OrderAgent"):
            assert order_type in mappings  # M2: mapped to sentinel, not omitted
            assert not issubclass(mappings[order_type], DigitalTwinAgent)

    def test_base_is_instantiable_via_concrete_subclass(self):
        # AC#7: the v2 SimulationStarter base is instantiable via a concrete
        # subclass (SimulationStarterBicycleWorld), demonstrating the base
        # provides the construction machinery to project subclasses.
        starter = SimulationStarterBicycleWorld(
            xmpp_server_ip_address="127.0.0.1",
            xmpp_server_rest_api_port=":5280",
            xmpp_server_shared_secret="secret",
            xmpp_server_rest_api_users_endpoint="/users",
            project_path=".",
        )
        assert isinstance(starter, SimulationStarter)
        # The v2 hooks are set on the subclass instance's type (class attributes).
        assert type(starter).mapping_class_agents is MappingAgents
        assert type(starter).environment_class is EventDiscreteSimulation
        assert type(starter).agents_organization is ThreePhasedAgents

    def test_resource_agent_imports_without_error(self):
        # AC#4/AC#7: ResourceAgent imports without error; the supply trigger
        # WaitUntilSimStartedThenTriggerSupplyCFP lives in tests/behaviours/inject_cfp.py
        # (moved out of the production package, E-023 test fix)
        from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
        from ofact.twin.agent_control_v2.tests.behaviours.inject_cfp import (
            WaitUntilSimStartedThenTriggerSupplyCFP,
        )

        assert WaitUntilSimStartedThenTriggerSupplyCFP is not None
        assert ResourceAgent is not None


# =============================
# Tests: AC#8 -- build_order_pool_agent wires config + factory (Decision 2)
# =============================


class TestBuildOrderPoolAgent:
    """The starter builds the OPA explicitly with config + factory (ADR 0012 Decision 2)."""

    def test_returns_opa_wired_with_release_config_and_factory(self):
        release_config = _immediate_release_config()
        factory = SpadeOrderAgentFactory()
        sm = SimpleNamespace()
        opa = _starter().build_order_pool_agent(sm, release_config, factory)
        assert isinstance(opa, OrderPoolAgent)
        assert opa.state_model is sm
        assert opa.config is release_config
        assert opa._order_agent_factory is factory

    def test_factory_conforms_to_order_agent_factory_protocol(self):
        # The injected factory satisfies the OrderAgentFactory Protocol.
        assert isinstance(SpadeOrderAgentFactory(), OrderAgentFactory)


# =============================
# Tests: AC#9 -- OPA built by starter constructs Order Agent on release
# =============================


class TestOPAReleaseIntegration:
    """The starter -> OPA -> factory -> Order Agent chain (ADR 0012 Decision 2 + R7).

    The real SPADE platform cannot run in the test env, so the spawn path is
    exercised through the real ``ENSURE_ORDER_AGENT`` release state against a
    fake agent class (an external-boundary stub, not a domain mock). End-to-end
    SPADE verification is deferred to a live run (ADR 0012 Decision 4).
    """

    def test_opa_factory_spawns_order_agent_on_release(self):
        fake = _fake_agent_class()
        factory = SpadeOrderAgentFactory(agent_class=fake)
        release_config = _immediate_release_config()
        opa = _starter().build_order_pool_agent(
            SimpleNamespace(), release_config, factory
        )
        # Decision 2: the OPA built by the starter carries the injected factory.
        assert opa._order_agent_factory is factory

        # The release spawn path: ENSURE_ORDER_AGENT delegates to the OPA's factory.
        order = _order(11)
        agent = _FakeReleaseAgent(opa.context)
        agent.set("current_candidate", order)
        state = asyncio.run(
            _run_state(EnsureOrderAgentState(opa._order_agent_factory), agent)
        )
        assert state.next_state == DISPATCH
        assert len(fake.instances) == 1  # one Order Agent constructed for the candidate
        assert fake.instances[0].name == "order_agent_11"
        assert (
            fake.instances[0].start_called is True
        )  # agent.start() was scheduled and ran


# =============================
# Tests: T-0085 -- v2 agents-model initialization replaces v1 update_initial
# =============================


class _EnvironmentSpy:
    """Lightweight environment stub capturing the time limit."""

    def __init__(self):
        self.time_limit = None

    def set_time_limit(self, time_limit):
        self.time_limit = time_limit


class _ResourceAgentStub:
    """Resource-agent-shaped stub (name only); stands in for the dict key class."""

    def __init__(self, name):
        self.name = name


def _agents_model_with_opa(simulation_end):
    """ThreePhasedAgents model holding a v2 OPA and one resource agent.

    Mirrors the production wiring: the OPA is keyed by its class next to
    the mapped resource agents (simulate.py injects it the same way).
    """
    opa = OrderPoolAgent("order_pool_agent", state_model=SimpleNamespace())
    resource = _ResourceAgentStub("workstation_agent_1")
    # fresh dict per call: v1 __init__ uses a shared mutable default ``agents={}``
    agents_model = ThreePhasedAgents(agents={}, simulation_end=simulation_end)
    agents_model.agents[OrderPoolAgent] = [opa]
    agents_model.agents[_ResourceAgentStub] = [resource]
    return agents_model, opa, resource


class TestUpdateAgentsModelInitial:
    """v2 performs the agents-model initialization itself (T-0085 seam fix).

    v1 ``Agents.update_initial`` calls the v1 ``OrderPoolDigitalTwinAgent``
    setters (``set_order_agent_target_quantity``, ...) on whatever agent
    matches ``"OrderPool"`` — including the v2 ``OrderPoolAgent``, which does
    not have them. The v2 starter must initialize the model without them.
    """

    def test_v2_opa_without_v1_setters_does_not_raise(self):
        # Regression of the live run: AttributeError set_order_agent_target_quantity
        agents_model, opa, _ = _agents_model_with_opa(
            (
                Agents.SimulationEndTypes.TIME_LIMIT,
                (datetime(2026, 7, 4, 7), datetime(2026, 7, 4, 12), 19),
            )
        )
        assert not hasattr(opa, "set_order_agent_target_quantity")
        _starter()._update_agents_model_initial(_EnvironmentSpy(), agents_model)

    def test_time_limit_set_on_environment(self):
        start, end = datetime(2026, 7, 4, 7), datetime(2026, 7, 4, 12)
        agents_model, _, _ = _agents_model_with_opa(
            (Agents.SimulationEndTypes.TIME_LIMIT, (start, end, 19))
        )
        environment = _EnvironmentSpy()
        _starter()._update_agents_model_initial(environment, agents_model)
        assert environment.time_limit == end

    def test_name_mapping_includes_opa(self):
        agents_model, opa, _ = _agents_model_with_opa(
            (
                Agents.SimulationEndTypes.TIME_LIMIT,
                (datetime(2026, 7, 4, 7), datetime(2026, 7, 4, 12), 19),
            )
        )
        _starter()._update_agents_model_initial(_EnvironmentSpy(), agents_model)
        assert agents_model.get_agent_by_name("order_pool_agent") is opa

    def test_round_management_excludes_opa(self):
        agents_model, _, _ = _agents_model_with_opa(
            (
                Agents.SimulationEndTypes.TIME_LIMIT,
                (datetime(2026, 7, 4, 7), datetime(2026, 7, 4, 12), 19),
            )
        )
        _starter()._update_agents_model_initial(_EnvironmentSpy(), agents_model)
        round_ = agents_model.round_management.get_current_round()
        registered = agents_model.round_management.agents_round_dict[round_]
        assert "workstation_agent_1" in registered
        assert "order_pool_agent" not in registered

    def test_none_simulation_end_is_noop(self):
        agents_model, _, _ = _agents_model_with_opa((None, [300, 19]))
        environment = _EnvironmentSpy()
        _starter()._update_agents_model_initial(environment, agents_model)
        assert environment.time_limit is None

    def test_unsupported_end_type_raises(self):
        agents_model, _, _ = _agents_model_with_opa(
            (Agents.SimulationEndTypes.ORDER, (10, 19))
        )
        with pytest.raises(NotImplementedError):
            _starter()._update_agents_model_initial(_EnvironmentSpy(), agents_model)
