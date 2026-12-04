# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the pytest module for the Order Pool Agent release wiring (T-0056).

Covers the two new behaviours wired in ``OrderPoolAgent.setup()`` per ADR 0011:
``OrderPoolInitBehaviour`` (Step 0 Initialise, acyclic INITIALISE->FINAL reading
``InitConfig``) and ``OrderPoolReleaseFSMBehaviour`` (the 10-state release FSM
with WAIT + drain loop). Asserts the polling shim is gone, that ``setup()``
registers init + release + evaluator (not the shim), the init graph runs once,
and the release graph drives WAIT->...->RELEASE_OR_DEFER on a tick. One
behaviour per test; real behaviours driven with lightweight collaborator stubs.

Usage example::

    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control_v2/tests/test_release_behaviours.py -q
"""

import asyncio
from datetime import datetime, timedelta

import ofact.settings

# Pre-existing env import block: v2's agent base reads XMPP/TIME/CONTACT settings
# at import/instantiation time and conftest only patches setup_dual_logger. Stub
# the 9 settings BEFORE importing the agent so OrderPoolAgent("test_opa") builds
# without an XMPP server.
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
    """Stub injected into the ``agent_context`` namespace so basic.py's
    ``WorkOrder`` import resolves without the heavy domain class."""


_agent_context.WorkOrder = _WorkOrderStub

from ofact.twin.agent_control_v2.utils.time_provider import (  # noqa: E402
    TestTimeProvider,
    TimeProvider,
)


def _patched_test_time_provider_init(self, agent):
    """Fix pre-existing bug: TestTimeProvider lacks __init__, inherits one
    requiring provider_type."""
    TimeProvider.__init__(self, agent=agent, provider_type="test")


TestTimeProvider.__init__ = _patched_test_time_provider_init

from ofact.twin.agent_control_v2.agents.order_pool import OrderPoolAgent  # noqa: E402
from ofact.twin.agent_control_v2.behaviours.basic import (  # noqa: E402
    OneShotDigitalTwinFSMBehaviour,
)
from ofact.twin.agent_control_v2.behaviours.order_pool import (  # noqa: E402
    OrderPoolInitBehaviour,
    OrderPoolReleaseFSMBehaviour,
    OrderReleaseEvaluateProposals,
    OrderReleaseSendCFP,
)
from ofact.twin.agent_control_v2.behaviours.order_pool import (  # noqa: E402
    OrderPoolCompletionBehaviour,
)
import ofact.twin.agent_control_v2.behaviours.order_pool_env_interface as _shim  # noqa: E402
from ofact.twin.agent_control_v2.states.release import (  # noqa: E402
    AWAIT_PROPOSAL,
    AwaitProposalState,
    DISPATCH,
    ENSURE_ORDER_AGENT,
    FINAL,
    GATE_DUEDATE,
    GATE_WIP,
    NEXT_CANDIDATE,
    PRIORITISE,
    RELEASE_OR_DEFER,
    UPDATE,
    WAIT,
)
from ofact.twin.agent_control_v2.agent_context.order_pool import (  # noqa: E402
    OrderPoolContext,
)
from ofact.twin.agent_control_v2.config.release_config import (  # noqa: E402
    ExecutionConfig,
    ImmediateConfig,
    InitConfig,
    PriorityConfig,
    ReleaseConfig,
    TerminationConfig,
    TriggerConfig,
)
from ofact.twin.state_model.sales import Order  # noqa: E402


# ----------------------------
# Test helpers (collaborator stubs only)
# ----------------------------


class _FakeTimeProvider:
    """Time provider with a fixed ``current_tick``, an immediate ``await_tick``
    and a linear tick→datetime mapping (mirrors ``TimeProvider.get_datetime``)."""

    def __init__(self, current_tick=0, simulation_start=None, tick_duration=None):
        self.current_tick = current_tick
        self.simulation_start = simulation_start or datetime(2026, 10, 24)
        self.tick_duration = tick_duration or timedelta(minutes=5)

    def get_datetime(self, tick=None):
        effective_tick = self.current_tick if tick is None else tick
        return self.simulation_start + effective_tick * self.tick_duration

    async def await_tick(self, request):
        return self.current_tick


class _FakeStateModel:
    """Stand-in for ``StateModel`` with both order-list accessors the FSM uses."""

    def __init__(self, orders=None, orders_in_progress=None):
        self._orders = orders or []
        self._orders_in_progress = orders_in_progress or []

    def get_orders(self):
        return self._orders

    def get_orders_in_progress(self):
        return self._orders_in_progress


class _WipStateSpy:
    """Records ``count`` calls for the reconstruct_wip assertion."""

    def __init__(self):
        self.count_calls = []

    def count(self, sm, ctx):
        self.count_calls.append((sm, ctx))


class _FakeFactory:
    """Records ``ensure_order_agent`` calls (order identifications)."""

    def __init__(self):
        self.calls = []

    async def ensure_order_agent(self, order):
        self.calls.append(order.identification)


class _FakeReleaseAgent:
    """Minimal agent stand-in: shared KB, context, time provider, state model,
    and an ``add_behaviour`` spy. No SPADE agent or loop is required."""

    def __init__(self, context, time_provider=None, state_model=None, name="opa"):
        self.context = context
        self.time_provider = time_provider or _FakeTimeProvider()
        self.state_model = state_model if state_model is not None else _FakeStateModel()
        self.name = name
        self._kb = {}
        self.added_behaviours = []

    def set(self, key, value):
        self._kb[key] = value

    def get(self, key):
        return self._kb.get(key)

    def add_behaviour(self, behaviour, template=None):
        self.added_behaviours.append(behaviour)


def _order(
    identification,
    urgent=None,
    delivery_date_planned=None,
    release_date_planned=None,
    delivery_date_actual=None,
):
    """Build a real ``Order`` with only the fields the release FSM / init reads."""
    return Order(
        identification=identification,
        urgent=urgent,
        delivery_date_planned=delivery_date_planned,
        release_date_planned=release_date_planned,
        delivery_date_actual=delivery_date_actual,
    )


def _run(state, agent):
    """Bind ``agent`` to ``state`` and run it once; return ``state``."""
    state.agent = agent
    asyncio.run(state.run())
    return state


def _drive_release(behaviour, agent, start=WAIT, max_steps=80):
    """Drive the release FSM's states manually: run each state, follow
    ``next_state`` until it reaches ``WAIT`` (cycle end) or ``None``. Returns the
    visited state names (with the terminal appended)."""
    states = behaviour.get_states()
    name = start
    visited = []
    for _ in range(max_steps):
        state = states[name]
        state.agent = agent
        asyncio.run(state.run())
        nxt = state.next_state
        visited.append(name)
        if nxt is None or nxt == WAIT:
            visited.append(nxt)
            break
        name = nxt
    return visited


def _release_config(criterion=None):
    """Build a ReleaseConfig with ImmediateConfig by default and stock sections."""
    return ReleaseConfig(
        trigger=TriggerConfig(),
        criterion=criterion or ImmediateConfig(),
        priority=PriorityConfig(),
        execution=ExecutionConfig(),
        termination=TerminationConfig(),
        init=InitConfig(),
    )


# =============================
# setup() wiring
# =============================


def test_setup_registers_init_release_evaluator_and_not_shim():
    """setup() wires init + release + evaluator + completion and no longer the polling shim."""
    agent = OrderPoolAgent("test_opa")
    recorded = []
    template_args = []

    def _record(behaviour, template=None):
        recorded.append(behaviour)
        template_args.append(template)

    agent.add_behaviour = _record

    asyncio.run(agent.setup())

    assert len(recorded) == 4
    assert isinstance(recorded[0], OrderPoolInitBehaviour)
    assert isinstance(recorded[1], OrderPoolReleaseFSMBehaviour)
    assert isinstance(recorded[2], OrderReleaseEvaluateProposals)
    assert isinstance(recorded[3], OrderPoolCompletionBehaviour)
    assert template_args[:3] == [None, None, None]
    assert (
        template_args[3] is not None
    )  # completion behaviour registered with a template
    assert not hasattr(_shim, "OrderPoolEnvInterfaceBehaviour")


# =============================
# Init behaviour graph
# =============================


def test_init_graph_is_initialise_to_final_and_runs_once():
    """OrderPoolInitBehaviour is acyclic: INITIALISE -> FINAL, INITIALISE initial."""
    behav = OrderPoolInitBehaviour(InitConfig())
    assert set(behav.get_states()) == {
        "INITIALISE",
        OneShotDigitalTwinFSMBehaviour.FINAL_STATE_NAME,
    }
    assert behav.current_state == "INITIALISE"
    assert behav.is_valid_transition(
        "INITIALISE", OneShotDigitalTwinFSMBehaviour.FINAL_STATE_NAME
    )


def test_init_seeds_unfinished_orders_into_queue():
    """seed_orders=True copies orders without a delivery_date_actual into the queue."""
    ctx = OrderPoolContext()
    ctx.order_queue = []
    finished = _order(
        1, delivery_date_actual=datetime(2026, 1, 1)
    )  # has actual -> skip
    unfinished = _order(2)  # no actual -> seed
    sm = _FakeStateModel(orders=[finished, unfinished])
    behav = OrderPoolInitBehaviour(InitConfig(seed_orders=True, reconstruct_wip=False))
    state = behav.get_states()["INITIALISE"]

    _run(state, _FakeReleaseAgent(ctx, state_model=sm))

    assert [o.identification for o in ctx.order_queue] == [2]


def test_init_seed_orders_false_skips_seeding():
    """seed_orders=False leaves the order queue empty."""
    ctx = OrderPoolContext()
    ctx.order_queue = []
    sm = _FakeStateModel(orders=[_order(1), _order(2)])
    behav = OrderPoolInitBehaviour(InitConfig(seed_orders=False, reconstruct_wip=False))
    state = behav.get_states()["INITIALISE"]

    _run(state, _FakeReleaseAgent(ctx, state_model=sm))

    assert ctx.order_queue == []


def test_init_reconstruct_wip_calls_wip_state_count():
    """reconstruct_wip=True calls context.wip_state.count(state_model, context)."""
    ctx = OrderPoolContext()
    spy = _WipStateSpy()
    ctx.wip_state = spy
    sm = _FakeStateModel(orders=[])
    behav = OrderPoolInitBehaviour(InitConfig(seed_orders=False, reconstruct_wip=True))
    state = behav.get_states()["INITIALISE"]

    _run(state, _FakeReleaseAgent(ctx, state_model=sm))

    assert spy.count_calls == [(sm, ctx)]


# =============================
# Release FSM graph
# =============================


def test_release_graph_has_eleven_states_wait_initial_and_fifteen_transitions():
    """The release FSM wires all 11 states (WAIT initial) and 15 transitions."""
    behav = OrderPoolReleaseFSMBehaviour(
        _release_config(), _FakeFactory(), lambda o: object(), lambda o: True
    )
    assert set(behav.get_states()) == {
        WAIT,
        UPDATE,
        PRIORITISE,
        NEXT_CANDIDATE,
        GATE_WIP,
        GATE_DUEDATE,
        ENSURE_ORDER_AGENT,
        DISPATCH,
        AWAIT_PROPOSAL,
        RELEASE_OR_DEFER,
        FINAL,
    }
    assert behav.current_state == WAIT
    for src, dst in [
        (WAIT, UPDATE),
        (WAIT, FINAL),
        (UPDATE, PRIORITISE),
        (PRIORITISE, NEXT_CANDIDATE),
        (NEXT_CANDIDATE, GATE_WIP),
        (NEXT_CANDIDATE, WAIT),
        (GATE_WIP, GATE_DUEDATE),
        (GATE_WIP, WAIT),
        (GATE_DUEDATE, ENSURE_ORDER_AGENT),
        (GATE_DUEDATE, NEXT_CANDIDATE),
        (ENSURE_ORDER_AGENT, DISPATCH),
        (DISPATCH, AWAIT_PROPOSAL),
        (AWAIT_PROPOSAL, RELEASE_OR_DEFER),
        (RELEASE_OR_DEFER, NEXT_CANDIDATE),
        (RELEASE_OR_DEFER, WAIT),
    ]:
        assert behav.is_valid_transition(src, dst), f"missing {src}->{dst}"


def test_release_fsm_wires_execution_config_into_await_proposal():
    behav = OrderPoolReleaseFSMBehaviour(
        _release_config(ImmediateConfig()), _FakeFactory(), lambda o: object(), bool
    )
    state = behav.get_state(AWAIT_PROPOSAL)
    assert isinstance(state, AwaitProposalState)
    assert (
        state._max_await_ticks == 3
    )  # ExecutionConfig default budget reaches the state


def test_release_drives_wait_through_release_or_defer_on_tick():
    """On a tick the release FSM drives WAIT->...->RELEASE_OR_DEFER, invoking the
    factory, cfp_builder and proposal_reader and launching one SendCFP."""
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    factory = _FakeFactory()
    cfp_calls = []

    def cfp_builder(order):
        cfp_calls.append(order.identification)
        return object()

    reader_calls = []

    def proposal_reader(order):
        reader_calls.append(order.identification)
        return True

    behav = OrderPoolReleaseFSMBehaviour(
        _release_config(ImmediateConfig()), factory, cfp_builder, proposal_reader
    )
    agent = _FakeReleaseAgent(ctx)
    visited = _drive_release(behav, agent)

    assert "RELEASE_OR_DEFER" in visited
    assert visited[-1] == WAIT  # cap (1) ends the cycle after the single release
    assert factory.calls == [1]
    assert cfp_calls == [1]
    assert reader_calls == [1]
    assert len(agent.added_behaviours) == 1
    assert isinstance(agent.added_behaviours[0], OrderReleaseSendCFP)
