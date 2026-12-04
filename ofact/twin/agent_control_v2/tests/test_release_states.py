# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the pytest module for the release FSM states (T-0055).

Covers the pure gate-decision helpers (``wip_cap`` / ``due_date_ok``) over every
criterion type and ``CombinationMode``, and every release state's outgoing
transition + both gates' branches + the non-destructive cursor advance + the
factory delegation + the drain loop (release until the WIP cap or the per-cycle
cap or end-of-sequence) + the pool-exit anchor write on acceptance (T-0081)
+ the ENSURE handle staging, the RELEASE_OR_DEFER award path (write the
``ctx.released`` ledger, T-0114; None / duplicate tolerated) and the WAIT
release impulse on completion (T-0082) and the TimeProvider tick→datetime
mapping. One behaviour per test. The release
states are driven
directly (``state.agent = fake; asyncio.run(state.run())``) -- no SPADE agent or
event loop is required; the FSM behaviour wiring is T-0056's concern.

Usage example::

    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control_v2/tests/test_release_states.py -q
"""

import asyncio
from datetime import datetime, timedelta

import ofact.settings

# Pre-existing env import block (out of scope for T-0038): v2's time_provider and
# contact_provider read TIME_PROVIDER_* / CONTACT_PROVIDER_* from ofact.settings
# at import time. conftest patches setup_dual_logger but not these; stub them here
# BEFORE importing states.release (which pulls states.basic -> time_provider) and
# before the lazy behaviours.order_pool import (-> contact_provider) runs.
for _n in (
    "TIME_PROVIDER_PORT",
    "TIME_PROVIDER_URL",
    "TIME_PROVIDER_TIMEOUT",
    "CONTACT_PROVIDER_PORT",
    "CONTACT_PROVIDER_URL",
):
    setattr(ofact.settings, _n, 0)

from ofact.twin.agent_control_v2.states import release as rel  # noqa: E402
from ofact.twin.agent_control_v2.states.release import (  # noqa: E402
    AWAIT_PROPOSAL,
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
    AwaitProposalState,
    DispatchState,
    EnsureOrderAgentState,
    GateDueDateState,
    GateWipState,
    NextCandidateState,
    PrioritiseState,
    ReleaseOrDeferState,
    UpdateState,
    WaitState,
    due_date_ok,
    next_planned_start_tick,
    release_anchor_time,
    wip_cap,
)
from ofact.twin.agent_control_v2.agent_context.order_pool import OrderPoolContext  # noqa: E402
from ofact.twin.agent_control_v2.states.basic import FinalState  # noqa: E402
from ofact.twin.agent_control_v2.config.release_config import (  # noqa: E402
    CombinationMode,
    CompositeConfig,
    ConWipConfig,
    ExecutionConfig,
    ImmediateConfig,
    InitConfig,
    PlannedStartDateConfig,
    PriorityConfig,
    TerminationConfig,
    TriggerConfig,
)
from ofact.twin.agent_control_v2.utils.time_provider import (  # noqa: E402
    TestTimeProvider as _RealTestTimeProvider,  # alias avoids pytest collection
)
from ofact.twin.state_model.sales import Order  # noqa: E402


# ----------------------------
# Test helpers (collaborator stubs only)
# ----------------------------


class _FakeTimeProvider:
    """Time provider with a fixed ``current_tick``, a linear tick→datetime
    mapping (mirrors ``TimeProvider.get_datetime``) and an immediate
    ``await_tick``."""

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
    """Stand-in for ``StateModel`` -- returns a fixed in-progress order list."""

    def __init__(self, orders_in_progress=None, orders=None):
        self._orders_in_progress = orders_in_progress or []
        self._orders = orders if orders is not None else []

    def get_orders_in_progress(self):
        return self._orders_in_progress

    def get_orders(self):
        return self._orders


class _WipCounter:
    """Mutable shared counter: each accepted proposal grows WIP by one."""

    def __init__(self):
        self.released = 0


class _CountingStateModel:
    """State model whose in-progress count tracks a shared ``_WipCounter``."""

    def __init__(self, counter):
        self._counter = counter

    def get_orders_in_progress(self):
        return [None] * self._counter.released

    def get_orders(self):
        return []


class _FakeFactory:
    """Records ``ensure_order_agent`` calls (order identifications); returns None."""

    def __init__(self):
        self.calls = []

    async def ensure_order_agent(self, order):
        self.calls.append(order.identification)
        return None


class _HandleFactory:
    """Factory stub returning a fixed handle (records the call)."""

    def __init__(self, handle):
        self.handle = handle
        self.calls = []

    async def ensure_order_agent(self, order):
        self.calls.append(order.identification)
        return self.handle


class _FakeOrderAgentHandle:
    """Factory handle stand-in exposing the WIP-measure contract (released /
    completed bookkeeping, set OPA-side on award and OA-side on close)."""

    def __init__(self, jid=None):
        self.jid = jid
        self.released = False
        self.completed = False


class _FakeReleaseAgent:
    """Minimal agent stand-in: shared KB, context, time provider, state model,
    and an ``add_behaviour`` spy. No SPADE agent or loop is required."""

    def __init__(self, context, time_provider=None, state_model=None, name="opa"):
        self.context = context
        self.time_provider = time_provider or _FakeTimeProvider()
        self.state_model = state_model or _FakeStateModel()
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
    release_date_actual=None,
    delivery_date_actual=None,
):
    """Build a real ``Order`` with only the fields the release FSM reads."""
    return Order(
        identification=identification,
        urgent=urgent,
        delivery_date_planned=delivery_date_planned,
        release_date_planned=release_date_planned,
        release_date_actual=release_date_actual,
        delivery_date_actual=delivery_date_actual,
    )


def _run(state, agent):
    """Bind ``agent`` to ``state`` and run it once; return ``state``."""
    state.agent = agent
    asyncio.run(state.run())
    return state


# =============================
# Pure helpers: wip_cap
# =============================


def test_wip_cap_immediate_is_none():
    assert wip_cap(ImmediateConfig()) is None


def test_wip_cap_planned_start_is_none():
    assert wip_cap(PlannedStartDateConfig()) is None


def test_wip_cap_conwip_is_target():
    assert wip_cap(ConWipConfig(target_con_wip=3)) == 3


def test_wip_cap_composite_due_date_only_is_none():
    crit = CompositeConfig(
        mode=CombinationMode.DUE_DATE_ONLY,
        criteria=[PlannedStartDateConfig()],
    )
    assert wip_cap(crit) is None


def test_wip_cap_composite_stock_only_is_conwip_target():
    crit = CompositeConfig(
        mode=CombinationMode.STOCK_ONLY,
        criteria=[ConWipConfig(target_con_wip=4)],
    )
    assert wip_cap(crit) == 4


def test_wip_cap_composite_and_strict_is_conwip_target():
    crit = CompositeConfig(
        mode=CombinationMode.AND_STRICT,
        criteria=[ConWipConfig(target_con_wip=4), PlannedStartDateConfig()],
    )
    assert wip_cap(crit) == 4


def test_wip_cap_composite_priority_overrides_adds_overload():
    crit = CompositeConfig(
        mode=CombinationMode.PRIORITY_OVERRIDES_STOCK,
        criteria=[ConWipConfig(target_con_wip=4)],
        max_overload=2,
    )
    assert wip_cap(crit) == 6


def test_wip_cap_composite_stock_overrides_is_conwip_target():
    crit = CompositeConfig(
        mode=CombinationMode.STOCK_OVERRIDES_PRIORITY,
        criteria=[ConWipConfig(target_con_wip=4)],
        max_overload=2,
    )
    assert wip_cap(crit) == 4


def test_wip_cap_composite_stock_mode_missing_conwip_is_none():
    crit = CompositeConfig(
        mode=CombinationMode.STOCK_ONLY,
        criteria=[PlannedStartDateConfig()],
    )
    assert wip_cap(crit) is None


# =============================
# Pure helpers: due_date_ok
# =============================


def test_due_date_ok_immediate_true():
    assert due_date_ok(ImmediateConfig(), _order(1), 100) is True


def test_due_date_ok_conwip_true():
    assert due_date_ok(ConWipConfig(target_con_wip=2), _order(1), 100) is True


def test_due_date_ok_planned_start_reached_true():
    order = _order(1, release_date_planned=100)
    assert due_date_ok(PlannedStartDateConfig(), order, 100) is True


def test_due_date_ok_planned_start_not_reached_false():
    order = _order(1, release_date_planned=200)
    assert due_date_ok(PlannedStartDateConfig(), order, 100) is False


def test_due_date_ok_planned_start_none_true():
    order = _order(1, release_date_planned=None)
    assert due_date_ok(PlannedStartDateConfig(), order, 100) is True


def test_due_date_ok_composite_stock_only_ignores_date():
    order = _order(1, release_date_planned=999)
    crit = CompositeConfig(
        mode=CombinationMode.STOCK_ONLY,
        criteria=[ConWipConfig(target_con_wip=2), PlannedStartDateConfig()],
    )
    assert due_date_ok(crit, order, 0) is True


def test_due_date_ok_composite_stock_overrides_ignores_date():
    order = _order(1, release_date_planned=999)
    crit = CompositeConfig(
        mode=CombinationMode.STOCK_OVERRIDES_PRIORITY,
        criteria=[ConWipConfig(target_con_wip=2), PlannedStartDateConfig()],
    )
    assert due_date_ok(crit, order, 0) is True


def test_due_date_ok_composite_due_date_only_evaluates_sub():
    crit = CompositeConfig(
        mode=CombinationMode.DUE_DATE_ONLY,
        criteria=[PlannedStartDateConfig()],
    )
    assert due_date_ok(crit, _order(1, release_date_planned=50), 100) is True
    assert due_date_ok(crit, _order(1, release_date_planned=200), 100) is False


def test_due_date_ok_composite_and_strict_evaluates_sub():
    crit = CompositeConfig(
        mode=CombinationMode.AND_STRICT,
        criteria=[ConWipConfig(target_con_wip=2), PlannedStartDateConfig()],
    )
    assert due_date_ok(crit, _order(1, release_date_planned=50), 100) is True
    assert due_date_ok(crit, _order(1, release_date_planned=200), 100) is False


def test_due_date_ok_composite_priority_overrides_evaluates_sub():
    crit = CompositeConfig(
        mode=CombinationMode.PRIORITY_OVERRIDES_STOCK,
        criteria=[ConWipConfig(target_con_wip=2), PlannedStartDateConfig()],
    )
    assert due_date_ok(crit, _order(1, release_date_planned=50), 100) is True
    assert due_date_ok(crit, _order(1, release_date_planned=200), 100) is False


def test_due_date_ok_composite_missing_planned_is_true():
    crit = CompositeConfig(
        mode=CombinationMode.AND_STRICT,
        criteria=[ConWipConfig(target_con_wip=2)],
    )
    assert due_date_ok(crit, _order(1), 100) is True


# =============================
# State transitions
# =============================


def test_wait_periodic_requests_next_tick_and_transitions_to_update():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, time_provider=_FakeTimeProvider(current_tick=10))
    state = _run(WaitState(TriggerConfig(mode="periodic"), TerminationConfig()), agent)
    assert state.next_state == UPDATE


def test_wait_event_passive_transitions_to_update():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx)
    state = _run(WaitState(TriggerConfig(mode="event"), TerminationConfig()), agent)
    assert state.next_state == UPDATE


def test_update_resets_counter_and_transitions_to_prioritise():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx)
    agent.set("released_this_cycle", 7)
    state = _run(UpdateState(InitConfig()), agent)
    assert state.next_state == PRIORITISE
    assert agent.get("released_this_cycle") == 0


def test_update_intakes_new_unfinished_order_into_empty_queue():
    order = _order(1)
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, state_model=_FakeStateModel(orders=[order]))
    state = _run(UpdateState(InitConfig()), agent)
    assert state.next_state == PRIORITISE
    assert ctx.order_queue == [order]
    assert agent.get("released_this_cycle") == 0


def test_update_intake_skips_delivered_order():
    delivered = _order(1, delivery_date_actual=datetime(2026, 10, 24))
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, state_model=_FakeStateModel(orders=[delivered]))
    _run(UpdateState(InitConfig()), agent)
    assert ctx.order_queue == []


def test_update_intake_is_idempotent_across_runs():
    order = _order(1)
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, state_model=_FakeStateModel(orders=[order]))
    _run(UpdateState(InitConfig()), agent)
    _run(UpdateState(InitConfig()), agent)
    assert ctx.order_queue == [order]
    assert ctx.order_queue.count(order) == 1


def test_update_intake_skips_order_already_in_queue():
    order = _order(1)
    ctx = OrderPoolContext()
    ctx.order_queue = [order]
    agent = _FakeReleaseAgent(ctx, state_model=_FakeStateModel(orders=[order]))
    _run(UpdateState(InitConfig()), agent)
    assert ctx.order_queue == [order]


def test_update_intake_skips_anchored_order():
    anchored = _order(1, release_date_actual=datetime(2026, 10, 24, 12))
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, state_model=_FakeStateModel(orders=[anchored]))
    _run(UpdateState(InitConfig()), agent)
    assert ctx.order_queue == []


def test_update_intake_mixed_orders_appends_only_new_unfinished():
    queued = _order(1, urgent=5)
    delivered = _order(2, delivery_date_actual=datetime(2026, 10, 24))
    anchored = _order(3, release_date_actual=datetime(2026, 10, 24, 12))
    fresh = _order(4, urgent=1)
    ctx = OrderPoolContext()
    ctx.order_queue = [queued]
    sm = _FakeStateModel(orders=[fresh, anchored, delivered, queued])
    agent = _FakeReleaseAgent(ctx, state_model=sm)
    _run(UpdateState(InitConfig()), agent)
    assert ctx.order_queue == [queued, fresh]


def test_update_seed_orders_false_skips_intake():
    order = _order(1)
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, state_model=_FakeStateModel(orders=[order]))
    _run(UpdateState(InitConfig(seed_orders=False)), agent)
    assert ctx.order_queue == []
    assert agent.get("released_this_cycle") == 0


def test_prioritise_rebuilds_sequence_and_transitions_to_next_candidate():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1, urgent=3), _order(2, urgent=1)]
    agent = _FakeReleaseAgent(ctx)
    state = _run(PrioritiseState(PriorityConfig(strategy="urgency")), agent)
    assert state.next_state == NEXT_CANDIDATE
    assert [o.identification for o in ctx.priority_sequence] == [1, 2]


def test_next_candidate_transitions_to_gate_wip_and_sets_candidate():
    ctx = OrderPoolContext()
    ctx.priority_sequence = [_order(1), _order(2)]
    agent = _FakeReleaseAgent(ctx)
    state = _run(NextCandidateState(), agent)
    assert state.next_state == GATE_WIP
    assert agent.get("current_candidate").identification == 1


def test_next_candidate_transitions_to_wait_when_exhausted():
    ctx = OrderPoolContext()
    ctx.priority_sequence = [_order(1)]
    ctx.cursor = 1  # already past the only candidate
    agent = _FakeReleaseAgent(ctx)
    state = _run(NextCandidateState(), agent)
    assert state.next_state == WAIT


def test_next_candidate_does_not_mutate_priority_sequence():
    ctx = OrderPoolContext()
    pool = [_order(1), _order(2), _order(3)]
    ctx.priority_sequence = pool
    agent = _FakeReleaseAgent(ctx)
    _run(NextCandidateState(), agent)
    _run(NextCandidateState(), agent)
    assert ctx.priority_sequence is pool  # same list object, not rebuilt
    assert [o.identification for o in ctx.priority_sequence] == [1, 2, 3]


def test_gate_wip_below_cap_transitions_to_gate_duedate():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, state_model=_FakeStateModel([_order(10)]))
    state = _run(GateWipState(ConWipConfig(target_con_wip=2)), agent)
    assert state.next_state == GATE_DUEDATE


def test_gate_wip_at_cap_transitions_to_wait():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(
        ctx, state_model=_FakeStateModel([_order(10), _order(11)])
    )
    state = _run(GateWipState(ConWipConfig(target_con_wip=2)), agent)
    assert state.next_state == WAIT


def test_gate_wip_no_cap_transitions_to_gate_duedate():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, state_model=_FakeStateModel([_order(10)]))
    state = _run(GateWipState(ImmediateConfig()), agent)
    assert state.next_state == GATE_DUEDATE


def test_gate_duedate_ok_transitions_to_ensure_order_agent():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, time_provider=_FakeTimeProvider(current_tick=100))
    agent.set("current_candidate", _order(1, release_date_planned=50))
    state = _run(GateDueDateState(PlannedStartDateConfig()), agent)
    assert state.next_state == ENSURE_ORDER_AGENT


def test_gate_duedate_not_ok_transitions_to_next_candidate():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, time_provider=_FakeTimeProvider(current_tick=100))
    agent.set("current_candidate", _order(1, release_date_planned=200))
    state = _run(GateDueDateState(PlannedStartDateConfig()), agent)
    assert state.next_state == NEXT_CANDIDATE


def test_ensure_order_agent_delegates_to_factory_and_transitions_to_dispatch():
    ctx = OrderPoolContext()
    factory = _FakeFactory()
    agent = _FakeReleaseAgent(ctx)
    order = _order(1)
    agent.set("current_candidate", order)
    state = _run(EnsureOrderAgentState(factory), agent)
    assert state.next_state == DISPATCH
    assert factory.calls == [1]


def test_dispatch_marks_negotiation_and_launches_send_cfp():
    from ofact.twin.agent_control_v2.behaviours.order_pool import OrderReleaseSendCFP

    ctx = OrderPoolContext()
    sentinel_cfp = object()
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    state = _run(DispatchState(cfp_builder=lambda o: sentinel_cfp), agent)
    assert state.next_state == AWAIT_PROPOSAL
    assert order.identification in ctx.in_negotiation  # marked
    assert len(agent.added_behaviours) == 1
    launched = agent.added_behaviours[0]
    assert isinstance(launched, OrderReleaseSendCFP)  # real behaviour, not a mock
    assert launched._cfp is sentinel_cfp  # builder output passed through


def test_dispatch_directs_cfp_at_ensured_order_agent():
    from ofact.twin.agent_control_v2.behaviours.order_pool import OrderReleaseSendCFP
    from ofact.twin.agent_control_v2.states.initiator import DirectAddressing

    ctx = OrderPoolContext()
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    agent.set("ensured_order_agent", _FakeOrderAgentHandle(jid="oa_1@localhost"))

    state = _run(DispatchState(cfp_builder=lambda o: object()), agent)

    assert state.next_state == AWAIT_PROPOSAL
    launched = agent.added_behaviours[0]
    assert isinstance(launched, OrderReleaseSendCFP)
    assert launched._receivers == ["oa_1@localhost"]  # handle JID passed through
    assert isinstance(launched.get_state("LOOKUP"), DirectAddressing)


def test_dispatch_without_ensured_handle_keeps_discovery_lookup():
    from ofact.twin.agent_control_v2.behaviours.order_pool import OrderReleaseSendCFP
    from ofact.twin.agent_control_v2.states.initiator import LookUpCandidates

    ctx = OrderPoolContext()
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    # no "ensured_order_agent" staged: pool mode must keep discovery intact

    _run(DispatchState(cfp_builder=lambda o: object()), agent)

    launched = agent.added_behaviours[0]
    assert isinstance(launched, OrderReleaseSendCFP)
    assert launched._receivers is None
    assert isinstance(launched.get_state("LOOKUP"), LookUpCandidates)


def test_await_proposal_stages_true_and_transitions_to_release_or_defer():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx)
    order = _order(1)
    agent.set("current_candidate", order)
    state = _run(AwaitProposalState(proposal_reader=lambda o: True), agent)
    assert state.next_state == RELEASE_OR_DEFER
    assert agent.get("proposal_accepted") is True


def test_await_proposal_stages_false_when_rejected():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", _order(1))
    _run(AwaitProposalState(proposal_reader=lambda o: False), agent)
    assert agent.get("proposal_accepted") is False


class _AdvancingTimeProvider(_FakeTimeProvider):
    """Time provider whose ``await_tick`` records requests and advances one tick."""

    def __init__(self, current_tick=0):
        super().__init__(current_tick=current_tick)
        self.requests = []

    async def await_tick(self, request):
        self.requests.append(request)
        self.current_tick += 1
        return self.current_tick


def test_await_proposal_polls_until_accepted_within_await_budget():
    ctx = OrderPoolContext()
    provider = _AdvancingTimeProvider(current_tick=100)
    agent = _FakeReleaseAgent(ctx, time_provider=provider)
    agent.set("current_candidate", _order(1))
    polls = []

    def reader(order):
        polls.append(order.identification)
        return len(polls) >= 3  # accepted on the third poll

    state = _run(
        AwaitProposalState(
            reader, ExecutionConfig(max_simultaneously_released=1, max_await_ticks=3)
        ),
        agent,
    )
    assert state.next_state == RELEASE_OR_DEFER
    assert agent.get("proposal_accepted") is True
    assert len(provider.requests) == 2  # two one-tick waits between three polls
    assert [r.wake_self_at_tick for r in provider.requests] == [101, 102]


def test_await_proposal_defers_when_await_budget_exhausted():
    ctx = OrderPoolContext()
    provider = _AdvancingTimeProvider(current_tick=0)
    agent = _FakeReleaseAgent(ctx, time_provider=provider)
    agent.set("current_candidate", _order(1))

    _run(
        AwaitProposalState(
            lambda o: False,
            ExecutionConfig(max_simultaneously_released=1, max_await_ticks=2),
        ),
        agent,
    )
    assert agent.get("proposal_accepted") is False
    assert len(provider.requests) == 2  # budget fully consumed, then defer


def test_await_proposal_immediate_accept_consumes_no_wait_ticks():
    ctx = OrderPoolContext()
    provider = _AdvancingTimeProvider(current_tick=7)
    agent = _FakeReleaseAgent(ctx, time_provider=provider)
    agent.set("current_candidate", _order(1))

    _run(
        AwaitProposalState(
            lambda o: True,
            ExecutionConfig(max_simultaneously_released=1, max_await_ticks=3),
        ),
        agent,
    )
    assert agent.get("proposal_accepted") is True
    assert provider.requests == []  # no wait tick spent on an instant acceptance


def test_release_or_defer_accepts_increments_and_continues_below_cap():
    ctx = OrderPoolContext()
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    agent.set("proposal_accepted", True)
    agent.set("released_this_cycle", 0)
    state = _run(
        ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent
    )
    assert state.next_state == NEXT_CANDIDATE  # 1 < 2 -> continue
    assert agent.get("released_this_cycle") == 1
    assert order.identification not in ctx.in_negotiation  # unmarked


def test_release_or_defer_reaches_cap_ends_cycle_to_wait():
    ctx = OrderPoolContext()
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    agent.set("proposal_accepted", True)
    agent.set("released_this_cycle", 1)  # already at cap of 2 after this accept
    state = _run(
        ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent
    )
    assert state.next_state == WAIT  # 2 < 2 is False -> end cycle
    assert agent.get("released_this_cycle") == 2


def test_release_or_defer_defers_unmarks_and_continues():
    ctx = OrderPoolContext()
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    agent.set("proposal_accepted", False)
    agent.set("released_this_cycle", 0)
    state = _run(
        ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent
    )
    assert state.next_state == NEXT_CANDIDATE  # deferred, but drain continues
    assert agent.get("released_this_cycle") == 0  # not incremented
    assert order.identification not in ctx.in_negotiation  # still unmarked


# =============================
# ENSURE_ORDER_AGENT: handle staging (T-0082)
# =============================


def test_ensure_order_agent_stages_the_factory_handle():
    ctx = OrderPoolContext()
    handle = _FakeOrderAgentHandle()
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", _order(1))
    state = _run(EnsureOrderAgentState(_HandleFactory(handle)), agent)
    assert state.next_state == DISPATCH
    assert agent.get("ensured_order_agent") is handle  # staged, not discarded


def test_ensure_order_agent_stages_none_from_none_returning_factory():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", _order(1))
    state = _run(EnsureOrderAgentState(_FakeFactory()), agent)
    assert state.next_state == DISPATCH
    assert agent.get("ensured_order_agent") is None  # pool mode / test fake


# =============================
# RELEASE_OR_DEFER: award path writes the released ledger (T-0114)
# =============================


def test_release_or_defer_acceptance_writes_the_released_ledger():
    ctx = OrderPoolContext()
    handle = _FakeOrderAgentHandle()
    handle.jid = "order_agent_1@localhost"
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    agent.set("proposal_accepted", True)
    agent.set("released_this_cycle", 0)
    agent.set("ensured_order_agent", handle)
    _run(ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent)
    assert (ctx.released, getattr(handle, "released", False)) == (
        {1: "order_agent_1@localhost"},
        False,  # no attribute is written on the Order Agent
    )


def test_release_or_defer_acceptance_tolerates_none_handle():
    ctx = OrderPoolContext()
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    agent.set("proposal_accepted", True)
    agent.set("released_this_cycle", 0)
    agent.set("ensured_order_agent", None)  # pool mode / test fake
    state = _run(
        ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent
    )
    assert state.next_state == NEXT_CANDIDATE
    assert ctx.order_agents == []  # nothing to register


def test_release_or_defer_acceptance_registers_no_duplicate():
    ctx = OrderPoolContext()
    handle = _FakeOrderAgentHandle()
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    agent.set("proposal_accepted", True)
    agent.set("released_this_cycle", 0)
    agent.set("ensured_order_agent", handle)
    ctx.order_agents.append(handle)  # already registered from a prior cycle
    _run(ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent)
    assert ctx.order_agents == [handle]  # identity check: appended once only


def test_release_or_defer_defer_does_not_mark_or_register_the_handle():
    ctx = OrderPoolContext()
    handle = _FakeOrderAgentHandle()
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    agent.set("proposal_accepted", False)
    agent.set("released_this_cycle", 0)
    agent.set("ensured_order_agent", handle)
    _run(ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent)
    assert handle.released is False  # deferred -> stays falsy
    assert ctx.order_agents == []


# =============================
# WAIT: the WIP-drop impulse (T-0082)
# =============================


def test_wait_consuming_release_requested_starts_cycle_immediately():
    ctx = OrderPoolContext()
    ctx.release_requested = True  # set by the completion behaviour (Block 5)
    agent = _FakeReleaseAgent(ctx, time_provider=_FakeTimeProvider(current_tick=99))
    state = _run(WaitState(TriggerConfig(mode="event"), TerminationConfig()), agent)
    assert state.next_state == UPDATE  # impulse consumed -> cycle starts now
    assert ctx.release_requested is False  # flag cleared
    # passive event mode: no tick requested — the flag alone released the cycle


def test_wait_without_release_requested_keeps_periodic_behaviour():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx, time_provider=_FakeTimeProvider(current_tick=10))
    state = _run(WaitState(TriggerConfig(mode="periodic"), TerminationConfig()), agent)
    assert state.next_state == UPDATE
    assert ctx.release_requested is False


def test_wait_periodic_with_an_order_to_release_requests_the_next_interval():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    provider = _AdvancingTimeProvider(current_tick=10)
    _run(
        WaitState(TriggerConfig(mode="periodic"), TerminationConfig()),
        _FakeReleaseAgent(ctx, time_provider=provider),
    )
    assert [r.wake_self_at_tick for r in provider.requests] == [11]


def test_wait_periodic_with_nothing_to_release_waits_passively():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1, release_date_actual=datetime(2026, 10, 24))]
    provider = _AdvancingTimeProvider(current_tick=10)
    _run(
        WaitState(TriggerConfig(mode="periodic"), TerminationConfig()),
        _FakeReleaseAgent(ctx, time_provider=provider),
    )
    assert [r.wake_self_at_tick for r in provider.requests] == [-1]  # T-0125


# =============================
# WAIT: TerminationConfig bounds, WAIT -> FINAL (T-0083)
# =============================


def test_wait_orders_bound_hit_transitions_to_final():
    ctx = OrderPoolContext()
    ctx.released_orders_total = 3
    agent = _FakeReleaseAgent(ctx)
    state = _run(
        WaitState(TriggerConfig(), TerminationConfig(max_released_orders=3)), agent
    )
    # inclusive >= : total == bound ends the release loop
    assert state.next_state == FINAL


def test_wait_time_bound_hit_transitions_to_final():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(
        ctx, time_provider=_FakeTimeProvider(current_tick=4)
    )  # elapsed 20 min at 5 min/tick
    state = _run(
        WaitState(
            TriggerConfig(),
            TerminationConfig(max_simulation_time=timedelta(minutes=20)),
        ),
        agent,
    )
    assert state.next_state == FINAL


def test_wait_bounds_not_reached_starts_next_cycle():
    ctx = OrderPoolContext()
    ctx.released_orders_total = 2
    agent = _FakeReleaseAgent(ctx, time_provider=_FakeTimeProvider(current_tick=1))
    state = _run(
        WaitState(
            TriggerConfig(),
            TerminationConfig(
                max_released_orders=5, max_simulation_time=timedelta(hours=1)
            ),
        ),
        agent,
    )
    assert state.next_state == UPDATE


def test_wait_without_bounds_ignores_released_total():
    ctx = OrderPoolContext()
    ctx.released_orders_total = 10  # no bound configured -> the total is irrelevant
    agent = _FakeReleaseAgent(ctx)
    state = _run(WaitState(TriggerConfig(), TerminationConfig()), agent)
    assert state.next_state == UPDATE


# =============================
# Pure helper: release_anchor_time (T-0081)
# =============================


def test_release_anchor_time_none_anchor_falls_back_to_current_time():
    order = _order(1)
    assert release_anchor_time(order, datetime(2026, 10, 24, 12, 0)) == datetime(
        2026, 10, 24, 12, 0
    )


def test_release_anchor_time_keeps_earlier_existing_anchor():
    order = _order(1, release_date_actual=datetime(2026, 10, 24, 8, 0))
    assert release_anchor_time(order, datetime(2026, 10, 24, 12, 0)) == datetime(
        2026, 10, 24, 8, 0
    )


def test_release_anchor_time_later_existing_anchor_moves_to_current_time():
    order = _order(1, release_date_actual=datetime(2026, 10, 24, 18, 0))
    assert release_anchor_time(order, datetime(2026, 10, 24, 12, 0)) == datetime(
        2026, 10, 24, 12, 0
    )


# =============================
# RELEASE_OR_DEFER: pool-exit anchor on acceptance (T-0081)
# =============================


def test_release_or_defer_acceptance_reads_anchor_from_time_provider():
    ctx = OrderPoolContext()
    order = _order(1)
    provider = _FakeTimeProvider(
        current_tick=3,
        simulation_start=datetime(2026, 10, 24, 12, 0),
        tick_duration=timedelta(minutes=5),
    )
    agent = _FakeReleaseAgent(ctx, time_provider=provider)
    agent.set("current_candidate", order)
    agent.set("proposal_accepted", True)
    agent.set("released_this_cycle", 0)
    _run(ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent)
    assert order.release_date_actual == datetime(2026, 10, 24, 12, 15)


def test_release_or_defer_acceptance_keeps_earlier_existing_anchor():
    ctx = OrderPoolContext()
    earlier = datetime(2026, 10, 24, 8, 0)
    order = _order(1, release_date_actual=earlier)  # leftover from a FAILED round
    agent = _FakeReleaseAgent(
        ctx,
        time_provider=_FakeTimeProvider(
            current_tick=3,
            simulation_start=datetime(2026, 10, 24, 12, 0),
            tick_duration=timedelta(minutes=5),
        ),
    )
    agent.set("current_candidate", order)
    agent.set("proposal_accepted", True)
    agent.set("released_this_cycle", 0)
    _run(ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent)
    assert order.release_date_actual == earlier


def test_release_or_defer_defer_leaves_anchor_untouched():
    ctx = OrderPoolContext()
    order = _order(1)
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", order)
    agent.set("proposal_accepted", False)
    agent.set("released_this_cycle", 0)
    _run(ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent)
    assert order.release_date_actual is None


# =============================
# Integration: the drain loop (manual cycle drive)
# =============================


def _build_states(
    trigger,
    termination,
    priority,
    criterion,
    execution,
    factory,
    cfp_builder,
    proposal_reader,
    init=None,
):
    """Build all 11 release states with injected config/callables (T-0056 wires
    the real FSM behaviour; this helper only assembles the state set)."""
    return {
        WAIT: WaitState(trigger, termination),
        UPDATE: UpdateState(init or InitConfig()),
        PRIORITISE: PrioritiseState(priority),
        NEXT_CANDIDATE: NextCandidateState(),
        GATE_WIP: GateWipState(criterion),
        GATE_DUEDATE: GateDueDateState(criterion),
        ENSURE_ORDER_AGENT: EnsureOrderAgentState(factory),
        DISPATCH: DispatchState(cfp_builder),
        AWAIT_PROPOSAL: AwaitProposalState(proposal_reader),
        RELEASE_OR_DEFER: ReleaseOrDeferState(execution),
        FINAL: FinalState(),
    }


def _drive(states, agent, start=WAIT, max_steps=80):
    """Manually drive the cycle: run each state, follow ``next_state`` until it
    reaches ``WAIT`` (cycle end) or ``None``. Returns the visited state names."""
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


def test_drain_loop_releases_until_wip_cap_then_waits():
    counter = _WipCounter()
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(i, urgent=None) for i in range(1, 6)]  # 5 releasable
    state_model = _CountingStateModel(counter)
    factory = _FakeFactory()

    def reader(order):
        counter.released += 1  # each accepted proposal grows WIP
        return True

    states = _build_states(
        trigger=TriggerConfig(),
        termination=TerminationConfig(),
        priority=PriorityConfig(strategy="fifo"),
        criterion=ConWipConfig(target_con_wip=2),
        execution=ExecutionConfig(max_simultaneously_released=10),
        factory=factory,
        cfp_builder=lambda o: object(),
        proposal_reader=reader,
    )
    agent = _FakeReleaseAgent(ctx, state_model=state_model)
    visited = _drive(states, agent)

    assert visited[-1] == WAIT
    # 2 releases then the 3rd candidate hits the WIP cap at GATE_WIP -> WAIT.
    assert counter.released == 2
    assert factory.calls == [1, 2]
    assert ctx.cursor == 3  # advanced past O3 before the cap stopped the cycle


def test_drain_loop_respects_per_cycle_cap():
    counter = _WipCounter()
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(i) for i in range(1, 6)]
    state_model = _CountingStateModel(counter)
    factory = _FakeFactory()

    def reader(order):
        counter.released += 1
        return True

    states = _build_states(
        trigger=TriggerConfig(),
        termination=TerminationConfig(),
        priority=PriorityConfig(strategy="fifo"),
        criterion=ConWipConfig(target_con_wip=10),  # WIP cap well above per-cycle
        execution=ExecutionConfig(max_simultaneously_released=2),
        factory=factory,
        cfp_builder=lambda o: object(),
        proposal_reader=reader,
    )
    agent = _FakeReleaseAgent(ctx, state_model=state_model)
    visited = _drive(states, agent)

    assert visited[-1] == WAIT
    assert counter.released == 2  # per-cycle cap (2) ends the cycle, not WIP
    assert factory.calls == [1, 2]


def test_drain_loop_drains_to_exhaustion_when_caps_high():
    counter = _WipCounter()
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1), _order(2)]  # only 2 candidates
    state_model = _CountingStateModel(counter)
    factory = _FakeFactory()

    def reader(order):
        counter.released += 1
        return True

    states = _build_states(
        trigger=TriggerConfig(),
        termination=TerminationConfig(),
        priority=PriorityConfig(strategy="fifo"),
        criterion=ImmediateConfig(),  # no WIP cap
        execution=ExecutionConfig(max_simultaneously_released=10),
        factory=factory,
        cfp_builder=lambda o: object(),
        proposal_reader=reader,
    )
    agent = _FakeReleaseAgent(ctx, state_model=state_model)
    visited = _drive(states, agent)

    assert visited[-1] == WAIT
    # both orders released; NEXT_CANDIDATE exhausted -> WAIT
    assert counter.released == 2
    assert factory.calls == [1, 2]
    assert ctx.cursor == 2


def test_drain_loop_accepted_order_is_not_redispatched_next_cycle():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1), _order(2)]
    factory = _FakeFactory()

    def reader(order):
        return order.identification == 1  # only O1 is ever accepted

    states = _build_states(
        trigger=TriggerConfig(),
        termination=TerminationConfig(),
        priority=PriorityConfig(strategy="fifo"),
        criterion=ImmediateConfig(),  # no WIP cap
        execution=ExecutionConfig(max_simultaneously_released=10),
        factory=factory,
        cfp_builder=lambda o: object(),
        proposal_reader=reader,
    )
    agent = _FakeReleaseAgent(ctx)
    _drive(states, agent)  # cycle 1: O1 accepted (anchored), O2 deferred
    _drive(states, agent)  # cycle 2: O1 skipped, O2 re-offered and deferred again

    o1, o2 = ctx.order_queue
    assert o1.release_date_actual is not None  # pool-exit anchor written on accept
    assert o2.release_date_actual is None  # deferred -> no anchor, stays dispatchable
    # O1 never re-dispatched (no double release); O2 re-offered in cycle 2
    assert factory.calls == [1, 2, 2]


def test_drain_loop_intake_does_not_re_add_accepted_order_after_completion():
    o1 = _order(1)
    o2 = _order(2)
    ctx = OrderPoolContext()
    ctx.order_queue = [o1, o2]
    factory = _FakeFactory()

    def reader(order):
        return order.identification == 1  # only O1 is ever accepted

    states = _build_states(
        trigger=TriggerConfig(),
        termination=TerminationConfig(),
        priority=PriorityConfig(strategy="fifo"),
        criterion=ImmediateConfig(),  # no WIP cap
        execution=ExecutionConfig(max_simultaneously_released=10),
        factory=factory,
        cfp_builder=lambda o: object(),
        proposal_reader=reader,
    )
    # state model keeps reporting both orders (stale view, as in a real cycle)
    agent = _FakeReleaseAgent(ctx, state_model=_FakeStateModel(orders=[o1, o2]))
    _drive(states, agent)  # cycle 1: O1 accepted (anchored), O2 deferred
    ctx.order_queue.remove(o1)  # completion handler removed O1 from the pool
    _drive(states, agent)  # cycle 2: intake must not re-enter anchored O1

    assert o1 not in ctx.order_queue  # accepted order never re-enters the pool
    assert o2 in ctx.order_queue  # deferred order stays dispatchable
    assert factory.calls == [1, 2, 2]  # O1 never re-dispatched


# =============================
# TimeProvider: tick→datetime mapping (T-0081)
# =============================


def test_get_datetime_maps_tick_linearly():
    provider = _RealTestTimeProvider(agent=None)
    provider.simulation_start = datetime(2026, 10, 24, 8, 0)
    provider.tick_duration = timedelta(minutes=5)
    assert provider.get_datetime(12) == datetime(2026, 10, 24, 9, 0)


def test_get_datetime_defaults_to_current_tick():
    provider = _RealTestTimeProvider(agent=None)
    provider.simulation_start = datetime(2026, 10, 24, 8, 0)
    provider.tick_duration = timedelta(hours=1)
    provider.current_tick = 3
    assert provider.get_datetime() == datetime(2026, 10, 24, 11, 0)


# Reference the module so static analyzers keep the import (used for the
# lazy settings-stub patching at import time, exercised by every test above).
_ = rel


# =============================
# Event-driven release: no tick-wise polling
# =============================


class _JumpingTimeProvider(_FakeTimeProvider):
    """Time provider whose ``await_tick`` records requests and jumps to the wake tick."""

    def __init__(self, current_tick=0):
        super().__init__(current_tick=current_tick)
        self.requests = []

    async def await_tick(self, request):
        self.requests.append(request)
        self.current_tick = request.wake_self_at_tick
        return self.current_tick


def test_wait_event_continues_a_capped_cycle_without_waiting():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    provider = _AdvancingTimeProvider(current_tick=10)
    agent = _FakeReleaseAgent(ctx, time_provider=provider)
    agent.set("cycle_capped", True)
    state = _run(WaitState(TriggerConfig(mode="event"), TerminationConfig()), agent)
    assert state.next_state == UPDATE
    assert provider.requests == []
    assert agent.get("cycle_capped") is False


def test_wait_periodic_ignores_cycle_capped():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    provider = _AdvancingTimeProvider(current_tick=10)
    agent = _FakeReleaseAgent(ctx, time_provider=provider)
    agent.set("cycle_capped", True)
    _run(WaitState(TriggerConfig(mode="periodic"), TerminationConfig()), agent)
    assert [r.wake_self_at_tick for r in provider.requests] == [11]


def test_wait_event_with_an_order_to_release_waits_passively():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    provider = _AdvancingTimeProvider(current_tick=10)
    _run(
        WaitState(TriggerConfig(mode="event"), TerminationConfig(), ConWipConfig(3)),
        _FakeReleaseAgent(ctx, time_provider=provider),
    )
    assert [r.wake_self_at_tick for r in provider.requests] == [-1]


def test_wait_event_wakes_at_the_earliest_held_back_planned_start():
    ctx = OrderPoolContext()
    ctx.order_queue = [
        _order(1, release_date_planned=50),
        _order(2, release_date_planned=30),
    ]
    provider = _AdvancingTimeProvider(current_tick=10)
    _run(
        WaitState(
            TriggerConfig(mode="event"), TerminationConfig(), PlannedStartDateConfig()
        ),
        _FakeReleaseAgent(ctx, time_provider=provider),
    )
    assert [r.wake_self_at_tick for r in provider.requests] == [30]


def test_next_planned_start_tick_ignores_released_and_reached_orders():
    ctx = OrderPoolContext()
    ctx.order_queue = [
        _order(1, release_date_planned=5),  # reached at tick 10
        _order(2, release_date_planned=40, release_date_actual=datetime(2026, 1, 1)),
    ]
    assert next_planned_start_tick(PlannedStartDateConfig(), ctx, 10) == -1


def test_next_planned_start_tick_without_criterion_is_passive():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1, release_date_planned=50)]
    assert next_planned_start_tick(None, ctx, 10) == -1


def test_release_or_defer_at_cap_marks_the_cycle_capped():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", _order(1))
    agent.set("proposal_accepted", True)
    agent.set("released_this_cycle", 0)
    _run(ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=1)), agent)
    assert agent.get("cycle_capped") is True


def test_release_or_defer_below_cap_does_not_mark_the_cycle_capped():
    ctx = OrderPoolContext()
    agent = _FakeReleaseAgent(ctx)
    agent.set("current_candidate", _order(1))
    agent.set("proposal_accepted", True)
    agent.set("released_this_cycle", 0)
    _run(ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), agent)
    assert agent.get("cycle_capped") is None


def test_await_proposal_event_driven_waits_once_for_the_deadline():
    ctx = OrderPoolContext()
    provider = _AdvancingTimeProvider(current_tick=100)  # woken early, one tick on
    agent = _FakeReleaseAgent(ctx, time_provider=provider)
    agent.set("current_candidate", _order(1))
    reads = []

    def reader(order):
        reads.append(order.identification)
        return len(reads) >= 2  # accepted after the first wake-up

    _run(
        AwaitProposalState(
            reader,
            ExecutionConfig(max_simultaneously_released=1, max_await_ticks=3),
            event_driven=True,
        ),
        agent,
    )
    assert agent.get("proposal_accepted") is True
    assert [r.wake_self_at_tick for r in provider.requests] == [103]


def test_await_proposal_event_driven_defers_at_the_deadline():
    ctx = OrderPoolContext()
    provider = _JumpingTimeProvider(current_tick=0)
    agent = _FakeReleaseAgent(ctx, time_provider=provider)
    agent.set("current_candidate", _order(1))
    state = _run(
        AwaitProposalState(
            lambda o: False,
            ExecutionConfig(max_simultaneously_released=1, max_await_ticks=3),
            event_driven=True,
        ),
        agent,
    )
    assert state.next_state == RELEASE_OR_DEFER
    assert agent.get("proposal_accepted") is False
    assert [r.wake_self_at_tick for r in provider.requests] == [3]
