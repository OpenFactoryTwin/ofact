# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the pytest module for completion handling (T-0082).

Covers concept Block 5 end to end at the state level: the Order-Agent CLOSE
state sets ``.completed`` and reports the ``OrderOutcome`` (DONE and FAILED)
to the requester as a ``CompletionReport``; the OPA HANDLE state consumes the
report, removes the order from the pool and sets the release-impulse flag
(idempotent for duplicates, FAILED handled like DONE); the report travels the
real SPADE message from CLOSE to HANDLE (round trip); and the
``ACTIVE_ORDER_AGENTS`` WIP measure drops once the order agent completes. The
states are driven directly (``state.agent = fake; asyncio.run(state.run())``);
only external boundaries (XMPP container, traces) are stubbed.

Usage example::

    .venv-wsl/bin/python -m pytest \\
        ofact/twin/agent_control_v2/tests/test_completion_handling.py -q
"""

# Imports Part 1: Standard Imports
import asyncio
from datetime import datetime
from pathlib import Path
from uuid import uuid4

# Imports Part 2: PIP Imports
from spade.message import Message

# Imports Part 3: Project Imports
import ofact.settings

# Pre-existing env import block (out of scope for T-0038): v2's time_provider and
# contact_provider read TIME_PROVIDER_* / CONTACT_PROVIDER_* from ofact.settings
# at import time. conftest patches setup_dual_logger but not these; stub them here
# BEFORE importing the behaviour modules (-> states.basic -> time_provider).
for _n in (
    "TIME_PROVIDER_PORT",
    "TIME_PROVIDER_URL",
    "TIME_PROVIDER_TIMEOUT",
    "CONTACT_PROVIDER_PORT",
    "CONTACT_PROVIDER_URL",
):
    setattr(ofact.settings, _n, 0)

from ofact.twin.agent_control_v2.agent_context.order import (  # noqa: E402
    OrderProgress,
)
from ofact.twin.agent_control_v2.agent_context.order_pool import (  # noqa: E402
    OrderPoolContext,
)
from ofact.twin.agent_control_v2.behaviours.order import (  # noqa: E402
    _IDLE,
    _CloseState,
)
from ofact.twin.agent_control_v2.behaviours.order_pool import (  # noqa: E402
    _COMPLETION_IDLE,
    _HandleCompletionState,
)
from ofact.twin.agent_control_v2.utils.release_strategies import WipState  # noqa: E402
from ofact.twin.agent_control_v2.config.release_config import (  # noqa: E402
    WipMeasure,
    ExecutionConfig,
)
from ofact.twin.agent_control_v2.states.release import (  # noqa: E402
    ReleaseOrDeferState,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (  # noqa: E402
    CompletionReport,
    PriorityChart,
    ValueAddedProcessNode,
)
from ofact.twin.agent_control_v2.services.stock_provider import (  # noqa: E402
    StockProvider,
)
from ofact.twin.state_model.sales import Order  # noqa: E402


# ----------------------------
# Test helpers (collaborator stubs only)
# ----------------------------


class _FakeTimeProvider:
    """Time provider with a fixed tick and datetime."""

    def __init__(self, current_tick=0):
        self.current_tick = current_tick

    def get_datetime(self, tick=None):
        return datetime(2026, 10, 24, 12, 0)


class _FakeContainer:
    """XMPP container stand-in: captures the messages a behaviour sends."""

    def __init__(self):
        self.sent = []

    async def send(self, msg, behaviour):
        self.sent.append(msg)


class _FakeTraces:
    """SPADE traces stand-in: records appended messages."""

    def __init__(self):
        self.entries = []

    def append(self, msg, category=None):
        self.entries.append(msg)


class _FakeOa:
    """Order-Agent stand-in driving ``_CloseState``: order progress, the
    bookkeeping flags and the SPADE send collaborators."""

    def __init__(self, progress):
        self.order_progress = progress
        self.time_provider = _FakeTimeProvider(current_tick=7)
        self.completed = False
        self.name = "order_agent_42"
        self.jid = "order_agent_42@localhost"
        self.container = _FakeContainer()
        self.traces = _FakeTraces()


class _FakeOpa:
    """Order-Pool-Agent stand-in: knowledge base, context, order-to-CFP map."""

    def __init__(self, context=None):
        self.context = context or OrderPoolContext()
        self.time_provider = _FakeTimeProvider()
        self.name = "opa"
        self._kb = {}
        self._order_to_cfp = {}

    def set(self, key, value):
        self._kb[key] = value

    def get(self, key):
        return self._kb.get(key)


class _FakeOrderAgentHandle:
    """Factory handle stand-in exposing the WIP-measure contract."""

    def __init__(self):
        self.released = False
        self.completed = False


def _order(identification):
    """Build a real ``Order`` with only an identification."""
    return Order(identification=identification)


def _run(state, agent):
    """Bind ``agent`` to ``state`` and run it once; return ``state``."""
    state.agent = agent
    asyncio.run(state.run())
    return state


def _close_state(tick_requests):
    """Build the CLOSE state with a capturing ``add_tick_request`` fn."""
    return _CloseState(next_state=_IDLE, add_tick_request_fn=tick_requests.append)


def _handle_state():
    """Build the HANDLE state with an empty mailbox to pre-fill."""
    state = _HandleCompletionState(next_state=_COMPLETION_IDLE)
    state.queue = asyncio.Queue()
    return state


def _done_progress(order_id, requester_id="opa@localhost", request_id=None):
    """Progress holding one finished (DONE) record (empty MVP work order)."""
    progress = OrderProgress(owner_agent_id="order_agent_42")
    progress.add_record(
        order_id=order_id,
        priority_chart=PriorityChart(
            product_configuration_id="mvp", vaps={}
        ),  # empty VAP graph -> DONE
        current_tick=0,
        requester_id=requester_id,
        request_id=request_id,
    )
    return progress


def _failed_progress(order_id, requester_id="opa@localhost", request_id=None):
    """Progress holding one FAILED record (single VAP, retry budget 0)."""
    progress = OrderProgress(owner_agent_id="order_agent_42")
    progress.add_record(
        order_id=order_id,
        priority_chart=PriorityChart(
            product_configuration_id="mvp",
            vaps={1: ValueAddedProcessNode(id=1, name="mvp")},
        ),
        current_tick=0,
        requester_id=requester_id,
        request_id=request_id,
    )
    progress.get_possible_vaps(order_id)
    progress.mark_vaps_requested(order_id, {0: uuid4()}, current_tick=0)
    progress.end_planning_cycle(order_id, [0], current_tick=0)
    progress.set_vap_result(
        order_id, 0, completed=False, current_tick=1, retry_budget=0
    )
    return progress


def _open_progress(order_id, requester_id="opa@localhost"):
    """Progress holding one still-running record (one eligible VAP)."""
    progress = OrderProgress(owner_agent_id="order_agent_42")
    progress.add_record(
        order_id=order_id,
        priority_chart=PriorityChart(
            product_configuration_id="mvp",
            vaps={1: ValueAddedProcessNode(id=1, name="mvp")},
        ),
        current_tick=0,
        requester_id=requester_id,
    )
    return progress


def _completion_report(request_id, outcome="DONE"):
    report = CompletionReport(
        request_id=request_id,
        order_id=uuid4(),
        sender_id="order_agent_42@localhost",
        outcome=outcome,
        finished_tick=5,
    )
    return report


def _completion_message(report):
    """Wrap a ``CompletionReport`` in the SPADE message the OPA receives."""
    return Message(to="opa@localhost", body=report.model_dump_json())


# =============================
# _CloseState: OA close path
# =============================


def test_close_sets_completed_reports_done_and_drops_record():
    request_id = uuid4()
    agent = _FakeOa(_done_progress(uuid4(), request_id=request_id))
    tick_requests = []
    state = _run(_close_state(tick_requests), agent)
    assert state.next_state == _IDLE
    assert agent.completed is True  # frees the WIP slot
    assert agent.order_progress.iter_records() == []  # record dropped
    assert len(agent.container.sent) == 1
    report = CompletionReport.model_validate_json(agent.container.sent[0].body)
    assert report.outcome == "DONE"
    assert report.request_id == request_id
    assert report.finished_tick == 7  # time provider tick
    assert len(tick_requests) == 1  # requester is woken immediately
    assert tick_requests[0].client_id == agent.name
    assert tick_requests[0].wake_targets_immediately == ["opa@localhost"]


def test_close_reports_failed_outcome_like_done():
    request_id = uuid4()
    agent = _FakeOa(_failed_progress(uuid4(), request_id=request_id))
    _run(_close_state([]), agent)
    assert agent.completed is True
    assert agent.order_progress.iter_records() == []
    report = CompletionReport.model_validate_json(agent.container.sent[0].body)
    assert report.outcome == "FAILED"  # same close path as DONE


def test_close_without_requester_sends_no_report_but_still_completes():
    agent = _FakeOa(_done_progress(uuid4(), requester_id=None))
    tick_requests = []
    _run(_close_state(tick_requests), agent)
    assert agent.completed is True
    assert agent.order_progress.iter_records() == []
    assert agent.container.sent == []
    assert tick_requests == []


def test_close_leaves_unfinished_orders_untouched():
    order_id = uuid4()
    agent = _FakeOa(_open_progress(order_id))
    _run(_close_state([]), agent)
    assert agent.completed is False
    assert agent.container.sent == []
    assert [r.order_id for r in agent.order_progress.iter_records()] == [order_id]


# E-018 Q14: the OA completes its StateModel Order like agent_control (v1)


def _oa_with_order(progress, f, main_part):
    StockProvider(f.state_model).activate()
    for record in progress.iter_records():
        record.main_part_id = main_part.identification
    agent = _FakeOa(progress)
    agent.order = Order(identification=1, product_classes=[main_part.entity_type])
    return agent


def _main_part(f):
    return sorted(f.shirts, key=lambda s: s.identification)[0]


def test_close_done_sets_delivery_date_and_product_of_the_order(mini_factory):
    part = _main_part(mini_factory)
    agent = _oa_with_order(_done_progress(uuid4()), mini_factory, part)
    try:
        _run(_close_state([]), agent)
    finally:
        StockProvider.deactivate()
    order = agent.order
    assert (order.delivery_date_actual, order.end_time_actual, order.products) == (
        datetime(2026, 10, 24, 12, 0),
        datetime(2026, 10, 24, 12, 0),
        [part],
    )
    assert order.is_finished()


def test_close_failed_leaves_the_order_unfinished(mini_factory):
    part = _main_part(mini_factory)
    agent = _oa_with_order(_failed_progress(uuid4()), mini_factory, part)
    try:
        _run(_close_state([]), agent)
    finally:
        StockProvider.deactivate()
    assert (agent.order.is_finished(), agent.order.products) == (False, [])


def _t_shirt_state_model():
    from ofact.twin.repository_services.persistence import deserialize_state_model

    path = (
        Path(__file__).resolve().parents[4]
        / "projects"
        / "t_shirt"
        / "models"
        / "state"
        / "t_shirt_factory.xlsx"
    )
    return deserialize_state_model(source_file_path=path, deserialization_required=True)


def _done_progress_with_vap(order_id, vap):
    progress = OrderProgress(owner_agent_id="order_agent_42")
    progress.add_record(
        order_id=order_id,
        priority_chart=PriorityChart(
            product_configuration_id="mvp",
            vaps={
                vap.identification: ValueAddedProcessNode(
                    id=vap.identification, name=vap.name
                )
            },
        ),
        current_tick=0,
        requester_id="opa@localhost",
    )
    progress.get_possible_vaps(order_id)
    progress.mark_vaps_requested(order_id, {0: uuid4()}, current_tick=0)
    progress.end_planning_cycle(order_id, [0], current_tick=0)
    progress.set_vap_result(order_id, 0, completed=True, current_tick=1, retry_budget=0)
    return progress


def test_close_done_completes_the_features_of_the_order():
    state_model = _t_shirt_state_model()
    vap = next(
        p for p in state_model.get_value_added_processes() if p.feature is not None
    )
    agent = _FakeOa(_done_progress_with_vap(uuid4(), vap))
    agent.order = Order(identification=1, features_requested=[vap.feature])
    StockProvider(state_model).activate()
    try:
        _run(_close_state([]), agent)
    finally:
        StockProvider.deactivate()
    assert (agent.order.features_requested, agent.order.features_completed) == (
        [],
        [vap.feature],
    )


# =============================
# _HandleCompletionState: OPA pool exit + impulse
# =============================


def test_handle_completion_removes_order_and_requests_release():
    request_id = uuid4()
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1), _order(2)]
    ctx.register_release(1, "order_agent_1@localhost", request_id)
    opa = _FakeOpa(ctx)
    state = _handle_state()
    state.queue.put_nowait(_completion_message(_completion_report(request_id)))
    _run(state, opa)
    assert state.next_state == _COMPLETION_IDLE
    assert [o.identification for o in ctx.order_queue] == [2]  # order left the pool
    assert (ctx.released, ctx.released_requests) == ({}, {})  # ledger entry removed
    assert ctx.release_requested is True  # WIP-drop impulse


def test_handle_completion_failed_outcome_removes_order_like_done():
    request_id = uuid4()
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    ctx.register_release(1, "order_agent_1@localhost", request_id)
    opa = _FakeOpa(ctx)
    state = _handle_state()
    state.queue.put_nowait(
        _completion_message(_completion_report(request_id, outcome="FAILED"))
    )
    _run(state, opa)
    assert ctx.order_queue == []
    assert ctx.release_requested is True


def test_handle_completion_duplicate_report_is_idempotent():
    request_id = uuid4()
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    ctx.register_release(1, "order_agent_1@localhost", request_id)
    opa = _FakeOpa(ctx)
    state = _handle_state()
    state.queue.put_nowait(_completion_message(_completion_report(request_id)))
    _run(state, opa)  # first report handles the request
    assert ctx.release_requested is True
    ctx.release_requested = False  # as if WAIT consumed the impulse
    state = _handle_state()
    state.queue.put_nowait(_completion_message(_completion_report(request_id)))
    _run(state, opa)  # duplicate resolves to unknown request -> changes nothing
    assert ctx.order_queue == []
    assert ctx.released == {}
    assert ctx.release_requested is False


def test_handle_completion_unknown_request_is_ignored():
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    ctx.register_release(1, "order_agent_1@localhost", uuid4())
    opa = _FakeOpa(ctx)
    state = _handle_state()
    state.queue.put_nowait(_completion_message(_completion_report(uuid4())))
    _run(state, opa)
    assert [o.identification for o in ctx.order_queue] == [1]
    assert len(ctx.released) == 1
    assert ctx.release_requested is False


def test_handle_completion_without_reports_leaves_impulse_unset():
    ctx = OrderPoolContext()
    opa = _FakeOpa(ctx)
    _run(_handle_state(), opa)
    assert ctx.release_requested is False


# =============================
# Round trip: CLOSE report reaches the OPA HANDLE state
# =============================


def test_report_round_trip_from_close_to_opa_pool_exit():
    request_id = uuid4()
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    ctx.register_release(1, "order_agent_1@localhost", request_id)
    opa = _FakeOpa(ctx)
    oa_agent = _FakeOa(_done_progress(uuid4(), request_id=request_id))
    _run(_close_state([]), oa_agent)  # OA side: completed -> report sent
    assert oa_agent.completed is True
    state = _handle_state()
    state.queue.put_nowait(oa_agent.container.sent[0])  # the message CLOSE sent
    _run(state, opa)  # OPA side: order leaves the pool, release impulse set
    assert ctx.order_queue == []
    assert ctx.released == {}
    assert ctx.release_requested is True


# =============================
# ACTIVE_ORDER_AGENTS: WIP drop on completion
# =============================


def test_wip_measure_drops_after_completion():
    request_id = uuid4()
    opa = _FakeOpa()
    opa.context.wip_state = WipState(WipMeasure.ACTIVE_ORDER_AGENTS)
    opa._order_to_cfp = {1: request_id}
    opa.set("current_candidate", _order(1))
    opa.set("proposal_accepted", True)
    opa.set("released_this_cycle", 0)
    opa.set("ensured_order_agent", _FakeOrderAgentHandle())
    _run(ReleaseOrDeferState(ExecutionConfig(max_simultaneously_released=2)), opa)
    released = opa.context.wip_state.count(None, opa.context)
    state = _handle_state()
    state.queue.put_nowait(_completion_message(_completion_report(request_id)))
    _run(state, opa)
    assert (released, opa.context.wip_state.count(None, opa.context)) == (1, 0)


class _WakeSpyTimeProvider(_FakeTimeProvider):
    """Time provider that counts ``wake_now`` calls."""

    def __init__(self):
        super().__init__()
        self.wakes = 0

    def wake_now(self):
        self.wakes += 1


def test_handle_completion_wakes_the_order_pool_agent():
    request_id = uuid4()
    ctx = OrderPoolContext()
    ctx.order_queue = [_order(1)]
    ctx.register_release(1, "order_agent_1@localhost", request_id)
    opa = _FakeOpa(ctx)
    opa.time_provider = _WakeSpyTimeProvider()
    state = _handle_state()
    state.queue.put_nowait(_completion_message(_completion_report(request_id)))
    _run(state, opa)
    assert opa.time_provider.wakes == 1


def test_handle_completion_without_reports_does_not_wake():
    opa = _FakeOpa(OrderPoolContext())
    opa.time_provider = _WakeSpyTimeProvider()
    _run(_handle_state(), opa)
    assert opa.time_provider.wakes == 0
