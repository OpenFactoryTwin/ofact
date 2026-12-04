# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the release FSM state module for the Order Pool Agent.

It defines the 10 to-be release states of ADR 0011 -- WAIT, UPDATE, PRIORITISE,
NEXT_CANDIDATE, GATE_WIP, GATE_DUEDATE, ENSURE_ORDER_AGENT, DISPATCH,
AWAIT_PROPOSAL, RELEASE_OR_DEFER -- each as a ``DigitalTwinFSMState`` subclass
(``LinearState`` or ``BranchingState``); WAIT additionally branches to the FSM's
FINAL state when a ``TerminationConfig`` bound is hit (T-0083). WIP accounting
is delegated to ``OrderPoolContext.wip_state`` (T-0050/T-0054) and
prioritisation to ``OrderPoolContext.rebuild_priority_sequence`` (ADR 0008
stateless/stateful split survives). The gate decisions and the termination
bound check are extracted as pure module-level functions so they are testable
without SPADE; each state's ``run`` is a thin wrapper that reads injected
config + the shared context and transitions.

Usage example::

    from ofact.twin.agent_control_v2.states.release import WaitState
    from ofact.twin.agent_control_v2.config.release_config import (
        TerminationConfig,
        TriggerConfig,
)

    wait = WaitState(TriggerConfig(), TerminationConfig())
"""

# Imports Part 1: Standard Imports
# Standard Imports
import math
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Protocol

# Imports Part 2: PIP Imports
# (none -- SPADE is reached transitively via states.basic)

# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.utils.messaging_models import EntityRequestCFP
from ofact.twin.agent_control_v2.states.basic import BranchingState, LinearState
from ofact.twin.agent_control_v2.config.release_config import (
    CombinationMode,
    CompositeConfig,
    ConWipConfig,
    CriterionConfig,
    ExecutionConfig,
    ImmediateConfig,
    InitConfig,
    PlannedStartDateConfig,
    PriorityConfig,
    TerminationConfig,
    TriggerConfig,
    WipMeasure,
)
from ofact.twin.agent_control_v2.utils.time_provider import TickRequest
from ofact.twin.state_model.sales import Order

logging = setup_dual_logger()  # get (or setup) logger

if TYPE_CHECKING:
    from ofact.twin.agent_control_v2.agent_context.order_pool import OrderPoolContext
    from ofact.twin.agent_control_v2.agents.order import OrderAgent

# Release-FSM state names (ADR 0011 graph). Used as transition targets so the
# wiring in T-0056 can refer to the same constants.
WAIT = "WAIT"
UPDATE = "UPDATE"
PRIORITISE = "PRIORITISE"
NEXT_CANDIDATE = "NEXT_CANDIDATE"
GATE_WIP = "GATE_WIP"
GATE_DUEDATE = "GATE_DUEDATE"
ENSURE_ORDER_AGENT = "ENSURE_ORDER_AGENT"
DISPATCH = "DISPATCH"
AWAIT_PROPOSAL = "AWAIT_PROPOSAL"
RELEASE_OR_DEFER = "RELEASE_OR_DEFER"
FINAL = "FINAL"


# ----------------------------
# OrderAgentFactory interface (ADR 0011 Decision 5)
# ----------------------------


class OrderAgentFactory(Protocol):
    """Creates/ensures an Order Agent exists for an Order (ADR 0011 Decision 5).

    The real implementation moves to ``utils/order_agent_factory.py`` in
    T-0057; this interim Protocol is defined inline so the release FSM is
    testable with a fake factory today. ``ensure_order_agent`` is idempotent:
    it creates the agent if absent and returns the existing handle otherwise.
    The FSM never performs agent spawning itself. A factory may return
    ``None`` when it creates no agent (``pool`` mode, test fakes) --
    ``RELEASE_OR_DEFER`` then has no handle to mark. The method is async
    since the F-3 readiness gate (E-011): it resolves only once the created
    agent is ready to receive messages.
    """

    async def ensure_order_agent(self, order: Order) -> Optional["OrderAgent"]:
        """Ensure an Order Agent exists for ``order``; return its handle or ``None``."""
        ...


# ----------------------------
# Pure gate-decision helpers (testable without SPADE)
# ----------------------------


def _find_criterion(
    criteria: list[CriterionConfig], cls: type
) -> Optional[CriterionConfig]:
    """Return the first sub-criterion of ``cls`` in ``criteria`` or ``None``."""
    for sub in criteria:
        if isinstance(sub, cls):
            return sub
    return None


def ticks_of(time_provider: Any) -> Callable[[datetime], int]:
    """Converter of a calendar time to the first tick at or after it (E-023 F12).

    Uses the linear time model of the time provider
    (``simulation_start + tick * tick_duration``).
    """

    def to_tick(moment: datetime) -> int:
        return math.ceil(
            (moment - time_provider.simulation_start) / time_provider.tick_duration
        )

    return to_tick


def _planned_start_tick(
    order: Order, to_tick: Optional[Callable[[datetime], int]] = None
) -> Optional[int]:
    """The planned start of ``order`` in ticks, or None without planned start.

    A StateModel holds ``release_date_planned`` as a date; it is converted with
    ``to_tick``. A tick value (tests, tick-based callers) is used as it is.

    Raises:
        TypeError: the planned start is a date and no converter is given.
    """
    planned = order.release_date_planned
    if planned is None or not isinstance(planned, datetime):
        return planned
    if to_tick is None:
        raise TypeError("release_date_planned is a date: pass a tick converter")
    return to_tick(planned)


def _planned_start_reached(
    order: Order,
    current_time: int,
    to_tick: Optional[Callable[[datetime], int]] = None,
) -> bool:
    """True when the order has no planned start date or it has been reached.

    A ``None`` planned start date is treated as "always releasable" (no date
    gate). Otherwise the planned start (in ticks) must be ``<=`` the current tick.
    """
    planned = _planned_start_tick(order, to_tick)
    if planned is None:
        return True
    return planned <= current_time


def wip_measure_of(criterion: Optional[CriterionConfig]) -> WipMeasure:
    """The WIP measure configured for ``criterion`` (ConWIP, also inside a composite).

    Without a ConWIP part the default measure applies (no WIP gate uses it).
    """
    if isinstance(criterion, ConWipConfig):
        return criterion.wip_measure
    if isinstance(criterion, CompositeConfig):
        conwip = _find_criterion(criterion.criteria, ConWipConfig)
        if conwip is not None:
            return conwip.wip_measure
    return WipMeasure.RELEASED_ORDERS_IN_PROGRESS


def wip_cap(criterion: CriterionConfig) -> Optional[int]:
    """Return the WIP release cap for ``criterion`` or ``None`` (no WIP gate).

    A ``None`` cap means GATE_WIP has no stock gate and always proceeds.
    ``CompositeConfig`` in ``PRIORITY_OVERRIDES_STOCK`` relaxes the cap by
    ``max_overload``; all other stock-bearing modes use the plain ConWIP cap.
    """
    if isinstance(criterion, ConWipConfig):
        return criterion.target_con_wip
    if isinstance(criterion, (ImmediateConfig, PlannedStartDateConfig)):
        return None
    if isinstance(criterion, CompositeConfig):
        if criterion.mode == CombinationMode.DUE_DATE_ONLY:
            return None
        conwip = _find_criterion(criterion.criteria, ConWipConfig)
        if conwip is None:
            return None
        if criterion.mode == CombinationMode.PRIORITY_OVERRIDES_STOCK:
            return conwip.target_con_wip + criterion.max_overload
        return conwip.target_con_wip
    return None


def due_date_ok(
    criterion: CriterionConfig,
    order: Order,
    current_time: int,
    to_tick: Optional[Callable[[datetime], int]] = None,
) -> bool:
    """True when ``order`` passes the due-date/planned-start gate of
    ``criterion`` at ``current_time``.

    ``ImmediateConfig`` and ``ConWipConfig`` carry no due-date gate (always
    ok). Stock-only and stock-overrides-priority composite modes ignore the
    due date; the remaining composite modes evaluate the ``PlannedStartDateConfig``
    sub-criterion. A missing sub-criterion is treated as "no gate" (ok).
    """
    if isinstance(criterion, (ImmediateConfig, ConWipConfig)):
        return True
    if isinstance(criterion, PlannedStartDateConfig):
        return _planned_start_reached(order, current_time, to_tick)
    if isinstance(criterion, CompositeConfig):
        if criterion.mode in (
            CombinationMode.STOCK_ONLY,
            CombinationMode.STOCK_OVERRIDES_PRIORITY,
        ):
            return True
        planned = _find_criterion(criterion.criteria, PlannedStartDateConfig)
        if planned is None:
            return True
        return _planned_start_reached(order, current_time, to_tick)
    return True


def release_anchor_time(order: Order, current_time: datetime) -> datetime:
    """Return the release date to write for ``order`` given ``current_time``.

    Minimal-value semantics (v1 parity, ``agent_control/behaviours/order/release.py``):
    an already set ``release_date_actual`` that is earlier than ``current_time``
    is kept, so a re-release after a FAILED round never moves the anchor
    forward. ``None`` or a later existing anchor fall back to ``current_time``.
    """
    existing = order.release_date_actual
    if existing is not None and existing < current_time:
        return existing
    return current_time


def termination_reached(
    termination: TerminationConfig,
    released_orders_total: int,
    current_datetime: datetime,
    simulation_start: datetime,
) -> bool:
    """True when either ``TerminationConfig`` bound is hit (inclusive ``>=``).

    ``max_simulation_time`` compares the elapsed simulation time
    (``current_datetime - simulation_start``) against the configured
    ``timedelta`` ceiling; ``max_released_orders`` compares the total
    released-order count (accumulated in ``OrderPoolContext`` across cycles).
    ``None`` means no limit on that axis; hitting either bound ends the
    release loop (WAIT -> FINAL, T-0083).
    """
    if (
        termination.max_simulation_time is not None
        and (current_datetime - simulation_start) >= termination.max_simulation_time
    ):
        return True
    if (
        termination.max_released_orders is not None
        and released_orders_total >= termination.max_released_orders
    ):
        return True
    return False


def intake_orders(order_queue: list, orders: Iterable[Order]) -> int:
    """Append unfinished, not-yet-queued ``orders`` to ``order_queue`` in place.

    Pure intake filter (T-0084, concept Block 2), mirroring the
    ``InitialiseState`` seed: skips orders with a ``delivery_date_actual``
    (delivered) and orders already in the queue, so running it twice adds
    nothing (idempotent within and across cycles). Orders that left the
    pool by acceptance (``release_date_actual`` set, T-0081 anchor) are
    never re-entered -- this also keeps completed-FAILED orders out after
    the completion handler removed them (no pool re-entry).

    :param order_queue: the context's order queue (mutated in place).
    :param orders: the orders read from the state model this cycle.
    :return: the number of orders appended.
    """
    appended = 0
    for order in orders:
        if order.delivery_date_actual is not None:
            continue
        if order.release_date_actual is not None:
            continue
        if order in order_queue:
            continue
        order_queue.append(order)
        appended += 1
    return appended


# ----------------------------
# Release FSM states (ADR 0011 graph)
# ----------------------------


def has_orders_to_release(context) -> bool:
    """True if the order queue holds an order that is not released yet (T-0125)."""
    return any(order.release_date_actual is None for order in context.order_queue)


def next_planned_start_tick(
    criterion: Optional[CriterionConfig],
    context: "OrderPoolContext",
    current: int,
    to_tick: Optional[Callable[[datetime], int]] = None,
) -> int:
    """Earliest planned start of a queued order the due-date gate still holds back.

    Event-driven WAIT wakes exactly then instead of polling (no tick-wise check).
    The planned start is read in the unit GATE_DUEDATE compares it in (tick).

    Args:
        criterion: release criterion of the GATE_DUEDATE state; ``None`` = no gate.
        context: the OPA context holding the order queue.
        current: current tick.

    Returns:
        The wake tick, or -1 if no queued order waits for its planned start.
    """
    if criterion is None:
        return -1
    ticks = [
        _planned_start_tick(order, to_tick)
        for order in context.order_queue
        if order.release_date_actual is None
        and not due_date_ok(criterion, order, current, to_tick)
    ]
    return min(ticks, default=-1)


class WaitState(BranchingState):
    """Idle state: await the next trigger, then start a release cycle.

    Event mode (``TriggerConfig.mode == "event"``) never polls: it waits
    passively until a completion report, a new order
    (``OrderPoolAgent.notify_order_entry``) or a message wakes the agent, or
    until the earliest planned start the due-date gate still holds back
    (``next_planned_start_tick``). A cycle that ended at the per-cycle cap
    (``cycle_capped``, set by RELEASE_OR_DEFER) is continued at once in the
    same tick, so the WIP fills up to the GATE_WIP cap without a trigger.
    Periodic mode (``TriggerConfig.mode == "periodic"``) requests a tick of
    ``TriggerConfig.interval`` from the time provider while orders wait for
    release; with nothing left to release it waits passively like event mode
    (T-0125), so a run can end once all orders are finished. Event mode
    (``mode == "event"``) waits passively (``wake_self_at_tick = -1``) for an
    external trigger; wiring the real event source is the swap point deferred
    to T-0056 (ChangeHandlerV2, ADR 0011 risk R8). The state only expresses the
    wait -- it never blocks on negotiation. A completion report sets
    ``context.release_requested`` (Block 5); WAIT consumes that flag and starts
    the cycle immediately (the WIP-drop impulse, concept Block 5 -> Block 1).
    After each completed cycle the ``TerminationConfig`` bounds are checked
    (T-0083, ADR 0010): when elapsed simulation time reaches
    ``max_simulation_time`` or the released-order total reaches
    ``max_released_orders`` (inclusive, ``None`` = no limit), the FSM
    transitions to FINAL and stops releasing orders.
    """

    def __init__(
        self,
        trigger_config: TriggerConfig,
        termination_config: TerminationConfig,
        criterion: Optional[CriterionConfig] = None,
    ):
        super().__init__(primary_state=UPDATE, secondary_state=FINAL)
        self._trigger = trigger_config
        self._termination = termination_config
        self._criterion = criterion

    async def run(self):
        ctx = self.agent.context
        if termination_reached(
            self._termination,
            ctx.released_orders_total,
            self.agent.time_provider.get_datetime(),
            self.agent.time_provider.simulation_start,
        ):
            self._goto_secondary()
            return
        if ctx.release_requested:
            ctx.release_requested = False  # impulse consumed: start the cycle now
            self._goto_primary()
            return
        event_mode = self._trigger.mode == "event"
        if event_mode and self.get("cycle_capped"):
            self.set("cycle_capped", False)  # drain on: next cycle in the same tick
            self._goto_primary()
            return
        current = getattr(self.agent.time_provider, "current_tick", 0)
        if self._trigger.mode == "periodic" and has_orders_to_release(ctx):
            wake = current + int(self._trigger.interval)
        elif event_mode:
            wake = next_planned_start_tick(
                self._criterion, ctx, current, ticks_of(self.agent.time_provider)
            )
        else:
            # nothing to release: passive until a completion or a new order
            # (OrderPoolAgent.notify_order_entry) wakes the agent (T-0125)
            wake = -1
        request = TickRequest(client_id=self.agent.name, wake_self_at_tick=wake)
        await self.agent.time_provider.await_tick(request)
        self._goto_primary()


class UpdateState(LinearState):
    """Intake new orders into the pool, then reset the per-cycle release counter.

    Intake (concept Block 2, T-0084) re-reads the same source as INITIALISE
    (``StateModel.get_orders()``) each cycle and appends unfinished,
    unanchored orders that are not already queued -- the pool reflects
    orders entering the ``StateModel`` mid-run without a restart. Gated on
    ``InitConfig.seed_orders`` so INITIALISE and UPDATE share one switch;
    the RESET of ``released_this_cycle`` runs unconditionally.
    """

    def __init__(self, init_config: InitConfig):
        super().__init__(next_state=PRIORITISE)
        self._init = init_config

    async def run(self):
        ctx = self.agent.context
        if self._init.seed_orders:
            intake_orders(ctx.order_queue, self.agent.state_model.get_orders())
        self.set("released_this_cycle", 0)
        self._goto_next()


class PrioritiseState(LinearState):
    """Rebuild the prioritised pool via the context (ADR 0008 strategy split)."""

    def __init__(self, priority_config: PriorityConfig):
        super().__init__(next_state=NEXT_CANDIDATE)
        self._priority = priority_config

    async def run(self):
        self.agent.context.rebuild_priority_sequence(self._priority)
        self._goto_next()


class NextCandidateState(BranchingState):
    """Pick the next non-negotiating candidate; end the cycle when exhausted.

    Delegates the non-destructive advance to ``OrderPoolContext.next_candidate``
    (T-0054): the cursor advances but ``priority_sequence`` is never mutated.
    """

    def __init__(self):
        super().__init__(primary_state=GATE_WIP, secondary_state=WAIT)

    async def run(self):
        candidate = self.agent.context.next_candidate()
        if candidate is None:
            self._goto_secondary()
        else:
            self.set("current_candidate", candidate)
            self._goto_primary()


# Step 5 is two states, not one combined gate, because ``BranchingState`` is
# binary and the two gates are orthogonal: the global WIP cap (GATE_WIP) ends
# the whole cycle (-> WAIT), while the per-order due date (GATE_DUEDATE) only
# skips that one order (-> NEXT_CANDIDATE). Folding them into a single binary
# branch would lose the "end cycle" vs "skip order" distinction (ADR 0011).
class GateWipState(BranchingState):
    """Global WIP cap: end the cycle when full, else proceed to the due-date gate."""

    def __init__(self, criterion: CriterionConfig):
        super().__init__(primary_state=GATE_DUEDATE, secondary_state=WAIT)
        self._criterion = criterion

    async def run(self):
        cap = wip_cap(self._criterion)
        if cap is None:
            self._goto_primary()
            return
        ctx = self.agent.context
        count = ctx.wip_state.count(self.agent.state_model, ctx)
        if count < cap:
            self._goto_primary()
        else:
            self._goto_secondary()


class GateDueDateState(BranchingState):
    """Per-order due-date gate: proceed if the planned start is reached, else skip."""

    def __init__(self, criterion: CriterionConfig):
        super().__init__(
            primary_state=ENSURE_ORDER_AGENT, secondary_state=NEXT_CANDIDATE
        )
        self._criterion = criterion

    async def run(self):
        order = self.get("current_candidate")
        current = getattr(self.agent.time_provider, "current_tick", 0)
        if due_date_ok(
            self._criterion, order, current, ticks_of(self.agent.time_provider)
        ):
            self._goto_primary()
        else:
            self._goto_secondary()


class EnsureOrderAgentState(LinearState):
    """Ensure an Order Agent exists for the candidate via the factory (T-0057).

    The returned handle (``None`` in ``pool`` mode or from test fakes) is
    staged under ``ensured_order_agent`` so ``RELEASE_OR_DEFER`` can mark it
    released on acceptance (T-0082); the FSM never spawns agents itself.
    Awaits the async factory call (F-3 readiness gate, E-011): a freshly
    created Order Agent is fully started (behaviours registered) before
    ``DISPATCH`` sends the directly addressed CFP, closing the startup race
    observed in the 2026-10-25 live run.
    """

    def __init__(self, factory: OrderAgentFactory):
        super().__init__(next_state=DISPATCH)
        self._factory = factory

    async def run(self):
        order = self.get("current_candidate")
        agent_handle = await self._factory.ensure_order_agent(order)
        self.set("ensured_order_agent", agent_handle)
        self._goto_next()


class DispatchState(LinearState):
    """Build the CFP, mark the order in negotiation, launch ``OrderReleaseSendCFP``.

    ``OrderReleaseSendCFP`` is imported lazily so importing this module does not
    pull the behaviour/contact-provider chain at load time. Negotiation is NOT
    folded into the release FSM (ADR 0008 monolith rejection): this state only
    triggers the existing one-shot CFP and moves on; the cyclic
    ``OrderReleaseEvaluateProposals`` resolves proposals via the shared context.
    With a staged ``ensured_order_agent`` handle the CFP addresses that Order
    Agent directly; otherwise discovery LOOKUP applies (pool mode, F-2 / ADR 0011).
    """

    def __init__(self, cfp_builder: Callable[[Order], EntityRequestCFP]):
        super().__init__(next_state=AWAIT_PROPOSAL)
        self._cfp_builder = cfp_builder

    async def run(self):
        order = self.get("current_candidate")
        cfp = self._cfp_builder(order)
        self.agent.context.mark_in_negotiation(order)
        # Lazy import: keeps module load light (defers contact-provider chain).
        from ofact.twin.agent_control_v2.behaviours.order_pool import (
            OrderReleaseSendCFP,
        )

        # Per_order mode: ENSURE_ORDER_AGENT staged the ensured Order Agent
        # handle; address it directly so the CFP cannot be lost in discovery.
        # Without a handle (pool mode, test fakes) keep discovery LOOKUP.
        ensured_order_agent = self.get("ensured_order_agent")
        receivers = (
            [str(ensured_order_agent.jid)] if ensured_order_agent is not None else None
        )
        self.agent.add_behaviour(OrderReleaseSendCFP(cfp, receivers))
        self._goto_next()


class AwaitProposalState(LinearState):
    """Read the proposal result for the candidate and stage it for RELEASE_OR_DEFER.

    The result is written by the existing cyclic ``OrderReleaseEvaluateProposals``
    via the shared ``OrderPoolContext``. The reader is injected so the FSM stays
    decoupled from the context's proposal-storage details (T-0056 wires the real
    reader against whatever storage that behaviour uses).

    The Order Agent answers asynchronously after DISPATCH, so the first poll
    normally misses the acceptance (F-C). While the reader reports ``False``
    the state waits one coordinated tick at a time and re-polls, until the
    reader accepts or the ``ExecutionConfig.max_await_ticks`` budget is
    exhausted (then the order is deferred). ``execution_config=None`` keeps
    the legacy single-poll semantics (pool mode, test fakes).

    Event-driven (``event_driven=True``) the state does not poll tick by tick:
    it waits once for the deadline ``current + max_await_ticks`` and re-reads
    whenever the agent is woken earlier (proposal message, evaluation wake-up).
    The deadline bounds the wait, so a missing proposal never blocks the cycle.
    """

    def __init__(
        self,
        proposal_reader: Callable[[Order], bool],
        execution_config: Optional[ExecutionConfig] = None,
        event_driven: bool = False,
    ):
        super().__init__(next_state=RELEASE_OR_DEFER)
        self._proposal_reader = proposal_reader
        self._max_await_ticks = (
            execution_config.max_await_ticks if execution_config is not None else 0
        )
        self._event_driven = event_driven

    async def run(self):
        order = self.get("current_candidate")
        accepted = self._proposal_reader(order)
        await_ticks = self._max_await_ticks
        if self._event_driven:
            time_provider = self.agent.time_provider
            deadline = time_provider.current_tick + await_ticks
            while not accepted and time_provider.current_tick < deadline:
                request = TickRequest(
                    client_id=self.agent.name, wake_self_at_tick=deadline
                )
                await time_provider.await_tick(request)
                accepted = self._proposal_reader(order)
            self.set("proposal_accepted", accepted)
            self._goto_next()
            return
        while not accepted and await_ticks > 0:
            request = TickRequest(
                client_id=self.agent.name,
                wake_self_at_tick=self.agent.time_provider.current_tick + 1,
            )
            await self.agent.time_provider.await_tick(request)
            await_ticks -= 1
            accepted = self._proposal_reader(order)
        self.set("proposal_accepted", accepted)
        self._goto_next()


class ReleaseOrDeferState(BranchingState):
    """Resolve the proposal: release or defer, then drain or end the cycle.

    Always unmarks the order from negotiation (the proposal is resolved). An
    accepted proposal anchors the pool exit by writing
    ``order.release(release_date_actual=...)`` (minimal-value semantics,
    ``release_anchor_time``) before incrementing the per-cycle release counter;
    this is what excludes the order from later re-dispatch
    (``next_candidate`` skips anchored orders). Acceptance also writes the
    OPA's released ledger (``ctx.register_release``: order identification ->
    JID of the staged ``ensured_order_agent``, keyed by the release request id;
    T-0114) without writing any attribute on the Order Agent; the ledger is
    what the ``ACTIVE_ORDER_AGENTS`` WIP measure counts and what completion
    reports are matched against. A ``None`` handle (``pool`` mode, test fakes)
    is recorded with a ``None`` JID. Acceptance also increments the context's
    ``released_orders_total`` accumulator (T-0083), the axis the
    ``TerminationConfig.max_released_orders`` bound is checked against. The
    cycle continues
    (-> NEXT_CANDIDATE) while ``released_this_cycle`` is below
    ``ExecutionConfig.max_simultaneously_released``, otherwise it ends (-> WAIT)
    and marks ``cycle_capped`` so an event-driven WAIT continues at once.
    The WIP cap is re-checked on the next GATE_WIP iteration, not here, so the
    drain loop stops at the cap without re-counting WIP in this state.
    """

    def __init__(self, execution_config: ExecutionConfig):
        super().__init__(primary_state=NEXT_CANDIDATE, secondary_state=WAIT)
        self._execution = execution_config

    async def run(self):
        order = self.get("current_candidate")
        self.agent.context.unmark_in_negotiation(order)
        released = self.get("released_this_cycle") or 0
        if self.get("proposal_accepted"):
            current_time = self.agent.time_provider.get_datetime()
            order.release(release_date_actual=release_anchor_time(order, current_time))
            released += 1
            self.set("released_this_cycle", released)
            logging.info(
                f"Released order {order.identification} "
                f"(release_date_actual={order.release_date_actual})",
                extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
            )
            # Award path (T-0114): the OPA's own ledger counts the WIP and matches
            # completion reports; no attribute is written on the Order Agent
            agent_handle = self.get("ensured_order_agent")
            jid = getattr(agent_handle, "jid", None)
            self.agent.context.register_release(
                order.identification,
                str(jid) if jid is not None else None,
                getattr(self.agent, "_order_to_cfp", {}).get(order.identification),
            )
            if agent_handle is not None and (
                agent_handle not in self.agent.context.order_agents
            ):
                self.agent.context.order_agents.append(agent_handle)
            # T-0083: track the released-order total for the WAIT->FINAL bound
            self.agent.context.released_orders_total += 1
        else:
            logging.info(
                f"Deferred order {order.identification} (no accepted proposal yet)",
                extra={"obj_id": self.agent.name, "behav_id": self.behavior_id},
            )
        if released < self._execution.max_simultaneously_released:
            self._goto_primary()
        else:
            self.set("cycle_capped", True)
            self._goto_secondary()
