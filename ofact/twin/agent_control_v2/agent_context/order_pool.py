"""
agent_context/order_pool.py

Order-Pool-Agent context: order queue, capacity control, release strategy and the
release-FSM state (ADR 0008 / ADR 0011).

Moved out of ``resource.py`` (it has nothing to do with resources).

Additions v2:
- ``released``: order identification -> JID of the OA that holds the order
- ``release_requested``: set by ``OrderPoolCompletionBehaviour`` after a completion;
  the WAIT state starts a release cycle and clears it
- ``next_candidate`` also skips anchored orders (``release_date_actual`` set),
  so accepted orders are never re-dispatched (T-0081)

@last update: 24.10.2026
"""
# This file was developed with AI assistance.

# Imports Part 1: Standard Imports
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, TYPE_CHECKING

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.config.release_config import PriorityConfig
from ofact.twin.agent_control_v2.utils.release_strategies import (
    CapacityControl,
    NoCapacityControl,
    Release,
    UrgencyBasedRelease,
    WipState,
    get_order_pool,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.sales import Order


@dataclass
class OrderPoolContext:
    """Per-agent context for the Order Pool Agent.

    Holds the order queue, capacity-control and release-strategy instances, and
    configuration values (ADR 0008). The release-FSM state added in T-0054 (ADR
    0011) -- ``wip_state`` (WIP accounting read by ``GATE_WIP``),
    ``priority_sequence`` + ``cursor`` (the prioritised pool ``PRIORITISE`` builds
    and ``NEXT_CANDIDATE`` advances over non-destructively), and
    ``in_negotiation`` (orders dispatched and awaiting a proposal, so they are not
    re-dispatched) -- is additive; the ADR 0008 fields are preserved. Created once
    in the agent's ``setup()``.

    Usage example:
        ctx = OrderPoolContext()
        ctx.capacity_control.set_capacity_control_settings(
            {"target_con_wip": 5}
        )
        ctx.reset()
    """

    order_queue: list = field(default_factory=list)
    capacity_control: CapacityControl = field(default_factory=NoCapacityControl)
    release_strategy: Release = field(default_factory=UrgencyBasedRelease)
    sequence_creation: Callable = field(default=get_order_pool)
    orders_limit: Optional[int] = None
    target_con_wip: Optional[int] = None
    # Release-FSM state (ADR 0011, added in T-0054; additive, ADR 0008 preserved).
    order_agents: list = field(default_factory=list)
    wip_state: WipState = field(default_factory=WipState)
    priority_sequence: list = field(default_factory=list)
    cursor: int = 0
    in_negotiation: set = field(default_factory=set)
    # v2 additions (agents_and_context.md §4.4, behaviours.md §4)
    released: dict = field(default_factory=dict)  # order identification -> OA JID
    # request (release CFP) id -> order identification: completion lookup (T-0114)
    released_requests: dict = field(default_factory=dict)
    release_requested: bool = (
        False  # set on completion; WAIT starts a cycle and clears it
    )
    released_orders_total: int = (
        0  # total released orders across cycles (T-0083 termination bound)
    )

    def reset(self) -> None:
        """Reset the context: clear the order queue and the release-FSM state, and
        propagate reset to the capacity-control and release-strategy instances.
        ``wip_state`` holds no accumulated state (a pure query) so it is not reset.
        """
        self.order_queue = []
        self.capacity_control.reset()
        self.release_strategy.reset()
        self.order_agents = []
        self.priority_sequence = []
        self.cursor = 0
        self.in_negotiation = set()
        self.released = {}
        self.released_requests = {}
        self.release_requested = False
        self.released_orders_total = 0

    def register_release(
        self, order_identification: Any, agent_jid: Optional[str], request_id: Any
    ) -> None:
        """Ledger entry of a released, not yet completed order (T-0114).

        :param order_identification: the released order.
        :param agent_jid: JID of the Order Agent holding it (None in pool mode).
        :param request_id: id of the accepted release request (CFP); the
            completion report names it.
        """
        self.released[order_identification] = agent_jid
        if request_id is not None:
            self.released_requests[request_id] = order_identification

    def complete_release(self, request_id: Any) -> Optional[Any]:
        """Remove the ledger entry of a completed order; idempotent.

        :param request_id: the request id of the completion report.
        :return: the order identification, or None for an unknown or already
            completed request.
        """
        order_identification = self.released_requests.pop(request_id, None)
        if order_identification is not None:
            self.released.pop(order_identification, None)
        return order_identification

    def get_active_order_agents(self, order_agents: Iterable) -> list:
        """Return the order agents that are currently active (released and not
        yet completed).

        An order agent is *active* when its order has been **released** (the
        Order-Pool-Agent has dispatched it into the factory, per ADR 0011) and
        is **not yet completed**. An order is *completed* once all of its
        ``ProcessExecution``s are in state ``executed`` (past); while any
        ``ProcessExecution`` is still ``planned`` (future) the order — and
        thus its agent — is active. A ``ProcessExecution`` is always either
        ``planned`` (future) or ``executed`` (past).

        Each order agent in ``order_agents`` is expected to expose two booleans
        reflecting its order's state:

        - ``released`` — ``True`` once the OPA has released the order. Order
          agents are created on release (ADR 0011), so this is ``True`` for
          every real released agent; a falsy ``released`` marks a
          not-yet-released (planned) agent, which this query excludes.
        - ``completed`` — ``True`` once all of the order's
          ``ProcessExecution``s are ``executed``.

        The query is O(n_agents): it iterates ``order_agents`` once and keeps
        those with ``released`` truthy and ``completed`` falsy. There is no
        inter-agent messaging, broadcast, or polling loop — the active count is
        derived locally, which is what the ``ACTIVE_ORDER_AGENTS`` WIP measure
        (T-0050) consumes.

        :param order_agents: the known set of order agents the OPA tracks
            (released and completed, and — defensively — not-yet-released).
        :return: the list of active order agents (released and not yet
            completed); the ``ACTIVE_ORDER_AGENTS`` WIP count is
            ``len(result)``.
        """
        return [a for a in order_agents if a.released and not a.completed]

    def next_candidate(self) -> Optional["Order"]:
        """Return the next release candidate from ``priority_sequence``.

        Advances ``cursor`` over ``priority_sequence`` **without mutating it**
        (non-destructive iteration, ADR 0011 ``NEXT_CANDIDATE``) and skips orders
        currently in ``in_negotiation`` (no duplicate dispatch, ADR 0011
        ``DISPATCH``/``AWAIT_PROPOSAL``) as well as orders with a release anchor
        (``release_date_actual`` set — pool exit on acceptance, T-0081). Returns
        ``None`` at end-of-sequence.

        :return: the next candidate ``Order`` that is neither in
            ``in_negotiation`` nor anchored (``release_date_actual`` is
            ``None``), or ``None`` when the cursor has passed the end of
            ``priority_sequence``.
        """
        while self.cursor < len(self.priority_sequence):
            candidate = self.priority_sequence[self.cursor]
            self.cursor += 1
            if (
                candidate.identification not in self.in_negotiation
                and candidate.release_date_actual is None
            ):
                return candidate
        return None

    def rebuild_priority_sequence(self, priority_config: PriorityConfig) -> None:
        """(Re)build ``priority_sequence`` from ``order_queue`` per ``priority_config``
        and reset ``cursor`` to 0 (ADR 0011 ``PRIORITISE``).

        Prioritises only; it does not filter the pool (``UPDATE`` owns intake).
        ``strategy`` selects the sort: ``"urgency"`` (``Order.urgent``, ``None``
        treated as not urgent), ``"due_date"`` (``delivery_date_planned``, ``None``
        last), ``"fifo"`` (pool order, ``descending`` ignored).

        :param priority_config: the prioritisation config (T-0047).
        :raises ValueError: if ``strategy`` is not one of the known names.
        """
        pool = list(self.order_queue)
        strategy = priority_config.strategy
        if strategy == "urgency":
            pool.sort(key=lambda o: o.urgent or 0, reverse=priority_config.descending)
        elif strategy == "due_date":
            with_date = [o for o in pool if o.delivery_date_planned is not None]
            without_date = [o for o in pool if o.delivery_date_planned is None]
            with_date.sort(
                key=lambda o: o.delivery_date_planned,
                reverse=priority_config.descending,
            )
            pool = with_date + without_date
        elif strategy == "fifo":
            pass
        else:
            raise ValueError(
                f"Unknown priority strategy: {strategy!r} "
                "(expected 'urgency', 'due_date', or 'fifo')"
            )
        self.priority_sequence = pool
        self.cursor = 0

    def mark_in_negotiation(self, order: "Order") -> None:
        """Reserve an order as dispatched and awaiting a proposal (ADR 0011 ``DISPATCH``).

        :param order: the order being dispatched; its ``identification`` is added to
            ``in_negotiation`` so ``next_candidate`` skips it until released.
        """
        self.in_negotiation.add(order.identification)

    def unmark_in_negotiation(self, order: "Order") -> None:
        """Release an order's in-negotiation reservation (ADR 0011 ``AWAIT_PROPOSAL``
        / ``RELEASE_OR_DEFER``). No-op if the order was not reserved.

        :param order: the order whose ``identification`` is discarded from
            ``in_negotiation``.
        """
        self.in_negotiation.discard(order.identification)
