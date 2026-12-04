# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the release strategies module for the Order Pool Agent v2.

It provides stateless sequencing functions (pure functions) and stateful
control classes (capacity control, release) that split the v1 monolithic
``release.py`` by state, per ADR 0008.

Usage example:
    from ofact.twin.agent_control_v2.utils.release_strategies import (
        get_order_pool, UrgencyBasedRelease
    )
    count, pool, planned = get_order_pool(orders, current_time)
"""

from __future__ import annotations

# Imports Part 1: Standard Imports
from abc import ABCMeta, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
from ofact.twin.utils import setup_dual_logger
from ofact.twin.agent_control_v2.config.release_config import WipMeasure

if TYPE_CHECKING:
    from ofact.twin.state_model.sales import Order

# setup
logger = setup_dual_logger()


def _get_unfinished_orders(order_pool: list[Order]) -> list[Order]:
    """Filter the order pool to orders that are not yet delivered."""
    return [order for order in order_pool if order.delivery_date_actual is None]


def _get_orders_in_progress(
    order_pool: list[Order], at: Optional[datetime] = None
) -> list[Order]:
    """Wrapper around the state-model helper, lazily imported to avoid the
    heavy state-model import chain at module load."""
    from ofact.twin.state_model.model import get_orders_in_progress

    return get_orders_in_progress(order_pool, at=at)


def _make_release_plan(order_pool: list[Order], current_time: datetime) -> list[Order]:
    """Return the orders that have a planned release date in the future."""
    order_for_release_planned = [
        order
        for order in order_pool
        if order.release_date_planned is not None and order.release_date_actual is None
    ]
    orders_with_planned_release = [
        order
        for order in order_for_release_planned
        if order.release_date_planned > current_time
    ]
    return orders_with_planned_release


def delivery_date_based_sequence(orders: list[Order]) -> list[Order]:
    """Sort orders by ``delivery_date_planned`` (ascending, ``None`` last),
    then partition by ``release_date_actual`` (already released first).
    """
    orders_with_delivery_date_planned = [
        order for order in orders if order.delivery_date_planned is not None
    ]
    orders_without_delivery_date_planned = [
        order for order in orders if order.delivery_date_planned is None
    ]
    sorted_orders = sorted(
        orders_with_delivery_date_planned,
        key=lambda order: order.delivery_date_planned,
    )
    sorted_orders += orders_without_delivery_date_planned
    orders_with_release_date = [
        order for order in sorted_orders if order.release_date_actual is not None
    ]
    orders_without_release_date = [
        order for order in sorted_orders if order.release_date_actual is None
    ]
    return orders_with_release_date + orders_without_release_date


def get_order_pool(
    order_pool: list[Order], current_time: datetime
) -> tuple[int, list[Order], list[Order]]:
    """Build the active order pool from the raw pool.

    Mirrors v1 ``DeliveryDateBasedSequenceCreation.get_order_pool``: copy,
    filter unfinished, make release plan, dedup, split into already-started
    vs not-started, sort each partition, concatenate.
    """
    order_pool = order_pool.copy()
    order_pool = _get_unfinished_orders(order_pool)
    orders_with_planned_release = _make_release_plan(order_pool, current_time)
    order_pool = list(set(order_pool))
    orders_already_started = _get_orders_in_progress(order_pool, at=current_time)
    order_not_started = list(set(order_pool).difference(set(orders_already_started)))
    orders_already_started = delivery_date_based_sequence(orders_already_started)
    order_not_started = delivery_date_based_sequence(order_not_started)
    order_pool = orders_already_started + order_not_started
    number_of_orders_at_start = len(order_pool)
    return number_of_orders_at_start, order_pool, orders_with_planned_release


def update_order_pool(
    order_pool: list[Order], new_orders: Optional[list[Order]] = None
) -> tuple[list[Order], None]:
    """Merge new orders into the pool and filter to unfinished orders.

    Does NOT sort — sorting happens in :func:`get_order_pool`.
    """
    if new_orders:
        order_pool = order_pool + list(new_orders)
    order_pool = _get_unfinished_orders(order_pool)
    return order_pool, None


class CapacityControl(metaclass=ABCMeta):
    """Base class for capacity control strategies.

    Tracks the set of currently active order agents. Subclasses implement
    the decision logic in :meth:`new_release_allowed`.
    """

    def __init__(self):
        self.active_oder_agents: set[str] = set()

    @abstractmethod
    def set_capacity_control_settings(self, settings: dict) -> None: ...

    @abstractmethod
    def new_release_allowed(
        self, requester_agent_name: str
    ) -> tuple[bool, Optional[str]]: ...

    def reset(self) -> None:
        """Clear the set of active order agents."""
        self.active_oder_agents = set()


class ConWIPCapacityControl(CapacityControl):
    """ConWIP capacity control — limits the number of concurrently active
    order agents to ``target_con_wip``.
    """

    def __init__(self):
        super().__init__()
        self.target_con_wip: Optional[int] = None

    def set_capacity_control_settings(self, settings: dict) -> None:
        self.target_con_wip = settings["target_con_wip"]

    def new_release_allowed(
        self, requester_agent_name: str
    ) -> tuple[bool, Optional[str]]:
        new_release_allowed = self._check_con_wip_state(requester_agent_name)
        if new_release_allowed:
            msg_body = "REQUIRED"
        else:
            msg_body = None
        return new_release_allowed, msg_body

    def _check_con_wip_state(self, requester_agent_name: str) -> bool:
        if requester_agent_name not in self.active_oder_agents:
            self.active_oder_agents.add(requester_agent_name)
            return True
        if len(self.active_oder_agents) > self.target_con_wip:
            self.active_oder_agents.remove(requester_agent_name)
            return False
        return True


class NoCapacityControl(CapacityControl):
    """No capacity control — always allows new releases."""

    def set_capacity_control_settings(self, settings: dict) -> None:
        pass

    def new_release_allowed(
        self, requester_agent_name: str
    ) -> tuple[bool, Optional[str]]:
        return True, None


class Release(metaclass=ABCMeta):
    """Base class for release strategies.

    Tracks the last request round and requesters for time-advancement logic.
    """

    def __init__(self):
        self.last_request: dict = {"round": 0, "requesters": []}

    @abstractmethod
    def get_new_order(
        self,
        requester_name: str,
        order_pool: list,
        current_time: datetime,
        agent_name: str,
        agents_organization: Any,
        change_handler: Any,
    ) -> tuple[list, Any]: ...

    def reset(self) -> None:
        """Reset the last-request tracking state."""
        self.last_request = {"round": 0, "requesters": []}


class UrgencyBasedRelease(Release):
    """Urgency-based release — pops the most urgent order from the front
    of the pool, skipping orders with future release or order dates.
    """

    def get_new_order(
        self,
        requester_name: str,
        order_pool: list,
        current_time: datetime,
        agent_name: str,
        agents_organization: Any,
        change_handler: Any,
    ) -> tuple[list, Any]:
        next_order: Any = None
        order_not_ordered_until_now: list = []

        if order_pool:
            while order_pool:
                next_order = order_pool.pop(0)

                if next_order.release_date_planned is not None:
                    if next_order.release_date_planned > current_time:
                        order_not_ordered_until_now.append(next_order)
                        next_order = None
                        continue
                elif next_order.order_date is not None:
                    if next_order.order_date > current_time:
                        order_not_ordered_until_now.append(next_order)
                        next_order = None
                        continue

                if next_order.features_requested:
                    break
        else:
            logger.debug(f"{agent_name} {self.__class__.__name__} Order Pool empty")

        if order_not_ordered_until_now:
            order_pool = order_not_ordered_until_now + order_pool

        if next_order is None and order_pool:
            order_dates = [
                order.order_date for order in order_pool if order.order_date is not None
            ]
            if order_dates:
                next_order = min(order_dates)
            else:
                next_order = None

            if self.last_request["round"] < agents_organization.current_round_cycle:
                responder_requester_agent_names, _ = (
                    agents_organization.get_responder_agent_names()
                )
                amount_requester_agents = len(responder_requester_agent_names)
                if len(self.last_request["requesters"]) == amount_requester_agents:
                    change_handler.set_current_time(next_order)
                self.last_request = {
                    "round": agents_organization.current_round_cycle,
                    "requesters": [],
                }

            self.last_request["requesters"].append(requester_name)

        return order_pool, next_order


class WipState:
    """Runtime WIP-counting strategy that dispatches on a ``WipMeasure`` (ADR 0010).

    Per ADR 0010 Decision 5 rev 3 this is a *runtime* element (a working/
    progress measure that reads the state model and the per-agent context each
    release cycle), not a static config value -- so it lives in
    ``release_strategies.py`` next to its consumer ``ConWIPCapacityControl``,
    and a ``WipState`` instance is held per-agent on the ``OrderPoolContext``
    (the WIP-accounting field added in T-0054). The static ``WipMeasure`` enum
    that selects the measure lives in ``release_config.py``.

    ``count`` is a pure query: it holds no accumulated state itself, so it is
    trivially testable with lightweight stubs for ``state_model`` and
    ``context``. It imports no state-model module (that would pull pandas), so
    ``WipState`` stays pandas-free and numpy-free (AC #7); it calls methods on
    the passed-in ``state_model`` and compares ``event_type.name`` by string.

    Args:
        measure: The ``WipMeasure`` selecting how WIP is counted. Defaults to
            ``RELEASED_ORDERS_IN_PROGRESS`` so the default preserves the existing
            ``ConWIPCapacityControl`` semantics (AC #3, #6).

    Context contract (only ``ACTIVE_ORDER_AGENTS`` reads it):
        ``context`` must expose ``released`` — the OPA's ledger of released,
        not yet completed orders (order identification -> Order Agent JID,
        T-0114); its size is the WIP.
    """

    def __init__(self, measure: WipMeasure = WipMeasure.RELEASED_ORDERS_IN_PROGRESS):
        self.measure = measure

    def count(self, state_model, context=None) -> int:
        """Return the current WIP count for the configured measure.

        Args:
            state_model: The ``StateModel`` -- ``get_orders_in_progress()`` for
                ``RELEASED_ORDERS_IN_PROGRESS`` and ``OPEN_OPERATIONS``' order
                source; ``get_orders()`` is NOT used (released-only filtering is
                via ``get_orders_in_progress``).
            context: The agent context; only required for ``ACTIVE_ORDER_AGENTS``.

        Returns:
            The WIP count as a non-negative int.
        """
        if self.measure is WipMeasure.RELEASED_ORDERS_IN_PROGRESS:
            return self._count_released_in_progress(state_model)
        if self.measure is WipMeasure.ACTIVE_ORDER_AGENTS:
            return self._count_active_order_agents(context)
        return self._count_open_operations(state_model)

    @staticmethod
    def _count_released_in_progress(state_model) -> int:
        # Reuses the StateModel helper that encodes released + not-yet-
        # delivered semantics (the existing ConWIPCapacityControl intent).
        return len(state_model.get_orders_in_progress())

    @staticmethod
    def _count_active_order_agents(context) -> int:
        if context is None:
            raise ValueError(
                "ACTIVE_ORDER_AGENTS WipMeasure requires a context exposing "
                "the released ledger (T-0114)"
            )
        return len(context.released)  # the OPA's released ledger (T-0114)

    @staticmethod
    def _count_open_operations(state_model) -> int:
        # Remaining value-added process executions (still PLAN) across all
        # released orders. event_type.name == "PLAN" avoids importing the
        # ProcessExecutionTypes enum (which would pull pandas/numpy).
        count = 0
        for order in state_model.get_orders_in_progress():
            for pe in order.get_value_added_process_executions():
                if getattr(pe.event_type, "name", None) == "PLAN":
                    count += 1
        return count
