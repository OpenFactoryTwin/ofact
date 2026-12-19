# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026
"""This file is the fulfilment path of the Order Agent, one strategy per kind of request (ADR 0064).

An Order (sales) and a part supply run through the same steps: 1 in stock?,
2.0 produce, 2.1 transport to the destination, 3 Work Order resolution, 4 execution,
5 completion. ``SalesOrderFulfilment`` and ``PartSupplyFulfilment`` implement the
steps that decide the answer; steps not built yet are explicit and give today's
result. The service holds no agent state: everything comes in as arguments, the
behaviours apply the result (messages, refusals, tick requests).

Example:
    fulfilment = fulfilment_for(cfp)
    answer = fulfilment.answer(cfp, FulfilmentContext(stock, progress, negotiations))
    if answer.decision is None:
        ...  # request answer.transports, the transport answers decide
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.config.agent_config import Strategy
from ofact.twin.agent_control_v2.services.stock_provider import SupplyRefuseReason
from ofact.twin.agent_control_v2.services.work_order_resolver import (
    WorkOrderResolutionError,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (
    EntityRequestCFP,
    PriorityChart,
    RequestedItem,
)
from ofact.twin.state_model.entities import StationaryResource

logging = setup_dual_logger()

RELEASE_SUBJECT = "release_order"  # subject of the OPA's release CFP
MAIN_PART_NOT_IN_STOCK = "no_main_part_in_stock"


@dataclass
class FulfilmentContext:
    """What a strategy may read and update: the Order Agent's context, passed in.

    Attributes:
        stock: the StockProvider (where parts are, transport processes), or None.
        order_progress: the OrderProgress of the agent.
        negotiations: the NegotiationProgress of the agent.
        feasibility_strategy: how a release is checked (``Strategy.RULE`` today).
    """

    stock: Any
    order_progress: Any
    negotiations: Any
    feasibility_strategy: Strategy = Strategy.RULE


@dataclass(frozen=True)
class SupplyTransport:
    """Step 2.1/3 result: one transport of one item to the destination."""

    item: RequestedItem
    process: Any
    part: Any
    origin: Any
    destination: Any
    record: Any = None


@dataclass(frozen=True)
class Answer:
    """Result of steps 1 to 3: answer, refuse or wait.

    Attributes:
        decision: True = offer, False = refuse, None = wait for ``transports``.
        refuse_reason: why the request is refused, if it is.
        retry_after_tick: when a refused request may succeed (ADR 0029), if known.
        transports: transports to request before the request can be answered.
    """

    decision: Optional[bool]
    refuse_reason: Optional[SupplyRefuseReason] = None
    retry_after_tick: Optional[int] = None
    transports: tuple[SupplyTransport, ...] = field(default_factory=tuple)


def is_release(cfp: EntityRequestCFP) -> bool:
    """True for the release of an Order, False for a part supply."""
    return cfp.subject == RELEASE_SUBJECT


def empty_priority_chart() -> PriorityChart:
    """Priority Chart of an Order whose Work Order cannot be resolved."""
    return PriorityChart(product_configuration_id="unresolved", vaps={})


class SalesOrderFulfilment:
    """The fulfilment steps of an Order (sales).

    The release is answered at step 1; steps 2 and 3 follow on acceptance, steps 4
    and 5 are the Order Agent's Work Order execution.
    """

    def answer(self, cfp: EntityRequestCFP, context: FulfilmentContext) -> Answer:
        """Step 1: can the Order be fulfilled? The product does not exist yet.

        Raises:
            NotImplementedError: for feasibility strategies other than Rule.
        """
        if context.feasibility_strategy is Strategy.RULE:
            return Answer(decision=True)  # Rule: always accept
        raise NotImplementedError(
            f"feasibility strategy {context.feasibility_strategy.value}"
        )

    @staticmethod
    def produce(order: Any, resolver: Any) -> tuple[PriorityChart, Optional[str]]:
        """Step 2.0: the Work Order of the Order, as Priority Chart from its Feature Pool.

        Returns:
            The Priority Chart and None, or an empty chart and the failure reason.
        """
        if order is None:
            return empty_priority_chart(), "order of the release request is unknown"
        try:
            return resolver.resolve(order), None
        except WorkOrderResolutionError as error:
            logging.warning(
                f"work order resolution failed for order {order.identification}: {error}"
            )
            return empty_priority_chart(), str(error)

    @staticmethod
    def resolve(
        record: Any,
        priority_chart: PriorityChart,
        stock: Any,
        product_id: Optional[int],
        order_id: Any,
    ) -> Optional[str]:
        """Step 3: one Work Order, no batching; its main part (ADR 0022).

        The Order's product, else a part of the entry VAPs' main entity type reserved
        from stock.

        Returns:
            None, or the failure reason ``no_main_part_in_stock``.
        """
        record.main_part_id = product_id
        if record.main_part_id is not None or stock is None:
            return None  # no stock view (agent-only runs): requests without main part
        entity_types = []
        for node in priority_chart.vaps.values():
            if node.predecessors:
                continue  # entry VAPs only
            process = stock.find_process(node.name)
            entity_type = stock.main_entity_type(process) if process else None
            if entity_type is not None and entity_type not in entity_types:
                entity_types.append(entity_type)
        if not entity_types:
            return None  # the entry VAPs have no main entity (nothing to select)
        part = stock.reserve_part(entity_types[0], owner=order_id)
        if part is None:
            return f"{MAIN_PART_NOT_IN_STOCK}: {entity_types[0].name}"
        record.main_part_id = part.identification
        return None

    @staticmethod
    def delivery_tick(cfp: EntityRequestCFP, now: int) -> int:
        """The tick promised for the release: the due tick, else now."""
        due = cfp.due_tick if cfp.due_tick is not None and cfp.due_tick >= 0 else now
        return max(due, now)


class PartSupplyFulfilment:
    """The fulfilment steps of a part supply for a Resource Agent.

    The supply is answered after its transports are negotiated (steps 1 to 3 here,
    step 4 requests the transports, step 5 records their result).
    """

    def answer(self, cfp: EntityRequestCFP, context: FulfilmentContext) -> Answer:
        """Steps 1 to 3 for all items, all or nothing (ADR 0064).

        Once transports were requested, their answers decide.
        """
        progress = context.order_progress
        negotiations = context.negotiations
        if progress.supports_for_supply(cfp.cfp_id):  # transports requested before
            if negotiations.children_open(cfp.cfp_id):
                return Answer(decision=None)
            if negotiations.children_covered(cfp.cfp_id):
                return Answer(decision=True)
            return Answer(
                decision=False,
                refuse_reason=SupplyRefuseReason.NO_TRANSPORT,
                retry_after_tick=negotiations.children_retry_after(cfp.cfp_id),
            )
        stock = context.stock
        destination = stock.find_resource(cfp.destination_id)
        transports = []
        for item in cfp.items or [RequestedItem()]:
            part = stock.find_part(item.part_id)
            record = progress.record_of_main_part(item.part_id)
            origin = self.in_stock(stock, part, record)
            if part is None or destination is None or origin is None:
                return self.produce()
            if origin is destination:
                continue  # already where it is needed (on its carrier, if any)
            process = stock.transport_process(origin, destination, part)
            if process is None:  # step 2.1: no way to the destination
                return Answer(
                    decision=False, refuse_reason=SupplyRefuseReason.NO_TRANSPORT
                )
            transports.append(
                SupplyTransport(item, process, part, origin, destination, record)
            )
        if not transports:
            return Answer(decision=True)
        return Answer(decision=None, transports=self.resolve(transports))

    @staticmethod
    def in_stock(stock: Any, part: Any, record: Any) -> Optional[Any]:
        """Step 1: where the part will be: after the Order's committed transports, else in stock.

        A main part on a carrier has no stock location of its own; its planned
        location comes from the transports of the Order (ADR 0022).
        """
        if part is None:
            return None
        if record is not None and record.main_part_location_id is not None:
            return stock.find_resource(record.main_part_location_id)
        location = stock.location_of(part)
        return location if isinstance(location, StationaryResource) else None

    @staticmethod
    def produce() -> Answer:
        """Step 2.0: producing a missing part is not built: refuse (no recursion)."""
        return Answer(decision=False, refuse_reason=SupplyRefuseReason.NOT_IN_STOCK)

    @staticmethod
    def resolve(transports: list[SupplyTransport]) -> tuple[SupplyTransport, ...]:
        """Step 3: one transport per item, no batching."""
        return tuple(transports)

    @staticmethod
    def delivery_tick(
        cfp: EntityRequestCFP, context: FulfilmentContext, now: int
    ) -> int:
        """The tick promised: the end of the latest transport, or now if none is needed.

        A carrier offer binds the main part to its carrier (ADR 0022, 0029).
        """
        supports = context.order_progress.supports_for_supply(cfp.cfp_id)
        if not supports:
            return now  # already at the target (e.g. on its carrier there)
        # the window end is the process end: the part is there (ADR 0024)
        delivery = max(_bind_carrier(support, context) for support in supports)
        return max(delivery, now)

    @staticmethod
    def carrier_id(cfp: EntityRequestCFP, context: FulfilmentContext) -> Optional[Any]:
        """The carrier the part is delivered on, if an item keeps it on its carrier."""
        carried = next((i for i in cfp.items if i.keep_on_carrier), None)
        if carried is None:
            return None
        record = context.order_progress.record_of_main_part(carried.part_id)
        return record.carrier_id if record is not None else None


def _bind_carrier(support: Any, context: FulfilmentContext) -> int:
    """End of the accepted transport; a carrier offer binds the main part."""
    transport = context.negotiations.get_record(support.transport_cfp_id)
    accepted = [ps.proposal for ps in transport.proposals.values() if ps.accepted]
    carrier_offer = next((p for p in accepted if p.carrier_id), None)
    record = context.order_progress.record_of_main_part(support.part_id)
    if carrier_offer is not None and record is not None:
        record.carrier_id = carrier_offer.carrier_id
        record.carrier_agent_id = carrier_offer.sender_id
    return max(p.proposed_tick_window[1] for p in accepted)


_SALES_ORDER = SalesOrderFulfilment()
_PART_SUPPLY = PartSupplyFulfilment()


def fulfilment_for(
    cfp: EntityRequestCFP,
) -> SalesOrderFulfilment | PartSupplyFulfilment:
    """The strategy for the kind of request: release of an Order or part supply."""
    return _SALES_ORDER if is_release(cfp) else _PART_SUPPLY
