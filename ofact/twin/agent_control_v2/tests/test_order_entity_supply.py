# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the OrderAgent's Block 4 Entity Supply Fulfillment Evaluation (T-0104).

PartRequests of the printer for a t-shirt of the real ``mini_factory``: in stock in
the warehouse -> transport request to the AGV (transport_p); already at the
printer -> accept; unknown -> refuse.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_order_entity_supply.py
"""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from ofact.twin.agent_control_v2.agent_context.order import (
    OrderProgress,
    SupportProcessState,
)
from ofact.twin.agent_control_v2.agent_context.shared import NegotiationProgress
from ofact.twin.agent_control_v2.behaviours.order import (
    OrderCFPResponder,
    OrderProposalReaction,
)
from ofact.twin.agent_control_v2.services.stock_provider import (
    StockProvider,
    SupplyRefuseReason,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (
    EntityRequestCFP,
    ProcessExecutionProposal,
    RequestedItem,
)


def _shirt(f):
    return sorted(f.shirts, key=lambda s: s.identification)[0]


@pytest.fixture
def oa(mini_factory):
    spawned = []
    agent = SimpleNamespace(
        name="order_agent_1",
        jid="order_agent_1@localhost",
        config=None,
        order_progress=OrderProgress(owner_agent_id="order_agent_1"),
        negotiation_progress=NegotiationProgress("order_agent_1"),
        time_provider=SimpleNamespace(current_tick=0, tick_duration=None),
        stock_provider=StockProvider(mini_factory.state_model),
        add_behaviour=spawned.append,
        get=lambda key: None,
        spawned=spawned,
    )
    responder = OrderCFPResponder()
    responder.agent = agent
    return SimpleNamespace(agent=agent, responder=responder, factory=mini_factory)


def _part_request(oa, part_id, target):
    cfp = EntityRequestCFP(
        subject="supply_t_shirt",
        cfp_id=uuid4(),
        sender_id="printer_agent@localhost",
        deadline_tick=50,
        items=[RequestedItem(part_id=part_id)],
        target_location=target.name,
        destination_ids=[target.identification],
        due_tick=441,
        consumed=True,
    )
    oa.agent.negotiation_progress.add_record(cfp, is_initiator=False)
    return cfp


# ---------- StockProvider ----------


def test_transport_process_from_warehouse_to_printer_is_found(mini_factory):
    stock = StockProvider(mini_factory.state_model)
    process = stock.transport_process(mini_factory.warehouse, mini_factory.workstation)
    assert process is mini_factory.transport_process


def test_no_transport_process_between_unconnected_resources(mini_factory):
    stock = StockProvider(mini_factory.state_model)
    assert stock.transport_process(mini_factory.workstation, mini_factory.agv) is None


def test_part_and_resource_are_found_by_identification(mini_factory):
    stock = StockProvider(mini_factory.state_model)
    shirt = _shirt(mini_factory)
    assert (
        stock.find_part(shirt.identification),
        stock.find_resource(mini_factory.workstation.identification),
    ) == (shirt, mini_factory.workstation)


# ---------- Block 4 ----------


def test_part_in_stock_elsewhere_requests_its_transport_and_defers(oa):
    f = oa.factory
    cfp = _part_request(oa, _shirt(f).identification, f.workstation)
    result = oa.responder.eval_cfp_fn(cfp)
    child_id = oa.agent.negotiation_progress.get_record(cfp.cfp_id).child_ids[0]
    transport = oa.agent.negotiation_progress.get_record(child_id).cfp
    assert (
        result,
        transport.subject,
        transport.origin_id,
        transport.destination_id,
        transport.main_part_id,
        len(oa.agent.spawned),
    ) == (
        None,
        "transport_p",
        f.warehouse.identification,
        f.workstation.identification,
        _shirt(f).identification,
        1,
    )


def test_part_already_at_the_target_is_accepted(oa):
    f = oa.factory
    cfp = _part_request(oa, _shirt(f).identification, f.warehouse)
    assert oa.responder.eval_cfp_fn(cfp) is True


def test_unknown_part_is_refused_as_not_in_stock(oa):
    cfp = _part_request(oa, 999_999, oa.factory.workstation)
    result = oa.responder.eval_cfp_fn(cfp)
    assert (result, oa.agent.refusals[str(cfp.cfp_id)]) == (
        False,
        SupplyRefuseReason.NOT_IN_STOCK,
    )


def test_part_without_transport_process_is_refused(oa):
    f = oa.factory
    shirt = _shirt(f)
    f.warehouse.remove_entity(shirt)
    f.workstation.add_entity(shirt)
    cfp = _part_request(
        oa, shirt.identification, f.warehouse
    )  # no printer -> warehouse
    result = oa.responder.eval_cfp_fn(cfp)
    assert (result, oa.agent.refusals[str(cfp.cfp_id)]) == (
        False,
        SupplyRefuseReason.NO_TRANSPORT,
    )


def _transport_awarded(oa, end_tick):
    f = oa.factory
    cfp = _part_request(oa, _shirt(f).identification, f.workstation)
    oa.responder.eval_cfp_fn(cfp)
    negotiations = oa.agent.negotiation_progress
    child_id = negotiations.get_record(cfp.cfp_id).child_ids[0]
    negotiations.add_proposal(
        ProcessExecutionProposal(
            proposal_id=uuid4(),
            sender_id="agv_agent@localhost",
            cfp_id=child_id,
            proposed_tick_window=(1, end_tick),
        )
    )
    negotiations.set_proposal_decision(child_id, "agv_agent@localhost")
    return cfp


def test_awarded_transport_lets_the_supply_be_accepted(oa):
    cfp = _transport_awarded(oa, end_tick=30)
    assert oa.responder.eval_cfp_fn(cfp) is True


def test_supply_offer_promises_the_end_of_the_transport(oa):
    cfp = _transport_awarded(oa, end_tick=30)  # window [1, 30): process end 30
    oa.responder.eval_cfp_fn(cfp)
    assert oa.responder.build_proposal_fn(cfp).delivery_tick == 30


def test_transport_without_award_refuses_the_supply(oa):
    f = oa.factory
    cfp = _part_request(oa, _shirt(f).identification, f.workstation)
    oa.responder.eval_cfp_fn(cfp)
    child_id = oa.agent.negotiation_progress.get_record(cfp.cfp_id).child_ids[0]
    oa.agent.negotiation_progress.drop(child_id)  # no AGV accepted
    result = oa.responder.eval_cfp_fn(cfp)
    assert (result, oa.agent.refusals[str(cfp.cfp_id)]) == (
        False,
        SupplyRefuseReason.NO_TRANSPORT,
    )


def test_awarded_supply_commits_its_transport(oa):
    cfp = _transport_awarded(oa, end_tick=30)
    reaction = OrderProposalReaction()
    reaction.agent = oa.agent
    reaction.handle_accepted(cfp, proposal=None)
    support = oa.agent.order_progress.support_for_supply(cfp.cfp_id)
    assert support.state is SupportProcessState.COMMITTED


def test_execution_result_completes_the_support_process(oa):
    cfp = _transport_awarded(oa, end_tick=30)
    progress = oa.agent.order_progress
    support = progress.support_for_supply(cfp.cfp_id)
    progress.set_support_result(support.transport_cfp_id, success=True)
    assert support.state is SupportProcessState.COMPLETED


def _two_part_request(oa, target, second_part_id=None):
    f = oa.factory
    shirts = sorted(f.shirts, key=lambda s: s.identification)
    second = shirts[1].identification if second_part_id is None else second_part_id
    cfp = EntityRequestCFP(
        subject="supply_t_shirt",
        cfp_id=uuid4(),
        sender_id="printer_agent@localhost",
        deadline_tick=50,
        items=[
            RequestedItem(part_id=shirts[0].identification),
            RequestedItem(part_id=second),
        ],
        target_location=target.name,
        destination_ids=[target.identification],
        due_tick=441,
        consumed=True,
    )
    oa.agent.negotiation_progress.add_record(cfp, is_initiator=False)
    return cfp


def _award(oa, child_id, end_tick):
    negotiations = oa.agent.negotiation_progress
    negotiations.add_proposal(
        ProcessExecutionProposal(
            proposal_id=uuid4(),
            sender_id="agv_agent@localhost",
            cfp_id=child_id,
            proposed_tick_window=(1, end_tick),
        )
    )
    negotiations.set_proposal_decision(child_id, "agv_agent@localhost")


def test_request_for_two_parts_requests_one_transport_each(oa):
    cfp = _two_part_request(oa, oa.factory.workstation)
    result = oa.responder.eval_cfp_fn(cfp)
    supports = oa.agent.order_progress.supports_for_supply(cfp.cfp_id)
    assert (result, len(supports), len(oa.agent.spawned)) == (None, 2, 2)


def test_request_with_one_unknown_part_is_refused_without_transport(oa):
    cfp = _two_part_request(oa, oa.factory.workstation, second_part_id=-1)
    result = oa.responder.eval_cfp_fn(cfp)
    assert (result, oa.agent.refusals[str(cfp.cfp_id)], oa.agent.spawned) == (
        False,
        SupplyRefuseReason.NOT_IN_STOCK,
        [],
    )


def test_offer_for_two_parts_promises_the_end_of_the_later_transport(oa):
    cfp = _two_part_request(oa, oa.factory.workstation)
    oa.responder.eval_cfp_fn(cfp)
    first, second = oa.agent.negotiation_progress.get_record(cfp.cfp_id).child_ids
    _award(oa, first, end_tick=30)
    _award(oa, second, end_tick=50)
    assert oa.responder.eval_cfp_fn(cfp) is True
    assert oa.responder.build_proposal_fn(cfp).delivery_tick == 50


def test_awarded_supply_commits_the_transports_of_all_its_parts(oa):
    cfp = _two_part_request(oa, oa.factory.workstation)
    oa.responder.eval_cfp_fn(cfp)
    progress = oa.agent.order_progress
    progress.commit_support_for_supply(cfp.cfp_id)
    assert [s.state for s in progress.supports_for_supply(cfp.cfp_id)] == [
        SupportProcessState.COMMITTED,
        SupportProcessState.COMMITTED,
    ]
