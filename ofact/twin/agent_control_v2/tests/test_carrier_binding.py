# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the carrier binding (ADR 0022, E-017 T-0120).

The carrier agent binds its carrier to the order of the first offer with
``keep_on_carrier``; other orders are refused until the binding ends; the OA
keeps the carrier and the planned location of its main part. Uses the real
``agv_carrier_factory``.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_carrier_binding.py
"""

from itertools import count
from uuid import uuid4

from ofact.twin.agent_control_v2.agent_context.order import (
    OrderProgress,
    SupportProcess,
)
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.behaviours.resource import (
    ResourceCFPResponder,
    ResourceProposalReaction,
)
from ofact.twin.agent_control_v2.services.process_organisation import RefuseReason
from ofact.twin.agent_control_v2.utils.messaging_models import (
    PriorityChart,
    ProcessExecutionCFP,
    ValueAddedProcessNode,
)

_ids = count()


def _agv_agent(f):
    return ResourceAgent(
        f"agv_agent_t0120_{next(_ids)}",
        resources=[f.agv],
        processes=f.state_model.get_all_processes(),
        state_model=f.state_model,
    )


def _move_request(f, agent, order_id, shirt=None):
    shirt = shirt or f.shirts[0]
    cfp = ProcessExecutionCFP(
        subject="move_p",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        related_order_id=order_id,
        preferred_tick_window=(1, 5000),
        main_part_id=shirt.identification,
        origin_id=f.warehouse.identification,
        destination_id=f.workstation.identification,
        keep_on_carrier=True,
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder = ResourceCFPResponder()
    responder.agent = agent
    return cfp, responder


def test_offer_with_keep_on_carrier_binds_the_carrier(agv_carrier_factory):
    agent = _agv_agent(agv_carrier_factory)
    order_id = uuid4()
    cfp, responder = _move_request(agv_carrier_factory, agent, order_id)
    responder.eval_cfp_fn(cfp)
    assert agent.bound_order == order_id


def test_other_order_is_refused_while_the_carrier_is_bound(agv_carrier_factory):
    f = agv_carrier_factory
    agent = _agv_agent(f)
    first, responder = _move_request(f, agent, uuid4())
    responder.eval_cfp_fn(first)
    second, _ = _move_request(f, agent, uuid4(), shirt=f.shirts[1])
    assert (responder.eval_cfp_fn(second), agent.refusals[str(second.cfp_id)]) == (
        False,
        RefuseReason.CARRIER_BOUND,
    )


def test_rejected_offer_releases_the_provisional_binding(agv_carrier_factory):
    agent = _agv_agent(agv_carrier_factory)
    cfp, responder = _move_request(agv_carrier_factory, agent, uuid4())
    responder.eval_cfp_fn(cfp)
    responder.build_proposal_fn(cfp)
    reaction = ResourceProposalReaction()
    reaction.agent = agent
    reaction.handle_rejected(cfp, proposal=None)
    assert agent.bound_order is None


def test_awarded_offer_keeps_the_binding_after_its_reservation(agv_carrier_factory):
    agent = _agv_agent(agv_carrier_factory)
    order_id = uuid4()
    cfp, responder = _move_request(agv_carrier_factory, agent, order_id)
    responder.eval_cfp_fn(cfp)
    responder.build_proposal_fn(cfp)
    reaction = ResourceProposalReaction()
    reaction.agent = agent
    reaction.handle_accepted(cfp, proposal=None)
    agent.release_provisional_binding(str(cfp.cfp_id))  # e.g. expiry check later
    assert agent.bound_order == order_id


def test_committed_transport_moves_the_planned_main_part_location():
    progress = OrderProgress(owner_agent_id="order_agent")
    order_id = uuid4()
    progress.add_record(
        order_id=order_id,
        priority_chart=PriorityChart(
            product_configuration_id="p",
            vaps={1: ValueAddedProcessNode(id=1, name="print_on_agv_p")},
        ),
        current_tick=0,
    )
    record = progress.get_record(order_id)
    record.main_part_id = 7
    supply_id = uuid4()
    progress.add_support_process(
        SupportProcess(
            transport_cfp_id=uuid4(),
            supply_cfp_id=supply_id,
            process_name="move_p",
            part_id=7,
            destination_id=42,
        )
    )
    progress.commit_support_for_supply(supply_id)
    assert record.main_part_location_id == 42
