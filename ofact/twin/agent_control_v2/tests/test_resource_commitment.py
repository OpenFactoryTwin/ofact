# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of Block 4 commitment, rejection and cancellation (T-0106).

Rejected offers release their reservation and cancel awarded sub-requests
downward; withdrawn awards free the booking; expired reservations are released.
Uses the real ``mini_factory`` and real agents.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_resource_commitment.py
"""

import asyncio
from datetime import datetime
from itertools import count
from types import SimpleNamespace
from uuid import uuid4

import ofact.twin.agent_control_v2.agents.basic as basic
import ofact.twin.state_model.entities as ent
from ofact.twin.agent_control_v2.agent_context.order import (
    OrderProgress,
    SupportProcess,
    SupportProcessState,
)
from ofact.twin.agent_control_v2.agent_context.resource import (
    LocalSchedule,
    ScheduledProcessExecutionState,
    TimeWindow,
)
from ofact.twin.agent_control_v2.agent_context.shared import NegotiationProgress
from ofact.twin.agent_control_v2.agents.order import OrderAgent
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.behaviours.order import OrderProposalReaction
from ofact.twin.agent_control_v2.behaviours.resource import (
    ResourceCFPResponder,
    ResourceProposalReaction,
)
from ofact.twin.agent_control_v2.utils.contact_provider import InProcessDirectory
from ofact.twin.agent_control_v2.utils.messaging_models import (
    EntityRequestCFP,
    EntityRequestProposal,
    PriorityChart,
    ProcessExecutionCFP,
    ProcessExecutionProposal,
    ValueAddedProcessNode,
)
from ofact.twin.agent_control_v2.utils.simulation_clock import (
    END_OF_SIMULATION,
    SimulationClock,
)
from ofact.twin.state_model.sales import Order

_ids = count()


def _printer_agent(f, resource=None):
    return ResourceAgent(
        f"printer_agent_t0106_{next(_ids)}",
        resources=[resource or f.workstation],
        processes=f.state_model.get_all_processes(),
        state_model=f.state_model,
    )


def _print_request(agent, main_part=None, window=(5, 500)):
    cfp = ProcessExecutionCFP(
        subject="print_p",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        preferred_tick_window=window,
        main_part_id=main_part.identification if main_part is not None else None,
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    return cfp


def _offered(agent, cfp):
    responder = ResourceCFPResponder()
    responder.agent = agent
    result = responder.eval_cfp_fn(cfp)
    if result is True:
        responder.build_proposal_fn(cfp)  # reserves the window
    return responder


def _reaction(agent):
    reaction = ResourceProposalReaction()
    reaction.agent = agent
    return reaction


def _state(agent, cfp):
    return agent.local_schedule._scheduled_pes[
        next(
            pe.id
            for pe in agent.local_schedule._scheduled_pes.values()
            if pe.cfp_id == str(cfp.cfp_id)
        )
    ].state


# ---------- ResourceAgent ----------


def test_rejected_offer_releases_the_reservation(mini_factory):
    agent = _printer_agent(mini_factory)
    cfp = _print_request(agent)
    _offered(agent, cfp)
    _reaction(agent).handle_rejected(cfp, proposal=None)
    assert _state(agent, cfp) is ScheduledProcessExecutionState.CANCELLED


def test_withdrawn_award_frees_the_booking(mini_factory):
    agent = _printer_agent(mini_factory)
    cfp = _print_request(agent)
    _offered(agent, cfp)
    agent.local_schedule.commit_process_execution(str(cfp.cfp_id))
    _reaction(agent).handle_cancelled(cfp.cfp_id)
    assert _state(agent, cfp) is ScheduledProcessExecutionState.CANCELLED


def _with_awarded_supply(f):
    agent = _printer_agent(f)
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]  # in the warehouse
    cfp = _print_request(agent, main_part=shirt)
    _offered(agent, cfp)  # parks the branch, requests the shirt
    negotiations = agent.negotiation_progress
    child_id = negotiations.get_record(cfp.cfp_id).child_ids[0]
    negotiations.add_proposal(
        EntityRequestProposal(
            proposal_id=uuid4(),
            sender_id="order_agent@localhost",
            cfp_id=child_id,
            delivery_tick=50,
        )
    )
    negotiations.set_proposal_decision(child_id, "order_agent@localhost")
    return agent, cfp, child_id


def test_rejected_offer_cancels_the_awarded_part_request_downward(mini_factory):
    agent, cfp, child_id = _with_awarded_supply(mini_factory)
    messages = _reaction(agent).handle_rejected(cfp, proposal=None)
    assert [(m.metadata["performative"], str(m.to)) for m in messages] == [
        ("cancel", "order_agent@localhost")
    ]


def test_rejected_offer_forgets_the_parked_branch(mini_factory):
    agent, cfp, _ = _with_awarded_supply(mini_factory)
    _reaction(agent).handle_rejected(cfp, proposal=None)
    assert str(cfp.cfp_id) not in agent.supply_branches


def test_expired_reservation_is_released():
    schedule = LocalSchedule("printer_agent")
    schedule.reserve_time_window("cfp", TimeWindow(start=10, end=69), valid_until=5)
    released = schedule.release_expired(current_tick=6)
    assert [pe.state for pe in released] == [ScheduledProcessExecutionState.CANCELLED]


# ---------- OrderAgent: transport of a rejected / withdrawn supply ----------


def _oa_with_awarded_transport():
    progress = OrderProgress(owner_agent_id="order_agent_1")
    negotiations = NegotiationProgress("order_agent_1")
    supply = EntityRequestCFP(
        subject="supply_t_shirt",
        cfp_id=uuid4(),
        sender_id="printer_agent@localhost",
        deadline_tick=10,
        target_location="printer",
    )
    negotiations.add_record(supply, is_initiator=False)
    transport = ProcessExecutionCFP(
        subject="transport_p",
        cfp_id=uuid4(),
        sender_id="order_agent_1@localhost",
        deadline_tick=10,
        preferred_tick_window=(0, 500),
    )
    negotiations.add_record(transport, is_initiator=True, parent_id=supply.cfp_id)
    negotiations.add_proposal(
        ProcessExecutionProposal(
            proposal_id=uuid4(),
            sender_id="agv_agent@localhost",
            cfp_id=transport.cfp_id,
            proposed_tick_window=(1, 50),
        )
    )
    negotiations.set_proposal_decision(transport.cfp_id, "agv_agent@localhost")
    progress.add_support_process(
        SupportProcess(
            transport_cfp_id=transport.cfp_id,
            supply_cfp_id=supply.cfp_id,
            process_name="transport_p",
        )
    )
    reaction = OrderProposalReaction()
    reaction.agent = SimpleNamespace(
        name="order_agent_1",
        jid="order_agent_1@localhost",
        order_progress=progress,
        negotiation_progress=negotiations,
    )
    return reaction, supply, progress


def test_rejected_supply_cancels_its_transport_at_the_agv():
    reaction, supply, progress = _oa_with_awarded_transport()
    messages = reaction.handle_rejected(supply, proposal=None)
    assert (
        [(m.metadata["performative"], str(m.to)) for m in messages],
        progress.support_for_supply(supply.cfp_id).state,
    ) == ([("cancel", "agv_agent@localhost")], SupportProcessState.CANCELLED)


def test_withdrawn_supply_cancels_its_transport_at_the_agv():
    reaction, supply, progress = _oa_with_awarded_transport()
    messages = reaction.handle_cancelled(supply.cfp_id)
    assert [m.metadata["performative"] for m in messages] == ["cancel"]


# ---------- integration: the OA chooses one of two printers ----------


def test_rejected_printer_releases_its_reservation(mini_factory, monkeypatch):
    f = mini_factory
    monkeypatch.setattr(basic, "TIME_PROVIDER_KIND", "in-process")
    monkeypatch.setattr(basic, "CONTACT_PROVIDER_KIND", "in-process")
    clock = SimulationClock(datetime(2025, 7, 4, 7))
    clock.activate()
    InProcessDirectory().activate()
    second_printer = ent.WorkStation("printer_2", f.workstation.entity_type)
    printers = [_printer_agent(f), _printer_agent(f, second_printer)]
    rejected = []
    original = ResourceProposalReaction.handle_rejected

    def record_rejection(self, cfp, proposal):
        rejected.append(self.agent.name)
        return original(self, cfp, proposal)

    monkeypatch.setattr(ResourceProposalReaction, "handle_rejected", record_rejection)
    order_agent = OrderAgent(f"order_agent_t0106_{next(_ids)}")
    order_agent.order = Order(identifier="o", features_requested=[], products=[])
    order_agent.order_progress.add_record(
        order_id=uuid4(),
        priority_chart=PriorityChart(
            product_configuration_id="print_only",
            vaps={1: ValueAddedProcessNode(id=1, name="print_p")},
        ),
        current_tick=0,
    )

    async def scenario():
        clock.register("observer")
        end = clock.wait("observer")
        for printer in printers:
            await printer.start()
        await order_agent.start()
        assert await asyncio.wait_for(end, 10) == END_OF_SIMULATION
        for agent in [order_agent, *printers]:
            await agent.stop()

    try:
        asyncio.run(scenario())
    finally:
        SimulationClock.deactivate()
        InProcessDirectory.deactivate()
    blocking = [
        pe
        for printer in printers
        for pe in printer.local_schedule._scheduled_pes.values()
        if pe.state
        in (
            ScheduledProcessExecutionState.RESERVED,
            ScheduledProcessExecutionState.PENDING,
        )
    ]
    assert (len(rejected), blocking, order_agent.completed) == (1, [], True)


def test_second_offer_of_the_same_pass_gets_a_later_window(mini_factory):
    agent = _printer_agent(mini_factory)
    first, second = _print_request(agent), _print_request(agent)
    responder = ResourceCFPResponder()
    responder.agent = agent
    responder.eval_cfp_fn(first)
    responder.eval_cfp_fn(second)  # same window computed before any reservation
    a = responder.build_proposal_fn(first).proposed_tick_window
    b = responder.build_proposal_fn(second).proposed_tick_window
    assert b[0] >= a[1]  # half-open: no overlap, back-to-back allowed (ADR 0024)
