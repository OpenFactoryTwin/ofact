# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the ResourceAgent's Blocks 1 + 2 (T-0101).

Process Organisation (capability, duration, part demand) and Availability Check
(own schedule, main part location) on the real ``mini_factory`` of the v2
simulation execution tests: printer with ``print_p`` (60 s, main part t-shirt,
ink as ingredient), AGV with ``transport_p``.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_resource_organisation.py
"""

from datetime import timedelta
from itertools import count
from uuid import uuid4

import pytest

from ofact.twin.agent_control_v2.agent_context.resource import BranchState, TimeWindow
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.behaviours.resource import (
    ResourceCFPResponder,
    _requested_items,
)
from ofact.twin.agent_control_v2.config.agent_config import (
    AllocationMode,
    ResourceAgentConfig,
)
from ofact.twin.agent_control_v2.services.availability_check import SupplyNeed
from ofact.twin.agent_control_v2.services.process_organisation import (
    RefuseReason,
    derive_process_capabilities,
    duration_in_ticks,
    location_of,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (
    EntityRequestProposal,
    ProcessExecutionCFP,
)

_ids = count()
ALLOCATION = ResourceAgentConfig().allocation_mode


def _processes(f):
    return [f.transport_process, f.print_process]


# ---------- Process Organisation (service) ----------


def test_printer_can_perform_printing_but_not_transport(mini_factory):
    f = mini_factory
    capabilities = derive_process_capabilities(
        [f.workstation], _processes(f), timedelta(seconds=1), ALLOCATION
    )
    assert list(capabilities) == ["print_p"]


def test_agv_can_perform_transport(mini_factory):
    f = mini_factory
    capabilities = derive_process_capabilities(
        [f.agv], _processes(f), timedelta(seconds=1), ALLOCATION
    )
    assert list(capabilities) == ["transport_p"]


def test_duration_is_the_process_time_model_estimate_in_ticks(mini_factory):
    f = mini_factory
    capability = derive_process_capabilities(
        [f.workstation], _processes(f), timedelta(seconds=1), ALLOCATION
    )["print_p"]
    assert capability.duration_ticks == 60


@pytest.mark.parametrize(
    "seconds, tick, ticks",
    [
        (60, timedelta(minutes=1), 1),
        (61, timedelta(minutes=1), 2),
        (0, timedelta(seconds=1), 0),
    ],
)
def test_duration_converts_to_whole_ticks(seconds, tick, ticks):
    assert duration_in_ticks(seconds, tick) == ticks


def test_part_demand_main_part_pre_planned_ink_dispatched(mini_factory):
    f = mini_factory
    capability = derive_process_capabilities(
        [f.workstation], _processes(f), timedelta(seconds=1), ALLOCATION
    )["print_p"]
    assert [
        (d.entity_type, d.main_part, d.allocation) for d in capability.part_demand
    ] == [
        (f.t_shirt, True, AllocationMode.PRE_PLANNED),
        (f.ink, False, AllocationMode.DISPATCHED),
    ]


def test_part_location_is_the_owner_of_its_storage(mini_factory):
    assert location_of(mini_factory.shirts[0]) is mini_factory.warehouse


# ---------- Blocks 1 + 2 in the ResourceAgent ----------


def _printer_agent(f):
    return ResourceAgent(
        f"printer_agent_{next(_ids)}",
        resources=[f.workstation],
        processes=_processes(f),
        state_model=f.state_model,
    )


def _responder(agent):
    behaviour = ResourceCFPResponder()
    behaviour.agent = agent
    return behaviour


def _cfp(subject, window=(0, 500), main_part=None, agent=None):
    cfp = ProcessExecutionCFP(
        subject=subject,
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        preferred_tick_window=window,
        main_part_id=main_part.identification if main_part is not None else None,
    )
    if agent is not None:  # the participant FSM stores received CFPs before evaluating
        agent.negotiation_progress.add_record(cfp, is_initiator=False)
    return cfp


def _shirt_at_printer(f):
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    f.warehouse.remove_entity(shirt)
    f.workstation.add_entity(shirt)
    return shirt


def test_agent_offers_its_capabilities_at_the_directory(mini_factory):
    agent = _printer_agent(mini_factory)
    assert [c.capability_name for c in agent.derive_capabilities()] == ["print_p"]


def test_not_capable_request_is_refused_with_reason(mini_factory):
    agent = _printer_agent(mini_factory)
    cfp = _cfp("transport_p")
    result = _responder(agent).eval_cfp_fn(cfp)
    assert (result, agent.refusals[str(cfp.cfp_id)]) == (
        False,
        RefuseReason.NOT_CAPABLE,
    )


def test_capable_free_request_with_main_part_present_is_accepted(mini_factory):
    agent = _printer_agent(mini_factory)
    cfp = _cfp("print_p", main_part=_shirt_at_printer(mini_factory))
    assert _responder(agent).eval_cfp_fn(cfp) is True


def test_window_has_the_process_duration(mini_factory):
    agent = _printer_agent(mini_factory)
    cfp = _cfp("print_p", window=(5, 500), main_part=_shirt_at_printer(mini_factory))
    _responder(agent).eval_cfp_fn(cfp)
    window = agent.offer_windows[str(cfp.cfp_id)]
    assert (window.start, window.duration) == (5, 60)


def test_request_without_free_window_is_refused_with_reason(mini_factory):
    agent = _printer_agent(mini_factory)
    agent.local_schedule.book_time_window("other", TimeWindow(start=0, end=100))
    cfp = _cfp("print_p", window=(0, 100), main_part=_shirt_at_printer(mini_factory))
    result = _responder(agent).eval_cfp_fn(cfp)
    assert (result, agent.refusals[str(cfp.cfp_id)]) == (False, RefuseReason.NO_SLOT)


def test_main_part_elsewhere_marks_the_branch_as_needing_supply(mini_factory):
    f = mini_factory
    agent = _printer_agent(f)
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]  # in the warehouse
    cfp = _cfp("print_p", main_part=shirt, agent=agent)
    result = _responder(agent).eval_cfp_fn(cfp)
    branch = agent.supply_branches[str(cfp.cfp_id)]
    assert (result, branch.state, branch.needs) == (
        None,
        BranchState.AWAITING_SUPPLY,
        (SupplyNeed(f.t_shirt, f.workstation, shirt),),
    )


def test_parked_branch_requests_the_main_part_by_its_latest_start(mini_factory):
    f = mini_factory
    agent = _printer_agent(f)
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    cfp = _cfp("print_p", window=(5, 500), main_part=shirt, agent=agent)
    _responder(agent).eval_cfp_fn(cfp)
    child_id = agent.negotiation_progress.get_record(cfp.cfp_id).child_ids[0]
    supply = agent.negotiation_progress.get_record(child_id).cfp
    assert (
        supply.items[0].part_id,
        supply.destination_ids,
        supply.due_tick,
        supply.predecessor_cfp_chain,
    ) == (
        shirt.identification,
        [f.workstation.identification],
        440,
        [cfp.cfp_id],
    )  # 500 - 60


def _parked(f):
    agent = _printer_agent(f)
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    cfp = _cfp("print_p", window=(5, 500), main_part=shirt, agent=agent)
    responder = _responder(agent)
    responder.eval_cfp_fn(cfp)
    child_id = agent.negotiation_progress.get_record(cfp.cfp_id).child_ids[0]
    return agent, responder, cfp, child_id


def test_parked_branch_waits_while_the_entity_request_is_open(mini_factory):
    agent, responder, cfp, _ = _parked(mini_factory)
    assert responder.eval_cfp_fn(cfp) is None


def test_covered_branch_resumes_after_the_promised_delivery(mini_factory):
    agent, responder, cfp, child_id = _parked(mini_factory)
    negotiations = agent.negotiation_progress
    negotiations.add_proposal(
        EntityRequestProposal(
            proposal_id=uuid4(),
            sender_id="oa@localhost",
            cfp_id=child_id,
            delivery_tick=40,
        )
    )
    negotiations.set_proposal_decision(child_id, "oa@localhost")
    result = responder.eval_cfp_fn(cfp)
    branch = agent.supply_branches[str(cfp.cfp_id)]
    assert (result, branch.state, agent.offer_windows[str(cfp.cfp_id)].start) == (
        True,
        BranchState.COVERED,
        40,
    )


def test_uncovered_branch_refuses_the_request(mini_factory):
    agent, responder, cfp, child_id = _parked(mini_factory)
    agent.negotiation_progress.drop(child_id)  # no acceptable supply offer
    result = responder.eval_cfp_fn(cfp)
    assert (result, agent.refusals[str(cfp.cfp_id)]) == (False, RefuseReason.NO_SUPPLY)


# ---------- part count (T-0110: t_shirt amounts are floats) ----------


def _ink_node(amount):
    from ofact.twin.state_model.process_models import EntityTransformationNode as ETN
    import ofact.twin.state_model.entities as ent

    return ETN(
        ent.EntityType("ink"),
        amount,
        ETN.TransformationTypes.INGREDIENT,
        ETN.IoBehaviours.EXIST,
    )


def test_whole_number_float_amount_counts_as_parts():
    from ofact.twin.agent_control_v2.services.process_organisation import part_count

    assert part_count(_ink_node(2.0)) == 2


def test_fractional_amount_is_rejected():
    import pytest

    from ofact.twin.agent_control_v2.services.process_organisation import part_count

    with pytest.raises(ValueError, match="fractional amount 0.5 of ink"):
        part_count(_ink_node(0.5))


def test_needs_of_one_request_become_items_with_free_units_merged(mini_factory):
    f = mini_factory
    shirts = sorted(f.shirts, key=lambda s: s.identification)[:2]
    capability = derive_process_capabilities(
        [f.workstation], _processes(f), timedelta(seconds=1), ALLOCATION
    )["print_p"]
    needs = [
        SupplyNeed(f.t_shirt, f.workstation, shirts[0]),
        SupplyNeed(f.t_shirt, f.workstation),
        SupplyNeed(f.t_shirt, f.workstation),
        SupplyNeed(f.t_shirt, f.workstation, shirts[1]),
    ]
    items = _requested_items(needs, capability)
    assert [(i.part_id, i.amount) for i in items] == [
        (shirts[0].identification, 1),
        (None, 2),
        (shirts[1].identification, 1),
    ]
