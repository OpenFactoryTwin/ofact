# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the ResourceAgent resource pool (T-0123).

One ResourceAgent with two AGVs of the real ``mini_factory``: one local
schedule per resource, the earliest feasible window wins (latest with
``alap``), commit / reject / execution feedback address the booking of the
chosen resource, and the carrier binding is held per carrier.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_multi_resource_agent.py
"""

from datetime import datetime
from itertools import count
from uuid import uuid4

import pytest

from ofact.twin.agent_control_v2.agent_context.resource import (
    ScheduledProcessExecutionState,
    TimeWindow,
)
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.behaviours.resource import (
    ResourceCFPResponder,
    ResourceProposalReaction,
)
from ofact.twin.agent_control_v2.services.process_organisation import RefuseReason
from ofact.twin.agent_control_v2.utils.messaging_models import ProcessExecutionCFP
from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
from ofact.twin.change_handler.change_handler_v2 import ChangeHandlerSimulationV2
from ofact.twin.state_model import entities as ent

_ids = count()


@pytest.fixture
def clock():
    clock = SimulationClock(datetime(2025, 7, 4, 7, 0))
    clock.activate()
    yield clock
    SimulationClock.deactivate()


def _second_agv(f):
    """A second AGV of the same type that can pick up and drop off like the first."""
    storage = ent.Storage(
        "agv_2_storage", ent.EntityType("storage"), 1, allowed_entity_type=f.t_shirt
    )
    agv_2 = ent.ActiveMovingResource(
        "agv_2", f.agv.entity_type, storage_places={f.t_shirt: [storage]}
    )
    f.pick_up_process.get_possible_destinations().append(agv_2)
    f.drop_off_process.get_possible_origins().append(agv_2)
    f.state_model.add_active_moving_resource(agv_2)
    return agv_2


def _pool_agent(f, change_handler=None):
    agv_2 = _second_agv(f)
    agent = ResourceAgent(
        f"agv_pool_agent_t0123_{next(_ids)}",
        resources=[f.agv, agv_2],
        processes=f.state_model.get_all_processes(),
        state_model=f.state_model,
        change_handler=change_handler,
    )
    return agent, agv_2


def _request(f, agent, order_id=None, keep_on_carrier=False, preference=None):
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    cfp = ProcessExecutionCFP(
        subject="transport_p",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        related_order_id=order_id,
        preferred_tick_window=(5, 500),
        main_part_id=shirt.identification,
        origin_id=f.warehouse.identification,
        destination_id=f.workstation.identification,
        keep_on_carrier=keep_on_carrier,
        time_preference=preference,
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder = ResourceCFPResponder()
    responder.agent = agent
    return cfp, responder


def _block(agent, resource, start, end):
    agent.schedule_of(resource).book_time_window(
        f"busy_{next(_ids)}", TimeWindow(start=start, end=end)
    )


def _reaction(agent):
    reaction = ResourceProposalReaction()
    reaction.agent = agent
    return reaction


def _booking(agent, resource, cfp):
    return agent.schedule_of(resource).find_process_execution_by_cfp(str(cfp.cfp_id))


def test_each_resource_gets_its_own_local_schedule(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    assert agent.schedule_of(mini_factory.agv) is not agent.schedule_of(agv_2)


def test_each_resource_gets_its_own_capabilities(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    assert agent.capabilities_of(agv_2)["transport_p"].resource is agv_2


def test_free_resources_tie_goes_to_the_first(mini_factory):
    agent, _ = _pool_agent(mini_factory)
    cfp, responder = _request(mini_factory, agent)
    responder.eval_cfp_fn(cfp)
    assert agent.cfp_resources[str(cfp.cfp_id)] is mini_factory.agv


def test_busy_first_resource_lets_the_second_take_the_request(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, mini_factory.agv, 1, 400)
    cfp, responder = _request(mini_factory, agent)
    responder.eval_cfp_fn(cfp)
    assert agent.cfp_resources[str(cfp.cfp_id)] is agv_2


def test_earliest_window_wins(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, mini_factory.agv, 1, 100)
    _block(agent, agv_2, 1, 50)
    cfp, responder = _request(mini_factory, agent)
    responder.eval_cfp_fn(cfp)
    assert agent.offer_windows[str(cfp.cfp_id)].start == 50  # agv_2 busy [1, 50)


def test_alap_takes_the_latest_window(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, mini_factory.agv, 450, 500)
    cfp, responder = _request(mini_factory, agent, preference="alap")
    responder.eval_cfp_fn(cfp)
    assert agent.cfp_resources[str(cfp.cfp_id)] is agv_2


def test_all_resources_busy_refuses_with_no_slot(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, mini_factory.agv, 1, 600)
    _block(agent, agv_2, 1, 600)
    cfp, responder = _request(mini_factory, agent)
    assert (responder.eval_cfp_fn(cfp), agent.refusals[str(cfp.cfp_id)]) == (
        False,
        RefuseReason.NO_SLOT,
    )


def test_offer_reserves_on_the_chosen_resource(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, mini_factory.agv, 1, 400)
    cfp, responder = _request(mini_factory, agent)
    responder.eval_cfp_fn(cfp)
    responder.build_proposal_fn(cfp)
    assert _booking(agent, agv_2, cfp).state is ScheduledProcessExecutionState.RESERVED


def test_commit_books_the_chosen_resource(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, mini_factory.agv, 1, 400)
    cfp, responder = _request(mini_factory, agent)
    responder.eval_cfp_fn(cfp)
    responder.build_proposal_fn(cfp)
    _reaction(agent).handle_accepted(cfp, proposal=None)
    assert _booking(agent, agv_2, cfp).state is ScheduledProcessExecutionState.PENDING


def test_reject_frees_the_chosen_resource(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, mini_factory.agv, 1, 400)
    cfp, responder = _request(mini_factory, agent)
    responder.eval_cfp_fn(cfp)
    responder.build_proposal_fn(cfp)
    _reaction(agent).handle_rejected(cfp, proposal=None)
    assert _booking(agent, agv_2, cfp) is None


def test_execution_start_marks_the_booking_of_the_chosen_resource(mini_factory, clock):
    f = mini_factory
    agent, agv_2 = _pool_agent(f, ChangeHandlerSimulationV2(f.state_model, clock))
    _block(agent, f.agv, 1, 400)
    cfp, responder = _request(f, agent)
    responder.eval_cfp_fn(cfp)
    responder.build_proposal_fn(cfp)
    _reaction(agent).handle_accepted(cfp, proposal=None)
    first = min(agent._submitted.values(), key=lambda s: s.index).plan_pes[0]
    agent.on_started(first, 405)
    assert _booking(agent, agv_2, cfp).state is ScheduledProcessExecutionState.EXECUTING


def test_plan_pes_name_the_chosen_resource(mini_factory, clock):
    f = mini_factory
    agent, agv_2 = _pool_agent(f, ChangeHandlerSimulationV2(f.state_model, clock))
    _block(agent, f.agv, 1, 400)
    cfp, responder = _request(f, agent)
    responder.eval_cfp_fn(cfp)
    responder.build_proposal_fn(cfp)
    _reaction(agent).handle_accepted(cfp, proposal=None)
    plan_pes = next(iter(agent._submitted.values())).plan_pes
    assert {pe.main_resource for pe in plan_pes} == {agv_2}


def test_bound_carrier_leaves_the_other_order_to_the_free_carrier(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    first, responder = _request(mini_factory, agent, uuid4(), keep_on_carrier=True)
    responder.eval_cfp_fn(first)
    second, _ = _request(mini_factory, agent, uuid4(), keep_on_carrier=True)
    responder.eval_cfp_fn(second)
    assert agent.cfp_resources[str(second.cfp_id)] is agv_2


def test_offer_names_the_chosen_carrier(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, mini_factory.agv, 1, 400)
    cfp, responder = _request(mini_factory, agent, uuid4(), keep_on_carrier=True)
    responder.eval_cfp_fn(cfp)
    assert responder.build_proposal_fn(cfp).carrier_id == agv_2.identification


def test_resource_holding_the_main_part_wins_over_an_earlier_window(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, agv_2, 1, 50)
    cfp, responder = _request(mini_factory, agent)
    part = agent.find_part(cfp.main_part_id)
    part.situated_in = agv_2
    responder.eval_cfp_fn(cfp)
    assert agent.cfp_resources[str(cfp.cfp_id)] is agv_2


def test_without_main_part_at_a_candidate_the_earliest_window_wins(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, agv_2, 1, 50)
    cfp, responder = _request(mini_factory, agent)
    responder.eval_cfp_fn(cfp)
    assert agent.cfp_resources[str(cfp.cfp_id)] is mini_factory.agv


# ---------- ADR 0029: capacity refusals say when to retry ----------


def test_no_slot_refusal_names_the_earliest_end_of_a_booking(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    _block(agent, mini_factory.agv, 1, 600)
    _block(agent, agv_2, 1, 700)
    cfp, responder = _request(mini_factory, agent)
    responder.eval_cfp_fn(cfp)
    assert agent.retry_after_ticks[str(cfp.cfp_id)] == 600


def test_carrier_bound_refusal_names_the_end_of_the_bound_carriers_bookings(
    mini_factory,
):
    agent, agv_2 = _pool_agent(mini_factory)
    for carrier, end in ((mini_factory.agv, 300), (agv_2, 200)):
        agent.bind_carrier(uuid4(), carrier=carrier)
        _block(agent, carrier, 1, end)
    cfp, responder = _request(mini_factory, agent, uuid4(), keep_on_carrier=True)
    responder.eval_cfp_fn(cfp)
    assert (
        agent.refusals[str(cfp.cfp_id)],
        agent.retry_after_ticks[str(cfp.cfp_id)],
    ) == (RefuseReason.CARRIER_BOUND, 200)


def test_not_capable_refusal_names_no_retry_tick(mini_factory):
    agent, _ = _pool_agent(mini_factory)
    cfp, responder = _request(mini_factory, agent)
    cfp = cfp.model_copy(update={"subject": "unknown_process"})
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder.eval_cfp_fn(cfp)
    assert str(cfp.cfp_id) not in agent.retry_after_ticks


def test_carrier_bound_refusal_uses_the_later_binding_estimate(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    for carrier, end, estimate in ((mini_factory.agv, 300, 900), (agv_2, 200, 800)):
        agent.bind_carrier(uuid4(), carrier=carrier, release_tick=estimate)
        _block(agent, carrier, 1, end)
    cfp, responder = _request(mini_factory, agent, uuid4(), keep_on_carrier=True)
    responder.eval_cfp_fn(cfp)
    assert agent.retry_after_ticks[str(cfp.cfp_id)] == 800


def test_binding_estimate_update_replaces_the_estimate(mini_factory):
    agent, agv_2 = _pool_agent(mini_factory)
    order_id = uuid4()
    agent.bind_carrier(order_id, carrier=agv_2, release_tick=800)
    agent.update_binding_estimate(order_id, agv_2.identification, 500)
    assert agent.binding_release_tick(agv_2) == 500


# ---------- ADR 0034: a booked single process moves the planned carrier location ----------


def test_booked_single_process_of_a_carrier_sets_its_planned_location(mini_factory):
    from ofact.twin.state_model import process_models as pm
    from ofact.twin.state_model import processes as pr

    f = mini_factory
    agv_type = f.agv.entity_type
    move_vap = pr.ValueAddedProcess(
        "move_vap",
        lead_time_controller=pr.ProcessTimeController(
            pm.SimpleSingleValueDistributedProcessTimeModel(60)
        ),
        transition_controller=pr.TransitionController(
            pm.TransitionModel([f.warehouse], [f.workstation])
        ),
        quality_controller=pr.QualityController(
            pm.SimpleBernoulliDistributedQualityModel()
        ),
        transformation_controller=pr.TransformationController(
            pm.TransformationModel([])
        ),
        resource_controller=pr.ResourceController(
            pm.ResourceModel([pm.ResourceGroup([agv_type], [agv_type])])
        ),
        feature=None,
        predecessors=[],
        successors=[],
    )
    agent = ResourceAgent(
        f"agv_agent_adr0034_{next(_ids)}",
        resources=[f.agv],
        processes=[*f.state_model.get_all_processes(), move_vap],
        state_model=f.state_model,
    )
    cfp = ProcessExecutionCFP(
        subject="move_vap",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        related_order_id=uuid4(),
        preferred_tick_window=(5, 500),
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder = ResourceCFPResponder()
    responder.agent = agent
    responder.eval_cfp_fn(cfp)
    responder.build_proposal_fn(cfp)
    assert agent.carrier_location(f.agv) is f.workstation


# ---------- ADR 0034: the bound carrier is a provided further resource ----------


def _station_agent_with_carrier_process(f):
    from ofact.twin.state_model import process_models as pm
    from ofact.twin.state_model import processes as pr

    ws_type, agv_type = f.workstation.entity_type, f.agv.entity_type
    work_vap = pr.ValueAddedProcess(
        "work_on_carrier_vap",
        lead_time_controller=pr.ProcessTimeController(
            pm.SimpleSingleValueDistributedProcessTimeModel(60)
        ),
        transition_controller=pr.TransitionController(
            pm.TransitionModel([f.workstation], [f.workstation])
        ),
        quality_controller=pr.QualityController(
            pm.SimpleBernoulliDistributedQualityModel()
        ),
        transformation_controller=pr.TransformationController(
            pm.TransformationModel([])
        ),
        resource_controller=pr.ResourceController(
            pm.ResourceModel([pm.ResourceGroup([ws_type, agv_type], [ws_type])])
        ),
        feature=None,
        predecessors=[],
        successors=[],
    )
    agent = ResourceAgent(
        f"station_agent_adr0034_{next(_ids)}",
        resources=[f.workstation],
        processes=[*f.state_model.get_all_processes(), work_vap],
        state_model=f.state_model,
    )
    return agent


def _work_request(agent, carrier_id):
    cfp = ProcessExecutionCFP(
        subject="work_on_carrier_vap",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        related_order_id=uuid4(),
        preferred_tick_window=(5, 500),
        carrier_id=carrier_id,
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder = ResourceCFPResponder()
    responder.agent = agent
    return cfp, responder


def test_order_without_carrier_is_refused_for_a_further_agv(mini_factory):
    agent = _station_agent_with_carrier_process(mini_factory)
    cfp, responder = _work_request(agent, None)
    assert responder.eval_cfp_fn(cfp) is False


def test_bound_carrier_of_the_order_is_a_provided_further_resource(mini_factory):
    agent = _station_agent_with_carrier_process(mini_factory)
    cfp, responder = _work_request(agent, mini_factory.agv.identification)
    assert responder.eval_cfp_fn(cfp) is True
