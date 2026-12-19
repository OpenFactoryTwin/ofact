# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of processes on a carrier (ADR 0022, E-017 T-0121).

Station agents recognise processes that need a carrier and ask for the part on
it; the carrier agent plans a process whose main resource is the carrier.
Uses the real ``agv_carrier_factory`` and ``mini_factory``.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_process_on_carrier.py
"""

from datetime import timedelta
from itertools import count
from uuid import uuid4

from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.behaviours.resource import ResourceCFPResponder
from ofact.twin.agent_control_v2.config.agent_config import ResourceAgentConfig
from ofact.twin.agent_control_v2.services.process_organisation import (
    derive_process_capabilities,
)
from ofact.twin.agent_control_v2.utils.messaging_models import (
    EntityRequestCFP,
    ProcessExecutionCFP,
)

_ids = count()


def _capabilities(f, resource):
    return derive_process_capabilities(
        [resource],
        f.state_model.get_all_processes(),
        timedelta(seconds=1),
        ResourceAgentConfig().allocation_mode,
    )


def _agent(f, resource):
    return ResourceAgent(
        f"agent_t0121_{next(_ids)}",
        resources=[resource],
        processes=f.state_model.get_all_processes(),
        state_model=f.state_model,
    )


def test_process_with_the_agv_as_support_needs_a_carrier(agv_carrier_factory):
    f = agv_carrier_factory
    capability = _capabilities(f, f.workstation)["print_on_agv_p"]
    assert capability.carrier_type is f.agv.entity_type


def test_process_without_support_node_needs_no_carrier(mini_factory):
    f = mini_factory
    assert _capabilities(f, f.workstation)["print_p"].carrier_type is None


def test_station_asks_for_the_main_part_on_its_carrier(agv_carrier_factory):
    f = agv_carrier_factory
    agent = _agent(f, f.workstation)
    cfp = ProcessExecutionCFP(
        subject="print_on_agv_p",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        preferred_tick_window=(1, 5000),
        main_part_id=f.shirts[0].identification,
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder = ResourceCFPResponder()
    responder.agent = agent
    responder.eval_cfp_fn(cfp)
    child_id = agent.negotiation_progress.get_record(cfp.cfp_id).child_ids[0]
    supply = agent.negotiation_progress.get_record(child_id).cfp
    assert (type(supply), supply.items[0].keep_on_carrier) == (EntityRequestCFP, True)


def _unloading_request(f, agent, carrier_id):
    cfp = ProcessExecutionCFP(
        subject="unloading_p",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        preferred_tick_window=(1, 5000),
        main_part_id=f.shirts[0].identification,
        carrier_id=carrier_id,
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder = ResourceCFPResponder()
    responder.agent = agent
    return cfp, responder


def test_unloading_on_the_carrier_moves_it_to_the_warehouse_first(
    agv_carrier_factory,
):
    f = agv_carrier_factory  # the AGV waits at the printer
    agent = _agent(f, f.agv)
    cfp, responder = _unloading_request(f, agent, f.agv.identification)
    result = responder.eval_cfp_fn(cfp)
    chain = agent.transport_chains[str(cfp.cfp_id)]
    assert (result, [s.process.name for s in chain.steps], chain.kinds) == (
        True,
        ["move_p", "unloading_p"],
        ("transport", "process"),
    )


def test_unloading_needs_no_supply_of_the_part_on_the_own_carrier(
    agv_carrier_factory,
):
    f = agv_carrier_factory  # the shirt is still in the warehouse stock
    agent = _agent(f, f.agv)
    cfp, responder = _unloading_request(f, agent, f.agv.identification)
    responder.eval_cfp_fn(cfp)
    assert str(cfp.cfp_id) not in agent.supply_branches


def _box_move_request(f, agent):
    cfp = ProcessExecutionCFP(
        subject="move_box_p",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        preferred_tick_window=(1, 5000),
        main_part_id=f.shirts[0].identification,
        origin_id=f.warehouse.identification,
        destination_id=f.workstation.identification,
        keep_on_carrier=True,
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder = ResourceCFPResponder()
    responder.agent = agent
    return cfp, responder


def test_pre_planned_transporter_of_another_agent_is_refused(box_carrier_factory):
    from ofact.twin.agent_control_v2.services.process_organisation import (
        RefuseReason,
    )

    f = box_carrier_factory
    agent = _agent(f, f.box)  # default: further resources pre-planned
    cfp, responder = _box_move_request(f, agent)
    assert (responder.eval_cfp_fn(cfp), agent.refusals[str(cfp.cfp_id)]) == (
        False,
        RefuseReason.NOT_CAPABLE,
    )


def test_dispatched_transporter_is_left_to_the_simulation_execution(
    box_carrier_factory,
):
    from ofact.twin.agent_control_v2.config.agent_config import (
        AllocationMode,
        EntityGroup,
    )

    f = box_carrier_factory
    config = ResourceAgentConfig(
        allocation_mode={
            **ResourceAgentConfig().allocation_mode,
            EntityGroup.FURTHER_RESOURCES: AllocationMode.DISPATCHED,
        }
    )
    agent = ResourceAgent(
        f"box_agent_t0124_{next(_ids)}",
        config=config,
        resources=[f.box],
        processes=f.state_model.get_all_processes(),
        state_model=f.state_model,
    )
    cfp, responder = _box_move_request(f, agent)
    assert responder.eval_cfp_fn(cfp) is True
