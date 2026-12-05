# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the AGV's transport chain (T-0105).

The chain pick up -> transport -> drop off is derived from the transition models
of the real ``mini_factory`` processes and booked by the AGV ResourceAgent as one
unit.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_transport_chain.py
"""

from datetime import timedelta
from itertools import count
from uuid import uuid4

import ofact.twin.state_model.entities as ent
from ofact.env.simulation.v2.tests.conftest import _main_entity_nodes, _process
from ofact.twin.agent_control_v2.agent_context.resource import TimeWindow
from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.behaviours.resource import ResourceCFPResponder
from ofact.twin.agent_control_v2.config.agent_config import ResourceAgentConfig
from ofact.twin.agent_control_v2.services.process_organisation import (
    RefuseReason,
    derive_process_capabilities,
)
from ofact.twin.agent_control_v2.utils.messaging_models import ProcessExecutionCFP
from ofact.twin.agent_control_v2.utils.transport_chain import derive_transport_chain

_ids = count()
ALLOCATION = ResourceAgentConfig().allocation_mode


def _agv_capabilities(f, processes=None):
    return derive_process_capabilities(
        [f.agv],
        processes or f.state_model.get_all_processes(),
        timedelta(seconds=1),
        ALLOCATION,
    )


# ---------- derive_transport_chain ----------


def test_chain_from_warehouse_to_station_is_pick_up_transport_drop_off(mini_factory):
    f = mini_factory
    capabilities = _agv_capabilities(f)
    chain = derive_transport_chain(
        capabilities.values(),
        capabilities["transport_p"],
        f.warehouse,
        f.workstation,
        [f.agv],
    )
    assert ([s.process.name for s in chain.steps], chain.duration_ticks) == (
        ["pick_up_at_warehouse_p", "transport_p", "drop_off_at_printer_p"],
        50,
    )


def test_chain_without_modelled_resource_assignments_is_the_transport_only(
    mini_factory,
):
    f = mini_factory
    capabilities = _agv_capabilities(f, [f.transport_process])
    chain = derive_transport_chain(
        capabilities.values(),
        capabilities["transport_p"],
        f.warehouse,
        f.workstation,
        [f.agv],
    )
    assert [s.process.name for s in chain.steps] == ["transport_p"]


def test_transport_not_connecting_origin_and_destination_gives_no_chain(mini_factory):
    f = mini_factory
    capabilities = _agv_capabilities(f)
    chain = derive_transport_chain(
        capabilities.values(),
        capabilities["transport_p"],
        f.workstation,
        f.warehouse,
        [f.agv],
    )
    assert chain is None


def test_chain_from_station_to_station(mini_factory):
    f = mini_factory
    agv_type, t_shirt = f.agv.entity_type, f.t_shirt
    embroidery = ent.WorkStation("embroidery", f.workstation.entity_type)
    processes = [
        _process(
            "pick_up_at_printer_p",
            5,
            _main_entity_nodes(t_shirt),
            [f.workstation],
            [f.agv],
            agv_type,
        ),
        _process(
            "printer_to_embroidery_p",
            20,
            _main_entity_nodes(t_shirt),
            [f.workstation],
            [embroidery],
            agv_type,
        ),
        _process(
            "drop_off_at_embroidery_p",
            5,
            _main_entity_nodes(t_shirt),
            [f.agv],
            [embroidery],
            agv_type,
        ),
    ]
    capabilities = _agv_capabilities(f, processes)
    chain = derive_transport_chain(
        capabilities.values(),
        capabilities["printer_to_embroidery_p"],
        f.workstation,
        embroidery,
        [f.agv],
    )
    assert ([s.process.name for s in chain.steps], chain.duration_ticks) == (
        ["pick_up_at_printer_p", "printer_to_embroidery_p", "drop_off_at_embroidery_p"],
        30,
    )


# ---------- AGV ResourceAgent books the chain as one unit ----------


def _agv_agent(f):
    return ResourceAgent(
        f"agv_agent_t0105_{next(_ids)}",
        resources=[f.agv],
        processes=f.state_model.get_all_processes(),
        state_model=f.state_model,
    )


def _transport_request(f, agent, window):
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    cfp = ProcessExecutionCFP(
        subject="transport_p",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        preferred_tick_window=window,
        main_part_id=shirt.identification,
        origin_id=f.warehouse.identification,
        destination_id=f.workstation.identification,
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder = ResourceCFPResponder()
    responder.agent = agent
    return cfp, responder


def test_agv_offers_one_window_for_the_whole_chain(mini_factory):
    agent = _agv_agent(mini_factory)
    cfp, responder = _transport_request(mini_factory, agent, (1, 500))
    responder.eval_cfp_fn(cfp)
    window = agent.offer_windows[str(cfp.cfp_id)]
    steps = [s.process.name for s in agent.transport_chains[str(cfp.cfp_id)].steps]
    assert ((window.start, window.duration), len(steps)) == ((1, 50), 3)


def test_agv_refuses_when_the_whole_chain_does_not_fit(mini_factory):
    agent = _agv_agent(mini_factory)
    agent.local_schedule.book_time_window("other", TimeWindow(start=41, end=1000))
    cfp, responder = _transport_request(
        mini_factory, agent, (1, 40)
    )  # transport alone: 30
    result = responder.eval_cfp_fn(cfp)
    assert (result, agent.refusals[str(cfp.cfp_id)]) == (False, RefuseReason.NO_SLOT)


# ---------- carrier (ADR 0022, E-017 T-0118) ----------


def _access_process(f):
    """Empty move of the AGV from the printer to the warehouse (main entity: the AGV)."""
    return _process(
        "access_to_warehouse_p",
        20,
        _main_entity_nodes(f.agv.entity_type),
        [f.workstation],
        [f.warehouse],
        f.agv.entity_type,
    )


def _chain(f, processes=None, **options):
    capabilities = _agv_capabilities(f, processes)
    return derive_transport_chain(
        capabilities.values(),
        capabilities["transport_p"],
        f.warehouse,
        f.workstation,
        [f.agv],
        **options,
    )


def test_part_on_the_carrier_needs_no_pick_up(mini_factory):
    chain = _chain(mini_factory, part_on_carrier=True)
    assert chain.kinds == ("transport", "drop_off")


def test_keep_on_carrier_has_no_drop_off(mini_factory):
    chain = _chain(mini_factory, keep_on_carrier=True)
    assert chain.kinds == ("pick_up", "transport")


def test_carrier_elsewhere_gets_an_access_step_first(mini_factory):
    f = mini_factory
    processes = [*f.state_model.get_all_processes(), _access_process(f)]
    chain = _chain(f, processes, carrier_location=f.workstation)
    assert ([s.process.name for s in chain.steps], chain.kinds[0]) == (
        [
            "access_to_warehouse_p",
            "pick_up_at_warehouse_p",
            "transport_p",
            "drop_off_at_printer_p",
        ],
        "access",
    )


def test_carrier_at_the_origin_needs_no_access(mini_factory):
    f = mini_factory
    processes = [*f.state_model.get_all_processes(), _access_process(f)]
    chain = _chain(f, processes, carrier_location=f.warehouse)
    assert "access" not in chain.kinds


def _carrier_request(f, agent, **fields):
    cfp, responder = _transport_request(f, agent, (1, 500))
    cfp = cfp.model_copy(update=fields)
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    return cfp, responder


def test_request_for_another_carrier_is_refused(mini_factory):
    agent = _agv_agent(mini_factory)
    cfp, responder = _carrier_request(mini_factory, agent, carrier_id=-42)
    assert (responder.eval_cfp_fn(cfp), agent.refusals[str(cfp.cfp_id)]) == (
        False,
        RefuseReason.NOT_CAPABLE,
    )


def test_offer_with_keep_on_carrier_names_the_carrier(mini_factory):
    agent = _agv_agent(mini_factory)
    cfp, responder = _carrier_request(mini_factory, agent, keep_on_carrier=True)
    responder.eval_cfp_fn(cfp)
    assert (
        responder.build_proposal_fn(cfp).carrier_id == mini_factory.agv.identification
    )


def test_carrier_location_comes_from_the_positions(mini_factory):
    f = mini_factory
    f.workstation.position = (10, 0)
    f.agv.position = (10, 0)  # standing at the printer
    assert _agv_agent(f).carrier_location() is f.workstation


def test_carrier_location_after_a_booked_chain_is_its_destination(mini_factory):
    f = mini_factory
    agent = _agv_agent(f)
    cfp, responder = _transport_request(f, agent, (1, 500))
    responder.eval_cfp_fn(cfp)
    responder.build_proposal_fn(cfp)
    assert agent.carrier_location() is f.workstation


def test_access_step_is_an_empty_move_from_the_carrier_location(mini_factory):
    from datetime import datetime

    from ofact.twin.agent_control_v2.agent_context.resource import (
        ScheduledProcessExecution,
    )
    from ofact.twin.agent_control_v2.services.execution_planning import (
        build_plan_process_executions,
    )
    from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
    from ofact.twin.change_handler.change_handler_v2 import (
        ChangeHandlerSimulationV2,
    )

    f = mini_factory
    processes = [*f.state_model.get_all_processes(), _access_process(f)]
    chain = _chain(f, processes, carrier_location=f.workstation)
    capabilities = _agv_capabilities(f, processes)
    clock = SimulationClock(datetime(2025, 7, 4, 7))
    booking = ScheduledProcessExecution(
        id=uuid4(), cfp_id="c", plan_start=0, plan_end=chain.duration_ticks
    )
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    plan_pes = build_plan_process_executions(
        capabilities["transport_p"],
        chain,
        booking,
        main_part=shirt,
        origin=f.warehouse,
        destination=f.workstation,
        time=_agv_agent(f).time_provider,
        carrier_location=f.workstation,
    )
    access = plan_pes[0]
    ChangeHandlerSimulationV2(f.state_model, clock).submit(access)  # consistency check
    assert (access.origin, access.destination, access.parts_involved) == (
        f.workstation,
        f.warehouse,
        [],
    )


def test_pick_up_must_handle_the_part_type(mini_factory):

    f = mini_factory
    ink_loading = _process(
        "ink_pick_up_p",
        5,
        _main_entity_nodes(f.ink),
        [f.warehouse],
        [f.agv],
        f.agv.entity_type,
    )
    processes = [ink_loading, *f.state_model.get_all_processes()]
    chain = _chain(f, processes, part_type=f.t_shirt)
    assert chain.steps[0].process.name == "pick_up_at_warehouse_p"


# ---------- approach drive before a pick up at a station (T-0330) ----------


def _pick_up_request(f, carrier_at):
    f.workstation.position = (10, 0)
    f.agv.position = carrier_at
    agent = ResourceAgent(
        f"agv_agent_t0330_{next(_ids)}",
        resources=[f.agv],
        processes=[*f.state_model.get_all_processes(), _access_process(f)],
        state_model=f.state_model,
    )
    cfp, responder = _transport_request(f, agent, (1, 500))
    cfp = cfp.model_copy(
        update={
            "subject": "pick_up_at_warehouse_p",
            "origin_id": None,
            "destination_id": None,
        }
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder.eval_cfp_fn(cfp)
    return agent, cfp


def test_pick_up_with_the_carrier_elsewhere_books_the_access_first(mini_factory):
    agent, cfp = _pick_up_request(mini_factory, carrier_at=(10, 0))
    chain = agent.transport_chains[str(cfp.cfp_id)]
    assert ([s.process.name for s in chain.steps], chain.kinds) == (
        ["access_to_warehouse_p", "pick_up_at_warehouse_p"],
        ("access", "pick_up"),
    )


def test_pick_up_with_an_unknown_carrier_location_stays_a_single_process(
    mini_factory,
):
    agent, cfp = _pick_up_request(mini_factory, carrier_at=(99, 99))
    assert str(cfp.cfp_id) not in agent.transport_chains


def test_after_the_access_and_pick_up_the_carrier_is_at_the_station(mini_factory):
    agent, cfp = _pick_up_request(mini_factory, carrier_at=(10, 0))
    assert agent.chain_locations[str(cfp.cfp_id)] == (
        mini_factory.workstation,
        mini_factory.warehouse,
    )


def test_a_process_without_part_demand_is_an_empty_move(mini_factory):
    from dataclasses import replace

    from ofact.twin.agent_control_v2.utils.transport_chain import find_access

    f = mini_factory
    access = _agv_capabilities(f, [_access_process(f)])["access_to_warehouse_p"]
    generated = replace(access, part_demand=())
    assert find_access([generated], f.workstation, f.warehouse, [f.agv]) is generated


def test_carrier_on_two_stations_is_at_the_one_its_drive_starts_from(mini_factory):
    f = mini_factory
    f.workstation.position = f.warehouse.position = f.agv.position = (10, 0)
    agent = ResourceAgent(
        f"agv_agent_t0330_{next(_ids)}",
        resources=[f.agv],
        processes=[_access_process(f)],
        state_model=f.state_model,
    )
    assert agent.carrier_location() is f.workstation
