# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the origin / destination of a single process (ADR 0032).

Origin and destination follow the process's TransitionModel and the route of
the main entity; the executing resource is only one candidate. Uses the real
``mini_factory`` resources.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_process_locations.py
"""

from ofact.twin.agent_control_v2.services.execution_planning import (
    single_process_locations,
)
from ofact.twin.state_model import process_models as pm
from ofact.twin.state_model import processes as pr


def _process(origins, destinations):
    t_shirt = origins[0].entity_type if origins else destinations[0].entity_type
    return pr.ValueAddedProcess(
        "located_vap",
        lead_time_controller=pr.ProcessTimeController(
            pm.SimpleSingleValueDistributedProcessTimeModel(60)
        ),
        transition_controller=pr.TransitionController(
            pm.TransitionModel(list(origins), list(destinations))
        ),
        quality_controller=pr.QualityController(
            pm.SimpleBernoulliDistributedQualityModel()
        ),
        transformation_controller=pr.TransformationController(
            pm.TransformationModel([])
        ),
        resource_controller=pr.ResourceController(
            pm.ResourceModel([pm.ResourceGroup([t_shirt], [t_shirt])])
        ),
        feature=None,
        predecessors=[],
        successors=[],
    )


def _shirt(f):
    return sorted(f.shirts, key=lambda s: s.identification)[0]


def test_station_process_stays_at_its_station(mini_factory):
    f = mini_factory
    process = _process([f.workstation], [f.workstation])
    assert single_process_locations(process, f.workstation) == (
        f.workstation,
        f.workstation,
    )


def test_loading_starts_where_the_main_entity_is(mini_factory):
    f = mini_factory
    process = _process([f.warehouse], [f.agv])
    assert single_process_locations(process, f.agv, main_entity=_shirt(f)) == (
        f.warehouse,
        f.agv,
    )


def test_unloading_ends_at_the_only_possible_destination(mini_factory):
    f = mini_factory
    process = _process([f.agv], [f.warehouse])
    assert single_process_locations(process, f.agv) == (f.agv, f.warehouse)


def test_request_origin_wins_when_the_transition_model_allows_it(mini_factory):
    f = mini_factory
    process = _process([f.warehouse, f.workstation], [f.workstation])
    assert single_process_locations(process, f.workstation, origin=f.warehouse) == (
        f.warehouse,
        f.workstation,
    )


def test_no_compatible_origin_gives_no_locations(mini_factory):
    f = mini_factory
    process = _process([f.warehouse, f.workstation], [f.agv])
    assert single_process_locations(process, f.agv) is None


# ---------- the OrderAgent names the origin it knows (ADR 0032 rule 2) ----------


def _known_origin(f, process, main_entity, record_location=None):
    from types import SimpleNamespace

    from ofact.twin.agent_control_v2.behaviours.order import _vap_origin_id
    from ofact.twin.agent_control_v2.services.stock_provider import StockProvider

    f.state_model.processes.setdefault(pr.ValueAddedProcess, []).append(process)
    StockProvider(f.state_model).activate()
    try:
        record = SimpleNamespace(main_part_location_id=record_location)
        return _vap_origin_id(record, process.name, main_entity.identification)
    finally:
        StockProvider.deactivate()


def test_order_agent_names_the_main_entity_location_as_origin(mini_factory):
    f = mini_factory
    process = _process([f.warehouse], [f.agv])
    assert _known_origin(f, process, _shirt(f)) == f.warehouse.identification


def test_order_agent_names_no_origin_the_transition_model_does_not_allow(
    mini_factory,
):
    f = mini_factory
    process = _process([f.workstation], [f.workstation])
    assert _known_origin(f, process, _shirt(f)) is None


# ---------- ADR 0034: carrier binding along the VAP chain ----------


def _vap(name, origins, destinations, group_types):
    process = _process(origins, destinations)
    process.name = name
    process.resource_controller = pr.ResourceController(
        pm.ResourceModel([pm.ResourceGroup(list(group_types), [group_types[0]])])
    )
    return process


def _chain(f, middle_types):
    """load (warehouse -> agv), work (at the workstation), unload (agv -> warehouse)."""
    from ofact.twin.agent_control_v2.agent_context.order import OrderProgress
    from ofact.twin.agent_control_v2.utils.messaging_models import (
        PriorityChart,
        ValueAddedProcessNode,
    )

    agv_type, ws_type = f.agv.entity_type, f.workstation.entity_type
    processes = [
        _vap("load_vap", [f.warehouse], [f.agv], [agv_type]),
        _vap("work_vap", [f.workstation], [f.workstation], [ws_type, *middle_types]),
        _vap("unload_vap", [f.agv], [f.warehouse], [agv_type]),
    ]
    f.state_model.processes.setdefault(pr.ValueAddedProcess, []).extend(processes)
    chart = PriorityChart(
        product_configuration_id="carrier_chain",
        vaps={
            1: ValueAddedProcessNode(id=1, name="load_vap", successors=[2]),
            2: ValueAddedProcessNode(
                id=2, name="work_vap", predecessors=[1], successors=[3]
            ),
            3: ValueAddedProcessNode(id=3, name="unload_vap", predecessors=[2]),
        },
    )
    progress = OrderProgress(owner_agent_id="order_agent")
    from uuid import uuid4

    order_id = uuid4()
    progress.add_record(order_id=order_id, priority_chart=chart, current_tick=0)
    return progress.get_record(order_id)


def _binds(f, record, vap_name):
    from ofact.twin.agent_control_v2.behaviours.order import _binds_carrier
    from ofact.twin.agent_control_v2.services.stock_provider import StockProvider

    StockProvider(f.state_model).activate()
    try:
        return _binds_carrier(record, vap_name)
    finally:
        StockProvider.deactivate()


def test_carrier_needed_throughout_the_chain_is_bound(mini_factory):
    f = mini_factory
    record = _chain(f, [f.agv.entity_type])
    assert _binds(f, record, "load_vap") is True


def test_carrier_with_a_gap_in_the_chain_is_not_bound(mini_factory):
    f = mini_factory
    record = _chain(f, [])
    assert _binds(f, record, "load_vap") is False


def test_vap_not_ending_on_a_carrier_binds_nothing(mini_factory):
    f = mini_factory
    record = _chain(f, [f.agv.entity_type])
    assert _binds(f, record, "work_vap") is False
