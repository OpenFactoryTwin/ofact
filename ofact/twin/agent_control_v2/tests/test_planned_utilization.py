# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the Planned Utilization service (ADR 0037, T-0159).

Uses real ``ProcessExecution`` objects of the ``mini_factory`` processes.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_planned_utilization.py
"""

from datetime import datetime, timedelta

import numpy as np
import pytest

import ofact.twin.state_model.processes as pr
from ofact.twin.agent_control_v2.services.planned_utilization import (
    PlannedUtilization,
    capable_resources,
    planned_utilization,
)
from ofact.twin.state_model.time import AvailabilityPlan

NOW = datetime(2025, 7, 4, 8, 0)
HOUR = timedelta(hours=1)


def _plan(
    f, resource, start_min, end_min, event_type=pr.ProcessExecution.EventTypes.PLAN
):
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    process = f.print_process
    main_node = process.transformation_controller.get_root_nodes()[0]
    return pr.ProcessExecution(
        event_type,
        process,
        executed_start_time=NOW + timedelta(minutes=start_min),
        executed_end_time=NOW + timedelta(minutes=end_min),
        parts_involved=[(shirt, main_node)],
        resources_used=[(resource,)],
        main_resource=resource,
        origin=resource,
        destination=resource,
    )


def _add(f, *plans):
    for plan in plans:
        f.state_model.add_process_execution(plan)


def _at(minutes):
    return np.datetime64(NOW + timedelta(minutes=minutes), "ns")


def _fail(resource, start_min, end_min):
    """Enter an occurred failure; the mini_factory resources have no plan yet."""
    if resource.availability_plan is None:
        resource.availability_plan = AvailabilityPlan(name=f"{resource.name} plan")
    resource.availability_plan.block_failure_period(_at(start_min), _at(end_min))


def test_no_plans_give_no_utilization(mini_factory):
    assert planned_utilization(mini_factory.state_model, NOW, NOW + HOUR) == {}


def test_plan_covering_half_the_window_gives_one_half(mini_factory):
    f = mini_factory
    _add(f, _plan(f, f.workstation, 0, 30))

    utilization = planned_utilization(f.state_model, NOW, NOW + HOUR)

    assert utilization[f.workstation] == pytest.approx(0.5)


def test_plan_reaching_beyond_the_window_counts_its_part_inside(mini_factory):
    f = mini_factory
    _add(f, _plan(f, f.workstation, -30, 15))

    utilization = planned_utilization(f.state_model, NOW, NOW + HOUR)

    assert utilization[f.workstation] == pytest.approx(0.25)


def test_overlapping_plans_count_once(mini_factory):
    f = mini_factory
    _add(f, _plan(f, f.workstation, 0, 30), _plan(f, f.workstation, 15, 45))

    utilization = planned_utilization(f.state_model, NOW, NOW + HOUR)

    assert utilization[f.workstation] == pytest.approx(0.75)


def test_executed_plan_is_not_counted(mini_factory):
    f = mini_factory
    plan = _plan(f, f.workstation, 0, 30)
    plan.connected_process_execution = _plan(
        f, f.workstation, 0, 30, pr.ProcessExecution.EventTypes.ACTUAL
    )
    _add(f, plan)

    assert f.workstation not in planned_utilization(f.state_model, NOW, NOW + HOUR)


def test_failure_entry_counts_once_with_an_overlapping_plan(mini_factory):
    f = mini_factory
    _add(f, _plan(f, f.workstation, 0, 30))
    _fail(f.workstation, 20, 40)

    utilization = planned_utilization(f.state_model, NOW, NOW + HOUR)

    assert utilization[f.workstation] == pytest.approx(40 / 60)


def test_failure_entry_alone_counts(mini_factory):
    f = mini_factory
    _fail(f.agv, 0, 6)

    utilization = planned_utilization(f.state_model, NOW, NOW + HOUR)

    assert utilization[f.agv] == pytest.approx(0.1)


def test_capable_resources_of_the_print_process(mini_factory):
    f = mini_factory

    assert f.workstation in capable_resources(f.state_model, f.print_process)


def test_process_utilization_is_the_minimum_over_its_capable_resources(mini_factory):
    f = mini_factory
    _add(f, _plan(f, f.workstation, 0, 30))
    service = PlannedUtilization(f.state_model)

    value = service.of_process(f.print_process, NOW, HOUR)

    capable = capable_resources(f.state_model, f.print_process)
    expected = min(0.5 if r is f.workstation else 0.0 for r in capable)
    assert value == pytest.approx(expected)


def test_utilization_is_computed_once_per_point_in_time(mini_factory):
    f = mini_factory
    service = PlannedUtilization(f.state_model)
    service.of_process(f.print_process, NOW, HOUR)
    _add(f, _plan(f, f.workstation, 0, 60))

    same_tick = service.of_process(f.print_process, NOW, HOUR)
    next_tick = service.of_process(f.print_process, NOW + timedelta(seconds=1), HOUR)

    assert same_tick == pytest.approx(0.0)
    assert next_tick == pytest.approx(3599 / 3600)


def test_least_utilized_order_requests_the_less_loaded_process_first(mini_factory):
    from types import SimpleNamespace

    from ofact.twin.agent_control_v2.behaviours.order import _vap_order
    from ofact.twin.agent_control_v2.config.agent_config import (
        OrderAgentConfig,
        VapSelectionRule,
    )
    from ofact.twin.agent_control_v2.services.stock_provider import StockProvider

    f = mini_factory
    _add(f, _plan(f, f.workstation, 0, 60))
    StockProvider(f.state_model).activate()
    PlannedUtilization(f.state_model).activate()
    agent = SimpleNamespace(time_provider=SimpleNamespace(get_datetime=lambda _: NOW))
    candidates = [
        SimpleNamespace(vap_name=f.print_process.name),
        SimpleNamespace(vap_name=f.transport_process.name),
    ]
    try:
        config = OrderAgentConfig(vap_selection_rule=VapSelectionRule.LEAST_UTILIZED)
        ordered = _vap_order(agent, config, 0)(candidates)
    finally:
        StockProvider.deactivate()
        PlannedUtilization.deactivate()

    assert [c.vap_name for c in ordered] == [
        f.transport_process.name,
        f.print_process.name,
    ]


def test_id_rule_keeps_the_existing_order(mini_factory):
    from ofact.twin.agent_control_v2.behaviours.order import _vap_order
    from ofact.twin.agent_control_v2.config.agent_config import OrderAgentConfig

    assert _vap_order(None, OrderAgentConfig(), 0) is None


# ---------- synthetic proof: two parallel VAPs, one loaded station (E-019 T-0161) ----------


def _first_request(f, rule):
    """The VAP an Order with parallel print / transport requests first (parallelism 1)."""
    from types import SimpleNamespace
    from uuid import uuid4

    from ofact.twin.agent_control_v2.agent_context.order import OrderKind, OrderProgress
    from ofact.twin.agent_control_v2.behaviours.order import _vap_order
    from ofact.twin.agent_control_v2.config.agent_config import OrderAgentConfig
    from ofact.twin.agent_control_v2.services.stock_provider import StockProvider
    from ofact.twin.agent_control_v2.utils.messaging_models import (
        PriorityChart,
        ValueAddedProcessNode,
    )

    chart = PriorityChart(
        product_configuration_id="synthetic",
        vaps={
            1: ValueAddedProcessNode(id=1, name=f.print_process.name),
            2: ValueAddedProcessNode(id=2, name=f.transport_process.name),
        },
    )
    progress, order_id = OrderProgress("oa"), uuid4()
    progress.add_record(
        order_id,
        chart,
        current_tick=0,
        kind=OrderKind.CUSTOMER,
        requester_id="opa@x",
        request_id=uuid4(),
    )
    agent = SimpleNamespace(time_provider=SimpleNamespace(get_datetime=lambda _: NOW))
    StockProvider(f.state_model).activate()
    PlannedUtilization(f.state_model).activate()
    try:
        candidates = progress.get_possible_vaps(
            order_id,
            limit=1,
            order_candidates=_vap_order(
                agent, OrderAgentConfig(vap_selection_rule=rule), 0
            ),
        )
    finally:
        StockProvider.deactivate()
        PlannedUtilization.deactivate()
    return [candidate.vap_name for candidate in candidates]


@pytest.mark.parametrize(
    "rule, first",
    [("id", "print"), ("least_utilized", "transport")],
)
def test_order_requests_the_vap_of_the_free_station_first_only_with_least_utilized(
    mini_factory, rule, first
):
    from ofact.twin.agent_control_v2.config.agent_config import VapSelectionRule

    f = mini_factory
    _add(f, _plan(f, f.workstation, 0, 60))  # the printer is fully planned

    requested = _first_request(f, VapSelectionRule(rule))

    expected = f.print_process if first == "print" else f.transport_process
    assert requested == [expected.name]
