# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the scenario end of a v2 run (T-0125).

``all_orders_finished`` ends the run once nothing is left to release or
execute, with the periodic and with the event OPA trigger; the run reports the
last simulated tick. ``OrderPoolAgent.notify_order_entry`` requests a new
release cycle. Uses the real ``mini_factory`` (no orders).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_scenario_simulation.py
"""

import dataclasses
import random
import threading
from pathlib import Path

import numpy as np
import yaml

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.twin.agent_control_v2.config.scenario_config import (
    FailureSettings,
    ScenarioConfig,
)
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact.twin.state_model.probabilities import SingleValueDistribution
from ofact.twin.state_model.resource_models import (
    ResourceFailureController,
    ResourceFailureModel,
)
from ofact.twin.state_model.time import RESOURCE_FAILURE_BLOCKER

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_PRINTERS = ("Screen Printer", "Direct to Garment Printer")
_REPAIR_SECONDS = 300

_SCENARIO = """
version: 1
scenario:
  name: mini_t0125
  state_model: mini.xlsx
  start: 2025-07-04T07:00:00
  end: {all_orders_finished: true}
release:
  criterion: {type: IMMEDIATE}
agents:
  resource_agents:
    - name: printer_agent_t0125
      resources: [printer]
    - name: agv_agent_t0125
      resources: [agv]
"""


def _simulation(f, trigger_mode="periodic", end=None):
    for resource in (f.workstation, f.warehouse, f.agv):
        resource.external_identifications = {"static_model": [f"_{resource.name}"]}
    data = yaml.safe_load(_SCENARIO)
    data["release"]["trigger"] = {"mode": trigger_mode, "interval": 1.0}
    if end is not None:
        data["scenario"]["end"] = end
    return ScenarioSimulation(ScenarioConfig.from_dict(data), f.state_model)


def _run_with_timeout(simulation, seconds=60):
    """Run in a thread so a run that never ends fails the test instead of hanging."""
    result = {}
    thread = threading.Thread(
        target=lambda: result.setdefault("run", simulation.run()), daemon=True
    )
    thread.start()
    thread.join(seconds)
    return result.get("run")


def test_all_orders_finished_ends_with_the_periodic_trigger(mini_factory):
    assert _run_with_timeout(_simulation(mini_factory, "periodic")) is not None


def test_all_orders_finished_ends_with_the_event_trigger(mini_factory):
    assert _run_with_timeout(_simulation(mini_factory, "event")) is not None


def test_run_reports_the_last_simulated_tick(mini_factory):
    run = _run_with_timeout(_simulation(mini_factory, "periodic"))
    assert run.end_tick >= 0


def test_time_limit_run_ends_at_the_limit(mini_factory):
    run = _run_with_timeout(
        _simulation(mini_factory, "periodic", end={"time_limit": "1min"})
    )
    assert run.end_tick == 60


def test_order_entry_requests_a_release_cycle(mini_factory):
    simulation = _simulation(mini_factory).build()
    try:
        simulation.order_pool_agent.notify_order_entry()
        requested = simulation.order_pool_agent.context.release_requested
    finally:
        simulation._tear_down()
    assert requested is True


def test_build_shares_the_default_ssl_context(mini_factory):
    import ssl

    simulation = _simulation(mini_factory).build()
    try:
        shared = ssl.create_default_context() is ssl.create_default_context()
    finally:
        simulation._tear_down()
    assert shared is True


def test_run_restores_the_default_ssl_context(mini_factory):
    import ssl

    original = ssl.create_default_context
    _run_with_timeout(_simulation(mini_factory, "event"))
    assert ssl.create_default_context is original


# ---------- resource failures (ADR 0036, E-019 T-0152) ----------


def _t_shirt_run(failures=None):
    """Run t_shirt (3 Orders, seed 42) with failing printers; return the StateModel."""
    random.seed(42)
    np.random.seed(42)
    state_model = deserialize_state_model(
        _T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx",
        persistence_format="xlsx",
        state_model_generation_settings={
            "order_generation_from_excel": False,
            "customer_generation_from_excel": True,
            "customer_amount": 2,
            "order_amount": 3,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
        deserialization_required=True,
    )
    for printer in _printers(state_model):
        printer._resource_failure_controller = ResourceFailureController(
            ResourceFailureModel(
                SingleValueDistribution(120.0),
                SingleValueDistribution(float(_REPAIR_SECONDS)),
            )
        )
    config = ScenarioConfig.from_file(
        _T_SHIRT / "models" / "scenarios" / "t_shirt.yaml"
    )
    if failures is not None:
        config = dataclasses.replace(config, failures=failures)
    run = _run_with_timeout(ScenarioSimulation(config, state_model), seconds=300)
    assert run is not None
    return state_model


def _printers(state_model):
    return [r for r in state_model.get_stationary_resources() if r.name in _PRINTERS]


def _actual_seconds_on_printers(state_model):
    actuals = state_model.get_process_executions_list(
        event_type=ProcessExecutionTypes.ACTUAL
    )
    return sum(
        (pe.executed_end_time - pe.executed_start_time).total_seconds()
        for pe in actuals
        if any(r.name in _PRINTERS for r in pe.get_resources())
    )


def _failure_entries(state_model):
    return [
        row
        for printer in _printers(state_model)
        for row in printer.availability_plan.get_scheduled_time_slots()
        if row["Blocker Name"] == RESOURCE_FAILURE_BLOCKER
    ]


def test_disabled_failures_leave_the_run_unchanged():
    default = _t_shirt_run()
    disabled = _t_shirt_run(FailureSettings(enabled=False, seed=7))

    assert _failure_entries(disabled) == []
    assert len(disabled.get_process_executions_list()) == len(
        default.get_process_executions_list()
    )
    assert _actual_seconds_on_printers(disabled) == _actual_seconds_on_printers(default)


def test_failures_pause_the_printers_and_enter_their_availability_plans():
    without = _t_shirt_run()
    with_failures = _t_shirt_run(FailureSettings(enabled=True, seed=7))
    entries = _failure_entries(with_failures)

    assert entries
    assert all(row["Duration"] == _REPAIR_SECONDS for row in entries)
    assert len(with_failures.get_process_executions_list()) == len(
        without.get_process_executions_list()
    )
    assert _actual_seconds_on_printers(with_failures) == (
        _actual_seconds_on_printers(without) + len(entries) * _REPAIR_SECONDS
    )
