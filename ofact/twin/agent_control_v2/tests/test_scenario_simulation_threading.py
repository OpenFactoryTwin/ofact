# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for ScenarioSimulation runs from a worker thread (T-0135).

ADR 0026 rule 3: the UI calls ``ScenarioSimulation(config, state_model).run()``
in its worker thread, one run after the other. Uses the t_shirt StateModel with
three generated Orders and the t_shirt v2 scenario YAML.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_scenario_simulation_threading.py
"""

import dataclasses
import random
import threading
from datetime import timedelta
from pathlib import Path

import numpy as np

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.twin.agent_control_v2.config.scenario_config import (
    ScenarioConfig,
    ScenarioEnd,
)
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"


def _simulation() -> ScenarioSimulation:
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
    config = ScenarioConfig.from_file(
        _T_SHIRT / "models" / "agents" / "t_shirt_v2.yaml"
    )
    end = ScenarioEnd(time_limit=timedelta(hours=2))
    config = dataclasses.replace(
        config, scenario=dataclasses.replace(config.scenario, end=end)
    )
    return ScenarioSimulation(config, state_model)


def _run_in_worker_thread(simulation, seconds=120):
    result = {}
    thread = threading.Thread(
        target=lambda: result.setdefault("run", simulation.run()), daemon=True
    )
    thread.start()
    thread.join(seconds)
    return result.get("run")


def _kpis_without_wall_clock(run) -> dict:
    return {k: v for k, v in run.kpis().items() if k != "wall_clock_s"}


def test_run_in_a_worker_thread_executes_process_executions():
    run = _run_in_worker_thread(_simulation())
    assert run is not None
    executed = run.state_model.get_process_executions_list(
        event_type=ProcessExecutionTypes.ACTUAL
    )
    assert executed
    assert run.kpis()["orders_finished"] == 3


def test_sequential_runs_in_one_process_are_independent():
    first = _run_in_worker_thread(_simulation())
    second = _run_in_worker_thread(_simulation())
    assert _kpis_without_wall_clock(first) == _kpis_without_wall_clock(second)
