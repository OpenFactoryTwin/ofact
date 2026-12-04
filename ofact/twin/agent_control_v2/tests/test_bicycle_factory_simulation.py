# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that the v2 simulation of the bicycle factory runs (T-0147, T-0149).

The bicycle model keeps ``ValueAddedProcess.successors`` inconsistent with the
predecessors (79 links). The Priority Chart derives the successors from the
predecessors and the StateModel WorkOrder decides the sequence (ADR 0030), so
no Order deadlocks; before, an OrderAgent behaviour raised a deadlock, never
waited at the clock again and the simulation stood still.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_bicycle_factory_simulation.py
"""

import subprocess
import sys
from pathlib import Path

import pytest

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.twin.agent_control_v2.services.work_order_resolver import (
    WorkOrderResolver,
)
from ofact.twin.repository_services.deserialization.order_types import OrderType

_BICYCLE = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "bicycle_world"
    / "scenarios"
    / "current"
    / "models"
    / "state"
    / "bicycle_factory.xlsx"
)

_GENERATED_ORDERS = {
    "order_generation_from_excel": False,
    "customer_generation_from_excel": True,
    "customer_amount": 2,
    "order_amount": 3,
    "order_type": OrderType.PRODUCT_CONFIGURATOR,
}

# runs in its own process: a stalled run must not leave a clock behind in pytest
_STALL_PROBE = """
import dataclasses, random, sys, threading, time
from datetime import timedelta
import numpy as np
from ofact.planning_services.model_generation.persistence import deserialize_state_model
from ofact.twin.agent_control_v2.config.default_scenario import derive_scenario_config
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioEnd
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType

random.seed(42)
np.random.seed(42)
state_model = deserialize_state_model(
    sys.argv[1], persistence_format="xlsx", deserialization_required=True,
    state_model_generation_settings={
        "order_generation_from_excel": False, "customer_generation_from_excel": True,
        "customer_amount": 2, "order_amount": 3,
        "order_type": OrderType.PRODUCT_CONFIGURATOR,
    },
)
config = derive_scenario_config(state_model, "bicycle", "../state/bicycle_factory.xlsx")
config = dataclasses.replace(config, scenario=dataclasses.replace(
    config.scenario, end=ScenarioEnd(time_limit=timedelta(hours=4))))
simulation = ScenarioSimulation(config, state_model)
done = threading.Event()
threading.Thread(target=lambda: (simulation.run(), done.set()), daemon=True).start()
last, still = None, 0
while not done.wait(5):
    clock = simulation.clock
    tick = clock.current_tick if clock is not None else None
    still = still + 5 if tick == last else 0
    last = tick
    if still >= 20:
        busy = sorted(clock._clients - set(clock._waiting))
        print(f"STALLED at tick {tick}; not waiting: {busy}")
        sys.exit(3)
print("FINISHED")
"""


@pytest.fixture(scope="module")
def bicycle():
    return deserialize_state_model(
        _BICYCLE,
        persistence_format="xlsx",
        state_model_generation_settings=_GENERATED_ORDERS,
        deserialization_required=True,
    )


def test_priority_chart_names_every_predecessor_as_successor(bicycle):
    resolver = WorkOrderResolver(bicycle)
    missing = []
    for order in bicycle.get_orders():
        vaps = resolver.resolve(order).vaps
        missing += [
            (vaps[p].name, node.name)
            for node in vaps.values()
            for p in node.predecessors
            if node.id not in vaps[p].successors
        ]
    assert missing == []


def test_bicycle_baseline_does_not_stall():
    probe = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", _STALL_PROBE, str(_BICYCLE)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert "FINISHED" in probe.stdout, probe.stdout[-500:]
