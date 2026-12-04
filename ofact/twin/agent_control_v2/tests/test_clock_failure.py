# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that an error while time advances ends the run, no silent hang (T-0209).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_clock_failure.py
"""

import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest

from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
from ofact.twin.agent_control_v2.utils.time_provider import (
    InProcessTimeProvider,
    TickRequest,
)

START = datetime(2025, 7, 4, 7, 0)


class _FailingSource:
    """Event source whose execution fails, like a ProcessExecution with missing parts."""

    def next_event_tick(self):
        return 5

    def run_until(self, tick):
        raise ValueError("attributes are missing: ['parts_involved']")


@pytest.fixture(autouse=True)
def _no_active_clock():
    yield
    SimulationClock.deactivate()


def _failing_clock(*clients):
    clock = SimulationClock(START)
    for client in clients:
        clock.register(client)
    clock.add_event_source(_FailingSource())
    return clock


def test_all_waiting_clients_get_the_error():
    async def scenario():
        clock = _failing_clock("observer", "agent")
        observer = clock.wait("observer", wake_tick=100)
        agent = clock.wait("agent", wake_tick=10)
        return await asyncio.wait_for(
            asyncio.gather(observer, agent, return_exceptions=True), timeout=2
        )

    results = asyncio.run(scenario())
    assert all(isinstance(r, ValueError) for r in results)


def test_behaviours_of_an_agent_get_the_error_no_hang():
    async def scenario():
        clock = _failing_clock("observer")
        clock.activate()
        agent = SimpleNamespace(
            jid="agent@localhost", name="agent", behaviours=[object()]
        )
        provider = InProcessTimeProvider(agent)
        observer = clock.wait("observer", wake_tick=100)  # waits; agent still runs
        behaviour = provider.await_tick(TickRequest("agent@localhost", 10, []))
        results = await asyncio.wait_for(
            asyncio.gather(observer, behaviour, return_exceptions=True), timeout=2
        )
        return results

    results = asyncio.run(scenario())
    assert all(isinstance(r, ValueError) for r in results)


def test_scenario_run_ends_with_the_error_instead_of_hanging(mini_factory):
    import threading

    from ofact.twin.agent_control_v2.tests.test_scenario_simulation import (
        _simulation,
    )

    simulation = _simulation(mini_factory, end={"time_limit": "1h"}).build()
    simulation.clock.add_event_source(_FailingSource())
    outcome = {}

    def run():
        try:
            outcome["run"] = simulation.run()
        except Exception as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(60)
    assert isinstance(outcome.get("error"), ValueError), outcome


def _t_shirt_without(entity_type_name: str):
    """t_shirt (3 Orders, seed 42) whose parts of one type are all removed."""
    import random
    from pathlib import Path

    import numpy as np

    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )
    from ofact.twin.repository_services.deserialization.order_types import OrderType

    random.seed(42)
    np.random.seed(42)
    t_shirt = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
    state_model = deserialize_state_model(
        t_shirt / "models" / "state" / "t_shirt_factory.xlsx",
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
    for part in [
        p for p in state_model.get_parts() if p.entity_type.name == entity_type_name
    ]:
        if part.situated_in is not None:
            part.situated_in.remove_entity(part)
        for key in (part.entity_type, part.entity_type.super_entity_type):
            if part in state_model.parts.get(key, []):
                state_model.parts[key].remove(part)
    return state_model, t_shirt / "models" / "scenarios" / "t_shirt.yaml"


def test_orders_whose_part_never_arrives_are_deferred_and_the_run_ends():
    import threading

    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
    from ofact.twin.agent_control_v2.simulate import ScenarioSimulation

    state_model, scenario = _t_shirt_without("White Color")
    simulation = ScenarioSimulation(ScenarioConfig.from_file(scenario), state_model)
    outcome = {}
    thread = threading.Thread(
        target=lambda: outcome.setdefault("run", simulation.run()), daemon=True
    )
    thread.start()
    thread.join(240)
    run = outcome.get("run")
    assert run is not None, "the run did not end"
    kpis = run.kpis()
    assert kpis["orders_finished"] == 0 and kpis["orders_deferred"] == 3
    deferred = [w for w in run.warnings if "deferred" in w]
    assert len(deferred) == 3 and all("part_not_available" in w for w in deferred)
