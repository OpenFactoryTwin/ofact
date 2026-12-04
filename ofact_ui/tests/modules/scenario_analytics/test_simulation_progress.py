# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the live progress of a v2 Simulation in its column banner (T-0208).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_simulation_progress.py
"""

import shutil
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.analytics.callbacks import progress
from ofact_ui.modules.analytics.callbacks.runtime import SIMULATION_PROGRESS
from ofact_ui.modules.analytics.callbacks.simulation import run_v2_simulation
from ofact_ui.modules.scenario_analytics.layouts.builder import LayoutBuilder

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_START = datetime(2025, 7, 4, 7)


@pytest.fixture
def running():
    state_model = deserialize_state_model(
        source_file_path=_T_SHIRT / "models/state/t_shirt_factory.xlsx",
        deserialization_required=True,
    )
    clock = SimulationClock(_START, timedelta(seconds=1))
    simulation = SimpleNamespace(clock=clock, state_model=state_model)
    progress.track("sa-s8", simulation, end_time=_START + timedelta(hours=8), now=0.0)
    yield simulation
    progress.untrack("sa-s8")


def _ids(component) -> set:
    found = {getattr(component, "id", None)}
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, str):
            found |= _ids(child)
    return found


def test_text_shows_simulated_time_finished_orders_and_wall_clock(running):
    running.clock.current_tick = 2 * 3600 + 42 * 60
    orders = running.state_model.get_orders()
    orders[0].delivery_date_actual = _START + timedelta(hours=1)
    assert progress.progress_text("sa-s8", now=47.0) == (
        f"simulated 09:42 of 15:00 · 1/{len(orders)} Orders finished · 47 s"
    )


def test_a_standing_simulated_time_is_reported(running):
    progress.progress_text("sa-s8", now=10.0)
    text = progress.progress_text("sa-s8", now=45.0)
    assert text.endswith("no progress for 45 s")


def test_an_advancing_simulated_time_is_no_stall(running):
    progress.progress_text("sa-s8", now=10.0)
    running.clock.current_tick = 600
    assert "no progress" not in progress.progress_text("sa-s8", now=45.0)


def test_no_running_simulation_gives_no_text():
    assert progress.progress_text("sa-s99") == ""


def test_run_registers_nothing_after_its_end(tmp_path):
    for sub in ("models/state", "models/scenarios", "models/agents"):
        (tmp_path / sub).mkdir(parents=True)
    shutil.copy(
        _T_SHIRT / "models/state/t_shirt_factory.xlsx",
        tmp_path / "models/state/t_shirt_factory.xlsx",
    )
    shutil.copy(
        _T_SHIRT / "models/scenarios/t_shirt.yaml", tmp_path / "models/scenarios"
    )
    for name in ("t_shirt_agents_v2.yaml",):
        shutil.copy(_T_SHIRT / "models/agents" / name, tmp_path / "models/agents")
    run_v2_simulation(
        {
            "prefix": "sa-s7",
            "agents_file": "t_shirt.yaml",
            "factory_file": "t_shirt_factory",
            "order_amount": 2,
            "start_datetime": "2025-07-04T07:00",
            "hours": 1,
            "mode": "simulation",
        },
        tmp_path,
    )
    assert "sa-s7" not in SIMULATION_PROGRESS


def test_layout_has_the_progress_interval_and_the_banner_text():
    built = LayoutBuilder({}, None, standalone=False)
    assert progress.PROGRESS_INTERVAL_ID in _ids(built.build())
    assert "x-running-time" in _ids(built._create_running_banner("x"))


def test_a_simulation_not_built_yet_is_reported_as_preparing():
    simulation = SimpleNamespace(clock=None, state_model=None)
    progress.track("sa-s6", simulation, end_time=None, now=0.0)
    try:
        assert progress.progress_text("sa-s6", now=12.0) == (
            "preparing the simulation · 12 s"
        )
    finally:
        progress.untrack("sa-s6")
