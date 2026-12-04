# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the agent panel following the agents file (T-0278).

The agent panel of a Scenario Analytics column shows the selected agents file, and
that file is the baseline the run compares the panel against.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_management/test_panel_follows_agents_file.py
"""

import logging
from pathlib import Path

import dash
import pytest
from dash.exceptions import PreventUpdate

from ofact_ui.modules.agent_model_adaption.view import CONTROL_SECTIONS
from ofact_ui.modules.scenario_analytics import column_changes
from ofact_ui.modules.scenario_configurator import logic
from ofact_ui.modules.scenario_management.callbacks import scenarios
from ofact_ui.modules.scenario_management.callbacks.scenarios import (
    agent_panel_data,
)
from ofact_ui.modules.shared.context import Ctx
from ofact_ui.modules.shared.current_agent_model import CURRENT_AGENT_MODEL_OPTION

_PERIODIC = """\
version: 1
scenario:
  name: periodic_run
  state_model: ../state/model.xlsx
  start: 2025-07-04T07:00:00
  end: {time_limit: 10h}
release:
  trigger: {mode: periodic, interval: 1.0}
  criterion: {type: CONWIP, target_con_wip: 4}
"""

_BARE_AGENTS = """\
order_pool: {name: order_pool_agent}
resource_agents:
  - {name: printer_agent, resources: [printer]}
"""


@pytest.fixture
def project(tmp_path):
    (tmp_path / "t_shirt" / "models" / "scenarios").mkdir(parents=True)
    (tmp_path / "t_shirt" / "models" / "agents").mkdir(parents=True)
    scenarios_dir = tmp_path / "t_shirt" / "models" / "scenarios"
    (scenarios_dir / "periodic_run.yaml").write_text(_PERIODIC)
    agents_dir = tmp_path / "t_shirt" / "models" / "agents"
    (agents_dir / "bare_agents.yaml").write_text(_BARE_AGENTS)
    yield tmp_path
    scenarios._KEEP_PANEL.clear()
    scenarios._PANEL_FROM_SCENARIO.clear()


def _panel_callback(projects_base):
    app = dash.Dash("test-panel-follows", suppress_callback_exceptions=True)
    ctx = Ctx(
        app=app,
        config={},
        logger=logging.getLogger("test"),
        project_root=Path("."),
        projects_base=projects_base,
        engine=None,
    )
    scenarios._register_single_panel_follows_agents_file(ctx, "sa-s1")
    return next(
        entry["callback"].__wrapped__
        for key, entry in app.callback_map.items()
        if "sa-s1-ctl-sc-store-loaded.data" in key
    )


_SETTINGS = {"path_segments": ["t_shirt"]}


def _shown_fields(data):
    fields = [
        (path, text)
        for section in CONTROL_SECTIONS
        for path, text in logic.section_fields(data, section)
    ]
    return [{"path": path} for path, _ in fields], [text for _, text in fields]


def test_the_panel_data_is_the_selected_scenario_file(project):
    data = agent_panel_data(project / "t_shirt", "periodic_run.yaml")

    assert data["release"]["trigger"]["mode"] == "periodic"
    assert "scenario" not in data


def test_a_bare_agent_model_file_fills_the_agents_section(project):
    data = agent_panel_data(project / "t_shirt", "bare_agents.yaml")

    assert "agents" in data


def test_a_bare_agent_model_shows_the_run_defaults_and_runs_unchanged(project):
    loaded, baseline = _panel_callback(project)("bare_agents.yaml", _SETTINGS)
    ids, values = _shown_fields(loaded)

    assert loaded["profile"] == "fast"
    assert loaded["release"]["criterion"]["type"] == "CONWIP"
    assert loaded["release"]["criterion"]["target_con_wip"] == 4
    assert column_changes.changed_panel_fields(baseline, ids, values) == {}


@pytest.mark.parametrize("agents_file", [None, "", CURRENT_AGENT_MODEL_OPTION])
def test_no_file_gives_no_panel_data(project, agents_file):
    assert agent_panel_data(project / "t_shirt", agents_file) is None


def test_a_missing_file_gives_no_panel_data(project):
    assert agent_panel_data(project / "t_shirt", "missing.yaml") is None


def test_selecting_a_file_loads_panel_and_baseline(project):
    load = _panel_callback(project)

    loaded, baseline = load("periodic_run.yaml", _SETTINGS)

    assert loaded == baseline
    assert loaded["release"]["trigger"]["mode"] == "periodic"


def test_an_untouched_panel_runs_the_file_and_an_edit_reaches_the_run(project):
    loaded, baseline = _panel_callback(project)("periodic_run.yaml", _SETTINGS)
    ids, values = _shown_fields(loaded)

    assert column_changes.changed_panel_fields(baseline, ids, values) == {}

    mode = next(
        i for i, field in enumerate(ids) if field["path"] == "release.trigger.mode"
    )
    values[mode] = "event"

    assert column_changes.changed_panel_fields(baseline, ids, values) == {
        "release.trigger.mode": "event"
    }


def test_a_duplicated_column_keeps_its_copied_panel(project):
    load = _panel_callback(project)
    scenarios._KEEP_PANEL["sa-s1"] = "periodic_run.yaml"

    with pytest.raises(PreventUpdate):
        load("periodic_run.yaml", _SETTINGS)

    loaded, _ = load("periodic_run.yaml", _SETTINGS)
    assert loaded["release"]["trigger"]["mode"] == "periodic"


def test_an_opened_scenario_fills_the_panel_from_the_scenario_file(project):
    load = _panel_callback(project)
    scenarios._PANEL_FROM_SCENARIO["sa-s1"] = ("bare_agents.yaml", "periodic_run.yaml")

    loaded, baseline = load("bare_agents.yaml", _SETTINGS)

    assert loaded == baseline
    assert loaded["release"]["trigger"]["mode"] == "periodic"


def test_another_agent_model_replaces_only_the_agents_of_the_panel(project):
    load = _panel_callback(project)
    panel = {
        "release": {"trigger": {"mode": "periodic", "interval": 1.0}},
        "agents": {"order_pool": {"name": "old_pool"}, "resource_agents": []},
    }

    loaded, baseline = load("bare_agents.yaml", _SETTINGS, panel, panel)

    assert loaded["release"] == panel["release"]
    assert loaded["agents"]["order_pool"]["name"] == "order_pool_agent"
    assert baseline == loaded


def test_an_opened_scenario_shows_the_agents_of_its_agent_model(project):
    scenarios_dir = project / "t_shirt" / "models" / "scenarios"
    (scenarios_dir / "referencing.yaml").write_text(
        _PERIODIC.replace(
            "  state_model: ../state/model.xlsx\n",
            "  state_model: ../state/model.xlsx\n"
            "  agent_model: ../agents/bare_agents.yaml\n",
        )
    )

    data = agent_panel_data(project / "t_shirt", "referencing.yaml")

    assert data["agents"]["resource_agents"][0]["name"] == "printer_agent"
