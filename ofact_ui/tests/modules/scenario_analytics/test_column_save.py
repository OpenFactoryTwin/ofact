# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for "Save scenario" of a column (T-0290 step 1c).

A scenario is its State Model, its Agent Model and its simulation
configuration: a save writes a new State Model only for a changed column
model, a new Agent Model only for changed agents, and one scenario file.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_column_save.py
"""

import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import dash
import pytest
import yaml

from ofact_ui.modules.analytics.callbacks import simulation
from ofact_ui.modules.manual_model_generation.resource_duplication import (
    agents_with_duplications,
    variant_name,
)
from ofact_ui.modules.scenario_analytics.layouts import resource_duplication
from ofact_ui.modules.shared.context import Ctx

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_PFX = "sa-test-save"
_LABEL = "S1"


@pytest.fixture(autouse=True)
def _clean_column():
    yield
    resource_duplication._COLUMN_MODELS.pop(_PFX, None)
    resource_duplication._ADAPTED.discard(_PFX)


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    for folder in ("state", "agents"):
        (root / "models" / folder).mkdir(parents=True)
    shutil.copy(
        _T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx",
        root / "models" / "state" / "t_shirt_factory.xlsx",
    )
    shutil.copy(
        _T_SHIRT / "models" / "agents" / "t_shirt_v2.yaml",
        root / "models" / "agents" / "t_shirt_v2.yaml",
    )
    # the save reads which input triggered it; a button click here
    monkeypatch.setattr(
        simulation, "dash_ctx", SimpleNamespace(triggered_id=f"{_PFX}-sc-save")
    )
    return root


def _save(
    project: Path,
    factory_file: str,
    agents_file: str = "t_shirt_v2.yaml",
    availability_plan: str | None = None,
):
    app = dash.Dash("test-column-save", suppress_callback_exceptions=True)
    ctx = Ctx(
        app=app,
        config={},
        logger=logging.getLogger("test"),
        project_root=Path("."),
        projects_base=project.parent,
        engine=None,
        prefixes=[_PFX],
    )
    simulation._register_save_scenario(ctx, _PFX)
    save = next(
        entry["callback"].__wrapped__
        for key, entry in app.callback_map.items()
        if f"{_PFX}-sc-messages.children" in key
    )
    return save(
        1,
        None,
        ["column"],
        factory_file,
        agents_file,
        "2025-07-04T07:00",
        "time_limit",
        2,
        "h",
        "state_model",
        None,
        [],
        0,
        availability_plan,
        None,
        [],
        [],
        None,
        None,
        {"created": {_PFX: {"mode": "simulation", "label": _LABEL}}},
        {"path_segments": [project.name], "simulation_enabled": True},
        None,
        {},
        None,
    )


def _changed_column(project: Path):
    model = resource_duplication._load(
        project / "models" / "state" / "t_shirt_factory.xlsx", None, _PFX
    )
    resource_duplication.mark_adapted(_PFX)
    return model


def _files(project: Path, folder: str) -> set[str]:
    return {path.name for path in (project / "models" / folder).iterdir()}


def test_the_variant_name_does_not_grow_per_save():
    assert variant_name("base", "S1") == "base_S1"
    assert variant_name("base_S1", "S1") == "base_S1"


def test_an_unchanged_column_writes_only_its_scenario_file(project):
    _save(project, "t_shirt_factory")

    assert _files(project, "scenarios") == {f"{_LABEL}.yaml"}
    assert _files(project, "state") == {"t_shirt_factory.xlsx"}
    assert _files(project, "agents") == {"t_shirt_v2.yaml"}


def test_a_changed_column_model_becomes_a_new_state_model(project):
    _changed_column(project)

    _save(project, "t_shirt_factory")
    scenario = yaml.safe_load(
        (project / "models" / "scenarios" / f"{_LABEL}.yaml").read_text()
    )

    assert _files(project, "scenarios") == {f"{_LABEL}.yaml"}
    assert _files(project, "state") == {
        "t_shirt_factory.xlsx",
        f"t_shirt_factory_{_LABEL}.xlsx",
    }
    assert (
        scenario["scenario"]["state_model"] == f"../state/t_shirt_factory_{_LABEL}.xlsx"
    )
    assert scenario["scenario"]["agent_model"] == "../agents/t_shirt_v2.yaml"


def test_saving_an_opened_scenario_again_keeps_its_state_model_name(project):
    _changed_column(project)
    _save(project, "t_shirt_factory")

    _save(project, f"t_shirt_factory_{_LABEL}")

    assert _files(project, "state") == {
        "t_shirt_factory.xlsx",
        f"t_shirt_factory_{_LABEL}.xlsx",
    }


def test_a_copy_of_a_held_resource_joins_the_agent_pool():
    content = yaml.safe_load(
        (_T_SHIRT / "models" / "agents" / "t_shirt_v2.yaml").read_text()
    )
    agents = content.get("agents") or content
    agent = agents["resource_agents"][0]
    source = agent["resources"][0]

    extended = agents_with_duplications(content, [(source, f"{source} copy")])
    pools = {a["name"]: a["resources"] for a in extended["resource_agents"]}

    assert f"{source} copy" in pools[agent["name"]]


def test_a_copy_of_a_resource_without_agent_changes_no_pool():
    content = yaml.safe_load(
        (_T_SHIRT / "models" / "agents" / "t_shirt_v2.yaml").read_text()
    )

    assert agents_with_duplications(content, [("no such resource", "copy")]) is None


def test_the_scenario_references_its_availability_plan(project):
    (project / "models" / "state" / "resource").mkdir()
    shutil.copy(
        _T_SHIRT / "models" / "state" / "resource" / "schedule_s1.xlsx",
        project / "models" / "state" / "resource" / "schedule_s1.xlsx",
    )

    _save(project, "t_shirt_factory", availability_plan="schedule_s1.xlsx")
    scenario = yaml.safe_load(
        (project / "models" / "scenarios" / f"{_LABEL}.yaml").read_text()
    )

    assert scenario["scenario"]["availability_plan"] == (
        "../state/resource/schedule_s1.xlsx"
    )
    assert _files(project, "state") == {"t_shirt_factory.xlsx", "resource"}
