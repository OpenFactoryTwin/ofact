# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the project selection state builder.

It exercises ``_build_project_state`` (scenario_management) as a pure
function: how the shared project selection resolves into
``path_segments`` and the ``simulation_enabled`` readiness flag.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_management/test_project_state.py
"""

from pathlib import Path
import logging

from ofact_ui.modules.scenario_management.callbacks.project import (
    _build_project_state,
)


def _ctx(tmp_path: Path, project: str, with_scenarios: bool, complete: bool):
    """A minimal Ctx stand-in over a temp projects base."""
    project_dir = tmp_path / project
    project_dir.mkdir(parents=True)
    if with_scenarios:
        scenario_dir = project_dir / "scenarios" / "s1"
        scenario_dir.mkdir(parents=True)
        target = scenario_dir
    else:
        target = project_dir
    if complete:
        (target / "main.py").write_text("", encoding="utf-8")
        for folder in ("models/state/resource", "models/state/order"):
            Path(target, *folder.split("/")).mkdir(parents=True)
    return type(
        "Ctx",
        (),
        {
            "projects_base": tmp_path,
            "config": {
                "project_structure": {
                    "required_files": ["main.py"],
                    "required_folders": [
                        "models/state",
                        "models/state/resource",
                    ],
                }
            },
            "logger": logging.getLogger("test-project-state"),
        },
    )()


def test_scenario_project_resolves_segments_and_readiness(tmp_path):
    """A project with scenarios selects the first scenario and its readiness."""
    ctx = _ctx(tmp_path, "acme", with_scenarios=True, complete=True)
    state = _build_project_state(ctx, "acme/scenarios/s1")
    assert state["path_segments"] == ["acme", "scenarios", "s1"]
    assert state["active_scenario"] == "s1"
    assert state["simulation_enabled"] is True
    assert state["missing_items"] == []


def test_scenario_project_with_incomplete_structure_stays_disabled(tmp_path):
    """Missing required files keep the scenario not runnable."""
    ctx = _ctx(tmp_path, "acme", with_scenarios=True, complete=False)
    state = _build_project_state(ctx, "acme/scenarios/s1")
    assert state["simulation_enabled"] is False
    assert state["missing_items"]


def test_scenario_less_project_falls_back_to_root_structure(tmp_path):
    """A project without scenarios/ is judged on its own root structure.

    Replay reads models from the project root (``<project>/data/``), so
    readiness follows the root structure instead of a blanket
    "no scenarios" block.
    """
    ctx = _ctx(tmp_path, "acme", with_scenarios=False, complete=True)
    state = _build_project_state(ctx, "acme")
    assert state["path_segments"] == ["acme"]
    assert state["active_scenario"] is None
    assert state["simulation_enabled"] is True
    assert state["missing_items"] == []


def test_scenario_less_project_root_structure_still_decides(tmp_path):
    """An incomplete scenario-less root keeps the project not runnable."""
    ctx = _ctx(tmp_path, "acme", with_scenarios=False, complete=False)
    state = _build_project_state(ctx, "acme")
    assert state["simulation_enabled"] is False
    assert state["missing_items"]
