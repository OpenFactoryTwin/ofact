# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the "Export OCEL" button of a scenario column (ADR 0042, T-0198).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_export_ocel.py
"""

from datetime import datetime
from pathlib import Path

import pytest

from ofact_ui.modules.analytics.callbacks.physical_model import export_ocel
from ofact_ui.modules.analytics.callbacks.runtime import STATE_MODELS
from ofact_ui.modules.scenario_analytics.layouts.builder import LayoutBuilder

_T_SHIRT = (Path(__file__).resolve().parents[4] / "projects") / "t_shirt"
_NOW = datetime(2026, 11, 22, 17, 30, 0)


@pytest.fixture(scope="module")
def models():
    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )

    return {
        "plan_only": deserialize_state_model(
            _T_SHIRT / "data" / "generated_model.pkl", dynamics=True
        ),
        "executed": deserialize_state_model(
            _T_SHIRT / "results" / "t_shirt_factory.pkl", dynamics=True
        ),
    }


@pytest.fixture
def column():
    yield "sa-s7"
    STATE_MODELS.pop("sa-s7", None)


def _ids(component) -> set:
    found = {getattr(component, "id", None)}
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, str):
            found |= _ids(child)
    return found


def test_launcher_has_the_export_button_and_its_status():
    builder = LayoutBuilder({}, None, standalone=False)
    ids = set().union(*(_ids(c) for c in builder._create_physical_model_launcher("x")))
    assert {"x-export-ocel-btn", "x-export-ocel-status"} <= ids


def test_export_writes_both_files_into_the_project(models, column, tmp_path):
    STATE_MODELS[column] = models["executed"]
    alert = export_ocel(column, tmp_path, {"mode": "simulation"}, now=_NOW)
    target = tmp_path / "data" / "ocel" / "s7_simulation_20261122-173000"
    assert alert.color == "success"
    assert (target / "orders.xlsx").is_file()
    assert (target / "executions.xlsx").is_file()


def test_export_of_a_plan_only_model_says_so(models, column, tmp_path):
    STATE_MODELS[column] = models["plan_only"]
    alert = export_ocel(column, tmp_path, {"mode": "replay"}, now=_NOW)
    assert alert.color == "success" and "planned ProcessExecutions" in alert.children


def test_export_without_run_writes_nothing(column, tmp_path):
    alert = export_ocel(column, tmp_path, {"mode": "simulation"}, now=_NOW)
    assert alert.color == "warning"
    assert not (tmp_path / "data").exists()


def test_export_never_overwrites(models, column, tmp_path):
    STATE_MODELS[column] = models["executed"]
    export_ocel(column, tmp_path, {"mode": "simulation"}, now=_NOW)
    alert = export_ocel(column, tmp_path, {"mode": "simulation"}, now=_NOW)
    assert alert.color == "danger"
