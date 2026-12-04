# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for replaying the current StateModel (T-0132, T-0178).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_replay_current_model.py
"""

import shutil
from pathlib import Path

import pytest

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact_ui.modules.analytics.callbacks.physical_model import replay_event_type
from ofact_ui.modules.analytics.callbacks.simulation import load_replay_state_model
from ofact_ui.modules.scenario_management.callbacks.files import (
    state_model_options_with_current,
)
from ofact_ui.modules.shared import current_state_model

_T_SHIRT = (Path(__file__).resolve().parents[4] / "projects") / "t_shirt"
_RESULT_PKL = _T_SHIRT / "results" / "t_shirt_factory.pkl"
_STATIC_XLSX = _T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx"
# Data-driven generated (Model Generation pipeline): PLAN ProcessExecutions only
_PLAN_ONLY_PKL = _T_SHIRT / "data" / "generated_model.pkl"
_CURRENT = current_state_model.CURRENT_MODEL_OPTION


@pytest.fixture(scope="module")
def executed_model():
    return deserialize_state_model(_RESULT_PKL, dynamics=True)


@pytest.fixture(autouse=True)
def _empty_registry():
    current_state_model.clear()
    yield
    current_state_model.clear()


def _params(factory_file, current_ref=None):
    return {"mode": "replay", "factory_file": factory_file, "current_ref": current_ref}


def test_replay_of_the_current_model_needs_no_file(executed_model, tmp_path):
    ref = current_state_model.set_current(executed_model, "pipeline")
    state_model, error = load_replay_state_model(
        _params(_CURRENT, ref), tmp_path, deserialize_state_model
    )
    assert error is None
    assert state_model is executed_model


def test_replay_of_a_replaced_current_model_is_refused(executed_model, tmp_path):
    ref = current_state_model.set_current(executed_model, "first")
    current_state_model.set_current(object(), "second")
    state_model, error = load_replay_state_model(
        _params(_CURRENT, ref), tmp_path, deserialize_state_model
    )
    assert state_model is None
    assert "select it again" in error


def test_replay_from_a_saved_file_still_works(tmp_path):
    (tmp_path / "data").mkdir()
    shutil.copy(_RESULT_PKL, tmp_path / "data" / "result.pkl")
    state_model, error = load_replay_state_model(
        _params("result"), tmp_path, deserialize_state_model
    )
    assert error is None
    assert state_model.get_process_executions_list()


def test_replay_of_a_missing_file_names_the_file(tmp_path):
    state_model, error = load_replay_state_model(
        _params("missing"), tmp_path, deserialize_state_model
    )
    assert state_model is None
    assert error == "Model file not found: missing.pkl"


@pytest.fixture(scope="module")
def static_model():
    return deserialize_state_model(
        _STATIC_XLSX, persistence_format="xlsx", deserialization_required=True
    )


@pytest.fixture(scope="module")
def plan_only_model():
    return deserialize_state_model(_PLAN_ONLY_PKL, dynamics=True)


def test_replay_of_a_model_without_process_executions_is_refused(
    static_model, tmp_path
):
    ref = current_state_model.set_current(static_model, "static")
    state_model, error = load_replay_state_model(
        _params(_CURRENT, ref), tmp_path, deserialize_state_model
    )
    assert state_model is None
    assert "no ProcessExecutions" in error


def test_replay_of_a_plan_only_model_is_accepted(plan_only_model, tmp_path):
    ref = current_state_model.set_current(plan_only_model, "pipeline")
    state_model, error = load_replay_state_model(
        _params(_CURRENT, ref), tmp_path, deserialize_state_model
    )
    assert error is None
    assert state_model is plan_only_model


def test_replay_prefers_executed_process_executions(executed_model):
    assert replay_event_type(executed_model) is ProcessExecutionTypes.ACTUAL


def test_replay_falls_back_to_planned_process_executions(plan_only_model):
    assert replay_event_type(plan_only_model) is ProcessExecutionTypes.PLAN


def test_no_replay_event_type_without_process_executions(static_model):
    assert replay_event_type(static_model) is None


def test_options_without_current_model_are_the_files():
    files = [{"label": "result", "value": "result"}]
    assert state_model_options_with_current(files) == files


def test_options_lead_with_the_unsaved_current_model():
    current_state_model.set_current(object(), "t_shirt (pipeline)")
    options = state_model_options_with_current([{"label": "result", "value": "result"}])
    assert options[0] == {
        "label": "● Current model: t_shirt (pipeline) (unsaved)",
        "value": _CURRENT,
    }
    assert options[1]["value"] == "result"
