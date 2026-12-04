# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the characterisation test of ``pipeline_runner.store_results`` (T-0131).

It pins the behaviour before the save dialog changes: the pipeline result is
written as Static State Model to ``models/state/<name>.xlsx``.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_pipeline_runner_store.py
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner
from ofact_ui.modules.shared import current_state_model

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "generated_model.xlsx"
)


@pytest.fixture(scope="module")
def state_model():
    return deserialize_state_model(
        source_file_path=_T_SHIRT_XLSX, deserialization_required=True
    )


@pytest.fixture
def runner(monkeypatch, tmp_path, state_model):
    monkeypatch.setattr(
        pipeline_runner, "_executor", SimpleNamespace(state_model=state_model)
    )
    monkeypatch.setattr(pipeline_runner, "_project_path", tmp_path)
    return pipeline_runner


def test_store_writes_static_state_model_xlsx(runner, tmp_path):
    result = runner.store_results("pipeline_result")
    target = tmp_path / "models" / "state" / "pipeline_result.xlsx"
    assert result["status"] == "done"
    assert Path(result["target"]) == target
    assert Path(result["project_path"]) == tmp_path
    assert target.is_file()


def test_store_writes_no_dynamic_state_model(runner, tmp_path):
    runner.store_results("pipeline_result")
    assert not (tmp_path / "data").exists()


def test_stored_static_state_model_keeps_processes(runner, tmp_path, state_model):
    runner.store_results("pipeline_result")
    reloaded = deserialize_state_model(
        source_file_path=tmp_path / "models" / "state" / "pipeline_result.xlsx",
        deserialization_required=True,
    )
    assert {p.name for p in reloaded.get_all_processes()} == {
        p.name for p in state_model.get_all_processes()
    }


def test_store_without_executor_is_an_error(monkeypatch):
    monkeypatch.setattr(pipeline_runner, "_executor", None)
    result = pipeline_runner.store_results()
    assert result["status"] == "error"
    assert "not initialized" in result["msg"]


def test_store_without_state_model_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline_runner, "_executor", SimpleNamespace(state_model=None))
    monkeypatch.setattr(pipeline_runner, "_project_path", tmp_path)
    result = pipeline_runner.store_results()
    assert result["status"] == "error"
    assert "run the pipeline first" in result["msg"]


def test_store_dynamic_writes_dynamic_state_model_pkl(runner, tmp_path):
    result = runner.store_results("pipeline_result", static=False, dynamic=True)
    target = tmp_path / "data" / "pipeline_result.pkl"
    assert result["status"] == "done"
    assert result["targets"] == [str(target)]
    assert target.is_file()
    assert not (tmp_path / "models").exists()


def test_stored_dynamic_state_model_keeps_processes(runner, tmp_path, state_model):
    runner.store_results("pipeline_result", static=False, dynamic=True)
    reloaded = deserialize_state_model(
        source_file_path=tmp_path / "data" / "pipeline_result.pkl",
        persistence_format="pkl",
        dynamics=True,
    )
    assert {p.name for p in reloaded.get_all_processes()} == {
        p.name for p in state_model.get_all_processes()
    }


def test_store_both_writes_static_then_dynamic(runner, tmp_path):
    result = runner.store_results("pipeline_result", static=True, dynamic=True)
    assert result["targets"] == [
        str(tmp_path / "models" / "state" / "pipeline_result.xlsx"),
        str(tmp_path / "data" / "pipeline_result.pkl"),
    ]


def test_store_nothing_selected_is_an_error(runner, tmp_path):
    result = runner.store_results("pipeline_result", static=False, dynamic=False)
    assert result["status"] == "error"
    assert not any(tmp_path.iterdir())


def test_publish_current_makes_the_pipeline_result_current(runner, state_model):
    current_state_model.clear()
    ref = runner.publish_current(None)
    assert current_state_model.get_current(ref) is state_model
    assert not current_state_model.describe(ref).saved


def test_publish_current_twice_keeps_the_ref(runner):
    current_state_model.clear()
    ref = runner.publish_current(None)
    assert runner.publish_current(ref) is None


def test_publish_current_without_result_does_nothing(monkeypatch):
    monkeypatch.setattr(pipeline_runner, "_executor", None)
    assert pipeline_runner.publish_current(None) is None


def test_data_gap_warnings_name_missing_process_time_models(state_model):
    process = next(iter(state_model.get_all_processes()))
    controller = process.lead_time_controller
    process._lead_time_controller = None
    try:
        warnings = pipeline_runner.data_gap_warnings(state_model)
    finally:
        process._lead_time_controller = controller
    assert any("Process Time Model" in warning for warning in warnings)
