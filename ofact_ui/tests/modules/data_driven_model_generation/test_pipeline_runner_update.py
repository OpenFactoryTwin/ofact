# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the Model Update mode of ``pipeline_runner`` (T-0309).

The runner integrates the t_shirt event data into a copy of the Static State Model
``generated_model.xlsx``; saving overwrites the copy and writes the Dynamic State
Model to ``data/<name>.pkl``.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_pipeline_runner_update.py
"""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import pytest
import yaml

from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_DATA_FILES = ("executions.xlsx", "orders.xlsx", "resource_layout.xlsx")
_STEPS = (
    "Adapter",
    "RawPreprocessing",
    "Standardization",
    "Preprocessing",
    "Aggregation",
    "SubtypeReview",
    "StateModelUpdate",
    "StateModelRefinement",
)


def _project(tmp_path: Path) -> tuple[Path, Path, Path]:
    generation = tmp_path / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    for name in _DATA_FILES:
        shutil.copy(_T_SHIRT / "data" / name, tmp_path / "data" / name)
    shutil.copy(
        _T_SHIRT / "models/generation/subtype_review/subtype_overrides.yml",
        generation / "subtype_review" / "subtype_overrides.yml",
    )
    spec = yaml.safe_load(
        (_T_SHIRT / "models/generation/pipeline_spec.yaml").read_text()
    )
    spec["general"].pop("Availability Review", None)
    spec["general"].pop("Process Time Model Review", None)
    spec_path = generation / "pipeline_spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    state_model_path = tmp_path / "models" / "state" / "generated_model.xlsx"
    state_model_path.parent.mkdir(parents=True)
    # frozen copy: Model Generation runs in the UI overwrite models/state (T-0329)
    shutil.copy(_T_SHIRT / "test_data/generated_model.xlsx", state_model_path)
    return tmp_path, spec_path, state_model_path


@pytest.fixture
def runner(monkeypatch):
    for name in ("_executor", "_project_path", "_config_path", "_update_target"):
        monkeypatch.setattr(pipeline_runner, name, None)
    return pipeline_runner


def test_model_update_needs_a_state_model(runner, tmp_path):
    project, spec_path, _ = _project(tmp_path)

    result = runner.init(str(spec_path), str(project), "DATA_INTEGRATION")

    assert result.startswith("error:")


def test_model_update_integrates_the_executions_into_the_state_model(runner, tmp_path):
    project, spec_path, state_model_path = _project(tmp_path)
    runner.init(str(spec_path), str(project), "DATA_INTEGRATION", str(state_model_path))

    results = [runner.run_step(step) for step in _STEPS]

    assert [r["status"] for r in results if r["status"] == "error"] == []
    assert Counter(
        process_execution.event_type.name
        for process_execution in runner._executor.state_model.get_process_executions_list()
    ) == {"PLAN": 180, "ACTUAL": 180}


def test_saving_the_update_overwrites_the_state_model_and_adds_a_pkl(runner, tmp_path):
    project, spec_path, state_model_path = _project(tmp_path)
    runner.init(str(spec_path), str(project), "DATA_INTEGRATION", str(state_model_path))
    for step in _STEPS:
        runner.run_step(step)
    before = state_model_path.stat().st_mtime_ns

    result = runner.store_update_results()

    dynamic_path = project / "data" / "generated_model.pkl"
    assert result["status"] == "done", result["msg"]
    assert result["targets"] == [str(state_model_path), str(dynamic_path)]
    assert state_model_path.stat().st_mtime_ns > before
    reloaded = deserialize_state_model(
        source_file_path=dynamic_path, persistence_format="pkl", dynamics=True
    )
    assert len(reloaded.get_process_executions_list()) == 360


def test_model_generation_has_no_update_to_save(runner, tmp_path):
    project, spec_path, _ = _project(tmp_path)
    runner.init(str(spec_path), str(project))

    assert runner.store_update_results()["status"] == "error"
