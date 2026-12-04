# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the save / current StateModel callbacks (T-0131).

The callbacks are called as pure functions; the pipeline executor is a
lightweight stub holding a plain object as StateModel stand-in where the
StateModel content does not matter.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_execution_store_callbacks.py
"""

from types import SimpleNamespace

import dash
import pytest

from ofact_ui.modules.data_driven_model_generation.callbacks import (
    execution_callbacks as callbacks,
)
from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner
from ofact_ui.modules.shared import current_state_model

_DONE = {"StateModelRefinement": "done"}


@pytest.fixture(autouse=True)
def _empty_registry():
    current_state_model.clear()
    yield
    current_state_model.clear()


@pytest.fixture
def pipeline_result(monkeypatch):
    model = SimpleNamespace(
        get_all_processes=lambda: [],
        get_stationary_resources=lambda: [],
        get_process_executions_list=lambda: [],
    )
    monkeypatch.setattr(
        pipeline_runner, "_executor", SimpleNamespace(state_model=model)
    )
    return model


def test_store_click_without_selected_model_does_not_save(monkeypatch):
    launched = []
    monkeypatch.setattr(callbacks, "_launch_store", lambda *a, **k: launched.append(a))
    message, poll_disabled = callbacks.on_store_click(1, "result", [])
    assert launched == []
    assert poll_disabled is True
    assert "Select at least one model" in str(message)


def test_store_click_passes_the_selected_models(monkeypatch):
    launched = []
    monkeypatch.setattr(
        callbacks, "_launch_store", lambda name, **flags: launched.append((name, flags))
    )
    callbacks.on_store_click(1, "result.xlsx", ["dynamic"])
    assert launched == [("result", {"static": False, "dynamic": True})]


def test_publish_waits_for_the_finished_pipeline(pipeline_result):
    with pytest.raises(dash.exceptions.PreventUpdate):
        callbacks.publish_pipeline_result({"StateModelRefinement": "running"}, None)


def test_publish_makes_the_pipeline_result_current(pipeline_result):
    ref, gaps = callbacks.publish_pipeline_result(_DONE, None)
    assert current_state_model.get_current(ref) is pipeline_result
    assert gaps == []


def test_publish_does_not_repeat_for_the_current_result(pipeline_result):
    ref, _ = callbacks.publish_pipeline_result(_DONE, None)
    with pytest.raises(dash.exceptions.PreventUpdate):
        callbacks.publish_pipeline_result(_DONE, ref)


def test_success_message_names_static_and_dynamic_model(tmp_path):
    message = callbacks._store_success_message(
        {
            "targets": [
                str(tmp_path / "models" / "state" / "r.xlsx"),
                str(tmp_path / "data" / "r.pkl"),
            ],
            "project_path": str(tmp_path),
        }
    )
    text = str(message)
    assert "Static State Model saved in" in text
    assert "Dynamic State Model saved in" in text
