# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the Model Update mode of the pipeline panel (T-0309).

Mode switch and State Model selection, the status shown per mode (the creation
or the update node greyed out), the prerequisite of the refinement and the
save path. The callbacks are called as pure functions.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_model_update_mode_ui.py
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from ofact_ui.modules.data_driven_model_generation.callbacks import (
    execution_callbacks as callbacks,
)
from ofact_ui.modules.data_driven_model_generation.ui.panels import pipeline_panel
from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner


def _find_by_id(component, component_id):
    if getattr(component, "id", None) == component_id:
        return component
    children = getattr(component, "children", None)
    if children is None:
        return None
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        found = _find_by_id(child, component_id)
        if found is not None:
            return found
    return None


@pytest.fixture
def run_status(monkeypatch):
    def _set(status, update_target=None):
        monkeypatch.setattr(
            pipeline_runner, "_executor", SimpleNamespace(status=dict(status))
        )
        monkeypatch.setattr(pipeline_runner, "_update_target", update_target)

    return _set


def test_the_mode_switch_starts_with_model_generation():
    controls = pipeline_panel._mode_controls()
    switch = _find_by_id(controls[0], "mg-pipeline-mode")

    assert switch.value == "MODEL_GENERATION"
    assert [option["value"] for option in switch.options] == [
        "MODEL_GENERATION",
        "DATA_INTEGRATION",
    ]


def test_the_state_model_selection_is_hidden_in_model_generation():
    options, style, value = callbacks.show_update_state_models("MODEL_GENERATION", None)

    assert (options, style, value) == ([], {"display": "none"}, None)


def test_the_selection_lists_the_static_state_models_of_the_project(tmp_path):
    state = tmp_path / "models" / "state"
    state.mkdir(parents=True)
    for name in ("b_model.xlsx", "a_model.xlsx", "run.pkl"):
        (state / name).write_bytes(b"")

    options, style, _ = callbacks.show_update_state_models(
        "DATA_INTEGRATION", str(tmp_path)
    )

    assert [option["label"] for option in options] == ["a_model.xlsx", "b_model.xlsx"]
    assert style["display"] == "flex"


def test_model_update_without_state_model_is_not_ready():
    exec_state, message, poll_disabled, ready = callbacks.init_pipeline_on_load(
        None, "spec.yaml", "DATA_INTEGRATION", None, "/project"
    )

    assert (exec_state, poll_disabled, ready) == ({}, True, False)


def test_model_generation_greys_out_the_update_node(run_status):
    run_status({"StateModelCreation": "done"})

    status = pipeline_runner.get_status()

    assert status["StateModelCreation"] == "done"
    assert status["StateModelUpdate"] == "skipped"


def test_model_update_shows_the_run_on_the_update_node(run_status):
    run_status({"StateModelCreation": "done"}, update_target=Path("model.xlsx"))

    status = pipeline_runner.get_status()

    assert status["StateModelUpdate"] == "done"
    assert status["StateModelCreation"] == "skipped"


def test_the_refinement_in_model_update_needs_the_update(run_status):
    run_status({"StateModelCreation": "idle"}, update_target=Path("model.xlsx"))

    assert "StateModelUpdate" in callbacks._check_prereq("ProcessModelUpdate")


def test_saving_in_model_update_stores_the_update(monkeypatch):
    launched = []
    monkeypatch.setattr(
        callbacks, "_launch_store", lambda name, **flags: launched.append(flags)
    )

    callbacks.on_store_click(1, "ignored", ["static"], "DATA_INTEGRATION")

    assert launched == [{"update": True}]
