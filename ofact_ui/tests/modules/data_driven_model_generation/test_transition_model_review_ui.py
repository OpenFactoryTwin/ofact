# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the Transition Models section of the decisions review modal.

The section shows the proposed origins / destinations per Process (ADR 0058),
marks corrected cells, persists corrections only through the ``PipelineRun``
approve method and stays hidden while the spec does not enable the review.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_transition_model_review_ui.py
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline.run import PipelineRun
from ofact.env.data_integration.refinement_and_update.static_model_update.transition_model_review import (
    load_transition_model_overrides,
    save_review_state,
    save_transition_proposals,
)
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.data_driven_model_generation.callbacks import (
    decisions_review_callbacks as callbacks,
)
from ofact_ui.modules.data_driven_model_generation.callbacks import (
    execution_callbacks,
)
from ofact_ui.modules.data_driven_model_generation.ui.panels import (
    decisions_review_modal,
)
from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "t_shirt_factory.xlsx"
)


def _review(status="pending", overrides=None):
    return {
        "status": status,
        "reviewed_at": None,
        "proposal": {"transport": {"origins": ["a"], "destinations": ["b", "c"]}},
        "overrides": overrides or {},
        "resources": ["a", "b", "c", "d"],
    }


def test_rows_show_the_proposal():
    row = callbacks._tmr_rows(_review())[0]

    assert row["proposed_origins"] == "a"
    assert row["proposed_destinations"] == "b, c"
    assert row["destinations"] == "b, c"


def test_rows_show_a_reviewed_override():
    row = callbacks._tmr_rows(_review(overrides={"transport": {"origins": ["d"]}}))[0]

    assert row["proposed_origins"] == "a"
    assert row["origins"] == "d"


def test_a_changed_cell_is_marked_as_override():
    rows = callbacks._tmr_with_selection(
        callbacks._tmr_rows(_review()), "transport", ["d"], ["b", "c"]
    )

    marked = [style["if"]["column_id"] for style in callbacks._tmr_styles(rows)]
    assert marked == ["origins"]


def test_only_deviating_keys_become_overrides():
    rows = callbacks._tmr_with_selection(
        callbacks._tmr_rows(_review()), "transport", ["a"], ["c"]
    )

    assert callbacks._tmr_overrides_from_rows(rows) == {
        "transport": {"destinations": ["c"]}
    }


def test_reverting_to_the_proposal_removes_the_override():
    rows = callbacks._tmr_rows(_review(overrides={"transport": {"origins": ["d"]}}))
    rows = callbacks._tmr_with_selection(rows, "transport", ["a"], ["c", "b"])

    assert callbacks._tmr_overrides_from_rows(rows) == {}


def test_section_absent_when_the_spec_key_is_missing(monkeypatch):
    monkeypatch.setattr(
        pipeline_runner,
        "_executor",
        SimpleNamespace(transition_model_review_mode=None),
    )

    review = pipeline_runner.get_transition_model_review()

    assert review["status"] == "off"
    assert callbacks._tmr_payload(review)[0] == {"display": "none"}


def test_modal_opens_on_process_models_when_transition_review_pending():
    reviewed = {"status": "reviewed", "proposal": {}, "overrides": {}}

    response = callbacks._open_response(
        reviewed,
        {"status": "reviewed"},
        {"status": "reviewed"},
        from_button=False,
        transition_model_review=_review(),
    )

    assert response[1] == "process-models"


def test_transition_section_follows_the_process_time_models():
    ids = decisions_review_modal.SECTION_KEYS

    assert ids.index("ptm") < ids.index("tmr")


@pytest.fixture
def paused_run(monkeypatch, tmp_path):
    state_model = deserialize_state_model(
        source_file_path=_T_SHIRT_XLSX, deserialization_required=True
    )
    first, second, third = state_model.get_stationary_resources()[:3]
    path = tmp_path / "transition_model_overrides.yml"
    save_transition_proposals(
        path, {"transport": {"origins": [first.name], "destinations": [second.name]}}
    )
    save_review_state(path, reviewed_at=None)
    run = PipelineRun(
        SimpleNamespace(
            get_preprocessing_module=lambda: None,
            get_generation_or_integration_module=lambda: None,
        ),
        PipelineType.MODEL_GENERATION,
        transition_model_review_path=path,
        transition_model_review_mode="interactive",
    )
    run._status["ProcessModelUpdate"] = "done"
    run._state_model = state_model
    run.run_transition_model_review()
    monkeypatch.setattr(pipeline_runner, "_executor", run)
    monkeypatch.setattr(execution_callbacks, "launch_review_resume", lambda: None)
    return SimpleNamespace(path=path, third=third)


def test_approve_persists_through_the_pipeline_run(paused_run):
    rows = callbacks._tmr_rows(pipeline_runner.get_transition_model_review())
    first = rows[0]["reviewed"]["origins"]
    rows = callbacks._tmr_with_selection(
        rows, "transport", first, [paused_run.third.name]
    )

    result = callbacks.approve_transition_model_review(1, rows)

    artifact = load_transition_model_overrides(paused_run.path)
    assert result[0] == {"display": "none"}
    assert artifact["overrides"] == {
        "transport": {"destinations": [paused_run.third.name]}
    }
    assert artifact["reviewed_at"]


def test_approve_with_an_unknown_resource_keeps_the_review_pending(paused_run):
    rows = callbacks._tmr_with_selection(
        callbacks._tmr_rows(pipeline_runner.get_transition_model_review()),
        "transport",
        ["no such resource"],
        [],
    )

    callbacks.approve_transition_model_review(1, rows)

    assert pipeline_runner.get_transition_model_review()["status"] == "pending"
