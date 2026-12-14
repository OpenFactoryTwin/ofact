# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the Resource Models section of the decisions review modal.

The section shows one row per Resource Group of a Process (ADR 0058), marks
corrected processes, keeps the main resource types within their group,
persists corrections only through the ``PipelineRun`` approve method and stays
hidden while the spec does not enable the review.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_resource_model_review_ui.py
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline.run import PipelineRun
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model_review import (
    load_resource_model_overrides,
    save_resource_model_proposals,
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

_PROPOSAL = {
    "printing": [{"resources": ["printer", "worker"], "main_resources": ["printer"]}],
    "sewing": [{"resources": ["sewer"], "main_resources": ["sewer"]}],
}


def _review(status="pending", overrides=None):
    return {
        "status": status,
        "reviewed_at": None,
        "proposal": _PROPOSAL,
        "overrides": overrides or {},
        "entity_types": ["printer", "sewer", "worker"],
    }


def _row_id(rows, process):
    return next(row["id"] for row in rows if row["process"] == process)


def test_rows_show_the_proposal():
    rows = callbacks._rmr_rows(_review())

    assert [
        (row["process"], row["resources_text"], row["main_text"]) for row in rows
    ] == [
        ("printing", "printer, worker", "printer"),
        ("sewing", "sewer", "sewer"),
    ]


def test_an_edited_group_marks_its_process_as_override():
    rows = callbacks._rmr_rows(_review())
    rows = callbacks._rmr_with_selection(
        rows, _row_id(rows, "printing"), ["printer"], ["printer"]
    )

    assert callbacks._rmr_changed_processes(rows, _PROPOSAL) == ["printing"]
    assert callbacks._rmr_overrides_from_rows(rows, _PROPOSAL) == {
        "printing": [{"resources": ["printer"], "main_resources": ["printer"]}]
    }


def test_an_added_group_becomes_part_of_the_override():
    rows = callbacks._rmr_rows(_review())
    rows = callbacks._rmr_with_added_group(rows, _row_id(rows, "sewing"))
    added = [row for row in rows if row["process"] == "sewing"][1]
    rows = callbacks._rmr_with_selection(rows, added["id"], ["worker"], [])

    assert callbacks._rmr_overrides_from_rows(rows, _PROPOSAL) == {
        "sewing": [
            {"resources": ["sewer"], "main_resources": ["sewer"]},
            {"resources": ["worker"], "main_resources": []},
        ]
    }


def test_the_last_group_of_a_process_cannot_be_removed():
    rows = callbacks._rmr_rows(_review())

    assert callbacks._rmr_without_group(rows, _row_id(rows, "sewing")) == rows


def test_main_resource_types_stay_within_their_group():
    rows = callbacks._rmr_rows(_review())
    rows = callbacks._rmr_with_selection(
        rows, _row_id(rows, "printing"), ["worker"], ["printer", "worker"]
    )

    row = next(row for row in rows if row["process"] == "printing")
    assert row["main_resources"] == ["worker"]


def test_the_main_resource_choices_are_the_types_of_the_group():
    rows = callbacks._rmr_rows(_review())

    _, _, options = callbacks.select_resource_group_row(
        {"row_id": _row_id(rows, "printing")}, rows
    )

    assert [option["value"] for option in options] == ["printer", "worker"]


def test_section_absent_when_the_spec_key_is_missing(monkeypatch):
    monkeypatch.setattr(
        pipeline_runner, "_executor", SimpleNamespace(resource_model_review_mode=None)
    )

    review = pipeline_runner.get_resource_model_review()

    assert review["status"] == "off"
    assert callbacks._rmr_payload(review)[0] == {"display": "none"}


def test_modal_opens_on_process_models_when_resource_review_pending():
    response = callbacks._open_response(
        {"status": "reviewed", "proposal": {}, "overrides": {}},
        {"status": "reviewed"},
        {"status": "reviewed"},
        from_button=False,
        resource_model_review=_review(),
    )

    assert response[1] == "process-models"


def test_resource_section_follows_the_other_process_model_sections():
    tab = decisions_review_modal._process_models_tab()
    ids = [getattr(child, "id", None) for child in tab.children]

    assert ids.index("mg-tmr-section") < ids.index("mg-rmr-section")


@pytest.fixture
def paused_run(monkeypatch, tmp_path):
    state_model = deserialize_state_model(
        source_file_path=_T_SHIRT_XLSX, deserialization_required=True
    )
    entity_type = state_model.get_stationary_resources()[0].entity_type.name
    path = tmp_path / "resource_model_overrides.yml"
    proposal = {
        "printing": [{"resources": [entity_type], "main_resources": [entity_type]}]
    }
    save_resource_model_proposals(path, proposal)
    run = PipelineRun(
        SimpleNamespace(
            get_preprocessing_module=lambda: None,
            get_generation_or_integration_module=lambda: None,
        ),
        PipelineType.MODEL_GENERATION,
        resource_model_review_path=path,
        resource_model_review_mode="interactive",
    )
    run._status["ProcessModelUpdate"] = "done"
    run._state_model = state_model
    run.run_resource_model_review()
    monkeypatch.setattr(pipeline_runner, "_executor", run)
    monkeypatch.setattr(execution_callbacks, "launch_review_resume", lambda: None)
    return SimpleNamespace(path=path, proposal=proposal, entity_type=entity_type)


def test_approve_persists_through_the_pipeline_run(paused_run):
    rows = callbacks._rmr_rows(pipeline_runner.get_resource_model_review())
    rows = callbacks._rmr_with_selection(
        rows, rows[0]["id"], [paused_run.entity_type], []
    )

    result = callbacks.approve_resource_model_review(1, rows, paused_run.proposal)

    artifact = load_resource_model_overrides(paused_run.path)
    assert result[0] == {"display": "none"}
    assert artifact["overrides"] == {
        "printing": [{"resources": [paused_run.entity_type], "main_resources": []}]
    }
