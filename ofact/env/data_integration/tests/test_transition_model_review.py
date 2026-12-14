# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the transition model review (ADR 0058).

The update tests run on real Processes, Resources and ProcessExecutions of the
static t_shirt State Model: without an artifact path the derivation is
unchanged; with it the proposal is frozen and a reviewed override wins. The
review step tests drive the ``TransitionModelReview`` pause point of a
``PipelineRun`` on such a proposal (ADR 0041 / 0048 mechanics).

Usage example:
    pytest -q ofact/env/data_integration/tests/test_transition_model_review.py
"""

from pathlib import Path

import pytest

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline import _transition_model_review_mode
from ofact.env.data_integration.pipeline.run import PipelineRun
from ofact.env.data_integration.refinement_and_update.static_model_update.transition_model import (
    TransitionModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.transition_model_review import (
    load_transition_model_overrides,
    save_review_state,
    save_transition_proposals,
)
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact.twin.state_model.processes import ProcessExecution

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "t_shirt_factory.xlsx"
)


@pytest.fixture(scope="module")
def state_model():
    return deserialize_state_model(
        source_file_path=_T_SHIRT_XLSX, deserialization_required=True
    )


def _process_executions(state_model, transitions):
    """Planned ProcessExecutions of the first Process for (origin, destination) pairs."""
    process = state_model.get_all_processes()[0]
    return process, [
        ProcessExecution(
            event_type=ProcessExecutionTypes.PLAN,
            process=process,
            origin=origin,
            destination=destination,
            main_resource=origin,
            resources_used=[(origin,)],
            parts_involved=[],
        )
        for origin, destination in transitions
    ]


def _names(resources):
    return sorted(resource.name for resource in resources)


def _resources(state_model):
    return state_model.get_stationary_resources()[:3]


def test_without_artifact_path_the_derivation_is_unchanged(state_model, tmp_path):
    first, second, third = _resources(state_model)
    process, executions = _process_executions(
        state_model, [(first, second), (first, third)]
    )

    TransitionModelUpdate().create_model(process, executions, state_model)

    transition_model = process.transition_controller.transition_model
    assert _names(transition_model.possible_origins) == [first.name]
    assert _names(transition_model.possible_destinations) == _names([second, third])
    assert not list(tmp_path.iterdir())


def test_the_proposal_is_frozen_with_resource_names(state_model, tmp_path):
    first, second, _ = _resources(state_model)
    process, executions = _process_executions(state_model, [(first, second)])
    path = tmp_path / "transition_model_overrides.yml"

    TransitionModelUpdate(review_overrides_path=path).create_model(
        process, executions, state_model
    )

    assert load_transition_model_overrides(path)["proposal"][process.name] == {
        "origins": [first.name],
        "destinations": [second.name],
    }


def test_a_reviewed_override_replaces_the_origins(state_model, tmp_path):
    first, second, third = _resources(state_model)
    process, executions = _process_executions(state_model, [(first, second)])
    path = tmp_path / "transition_model_overrides.yml"
    save_review_state(path, overrides={process.name: {"origins": [third.name]}})

    TransitionModelUpdate(review_overrides_path=path).create_model(
        process, executions, state_model
    )

    transition_model = process.transition_controller.transition_model
    assert _names(transition_model.possible_origins) == [third.name]
    assert _names(transition_model.possible_destinations) == [second.name]


class _NoModules:
    def get_preprocessing_module(self):
        return None

    def get_generation_or_integration_module(self):
        return None


def _review_run(state_model, path, mode, proposal):
    save_transition_proposals(path, proposal)
    run = PipelineRun(
        _NoModules(),
        PipelineType.MODEL_GENERATION,
        transition_model_review_path=path,
        transition_model_review_mode=mode,
    )
    run._status["ProcessModelUpdate"] = "done"
    run._state_model = state_model
    return run


def _proposal(state_model):
    first, second, _ = _resources(state_model)
    return {"transport": {"origins": [first.name], "destinations": [second.name]}}


def test_without_spec_key_the_step_is_skipped(state_model, tmp_path):
    path = tmp_path / "transition_model_overrides.yml"
    run = _review_run(state_model, path, None, _proposal(state_model))

    assert run.run_transition_model_review()["status"] == "skipped"


def test_interactive_review_pauses_and_approve_persists(state_model, tmp_path):
    path = tmp_path / "transition_model_overrides.yml"
    run = _review_run(state_model, path, "interactive", _proposal(state_model))
    third = _resources(state_model)[2]

    assert run.run_transition_model_review()["status"] == "review-pending"
    result = run.approve_transition_model_review(
        processes={"transport": {"destinations": [third.name]}}
    )

    artifact = load_transition_model_overrides(path)
    assert result["status"] == "done"
    assert artifact["overrides"] == {"transport": {"destinations": [third.name]}}
    assert artifact["reviewed_at"]


def test_approve_rejects_unknown_resources(state_model, tmp_path):
    path = tmp_path / "transition_model_overrides.yml"
    run = _review_run(state_model, path, "interactive", _proposal(state_model))
    run.run_transition_model_review()

    result = run.approve_transition_model_review(
        processes={"transport": {"origins": ["no such resource"]}}
    )

    assert result["status"] == "review-pending"
    assert "no such resource" in result["msg"]


def test_approve_rejects_unknown_processes(state_model, tmp_path):
    path = tmp_path / "transition_model_overrides.yml"
    run = _review_run(state_model, path, "interactive", _proposal(state_model))
    run.run_transition_model_review()

    result = run.approve_transition_model_review(
        processes={"no such process": {"origins": []}}
    )

    assert result["status"] == "review-pending"
    assert "no such process" in result["msg"]


def test_an_unchanged_proposal_keeps_a_kept_override_without_pause(
    state_model, tmp_path
):
    path = tmp_path / "transition_model_overrides.yml"
    proposal = _proposal(state_model)
    run = _review_run(state_model, path, "interactive", proposal)
    run._transition_model_reviewed_proposal = proposal
    save_review_state(path, overrides={"transport": {"origins": []}})

    assert run.run_transition_model_review()["status"] == "done"


def test_auto_mode_approves_without_pausing(state_model, tmp_path):
    path = tmp_path / "transition_model_overrides.yml"
    run = _review_run(state_model, path, "auto", _proposal(state_model))

    assert run.run_transition_model_review()["status"] == "done"
    assert load_transition_model_overrides(path)["reviewed_at"]


def test_invalid_review_key_value_raises(tmp_path):
    spec_path = tmp_path / "pipeline_spec.yaml"
    spec_path.write_text("general:\n  Transition Model Review: yes\n")

    with pytest.raises(ValueError):
        _transition_model_review_mode(spec_path)
