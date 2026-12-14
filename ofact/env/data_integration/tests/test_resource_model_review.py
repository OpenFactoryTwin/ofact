# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the resource model review (ADR 0058).

The update tests run on real Processes, Resources and ProcessExecutions of the
static t_shirt State Model and the real object generation: without an artifact
path the derived Resource Groups are unchanged; with it the proposal is frozen
as Entity Type names and a reviewed override replaces the groups. The review
step tests drive the ``ResourceModelReview`` pause point of a ``PipelineRun``.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_resource_model_review.py
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.generation_and_integration.generation.sm_object_generation import (
    StateModelObjectGeneration,
)
from ofact.env.data_integration.pipeline import _resource_model_review_mode
from ofact.env.data_integration.pipeline.run import PipelineRun
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model import (
    ResourceModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model_review import (
    load_resource_model_overrides,
    save_resource_model_proposals,
    save_review_state,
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


@pytest.fixture(scope="module")
def object_generation():
    return StateModelObjectGeneration()


def _resources(state_model):
    """Three Resources with pairwise different Entity Types."""
    by_entity_type = {}
    for resource in state_model.get_stationary_resources():
        by_entity_type.setdefault(resource.entity_type.name, resource)
    return list(by_entity_type.values())[:3]


def _process_with_execution(state_model, main, other):
    process = state_model.get_all_processes()[0]
    execution = ProcessExecution(
        event_type=ProcessExecutionTypes.PLAN,
        process=process,
        origin=main,
        destination=main,
        main_resource=main,
        resources_used=[(main,), (other,)],
        parts_involved=[],
    )
    return process, [execution]


def _group_names(process):
    return [
        (
            sorted(et.name for et in group.resources),
            [et.name for et in group.main_resources],
        )
        for group in process.resource_controller.resource_model.resource_groups
    ]


def test_without_artifact_path_the_groups_are_unchanged(
    state_model, object_generation, tmp_path
):
    main, other, _ = _resources(state_model)
    process, executions = _process_with_execution(state_model, main, other)

    ResourceModelUpdate(object_generation).create_model(
        process, executions, state_model
    )

    assert _group_names(process) == [
        (
            sorted([main.entity_type.name, other.entity_type.name]),
            [main.entity_type.name],
        )
    ]
    assert not list(tmp_path.iterdir())


def test_the_proposal_is_frozen_with_entity_type_names(
    state_model, object_generation, tmp_path
):
    main, other, _ = _resources(state_model)
    process, executions = _process_with_execution(state_model, main, other)
    path = tmp_path / "resource_model_overrides.yml"

    ResourceModelUpdate(object_generation, review_overrides_path=path).create_model(
        process, executions, state_model
    )

    [group] = load_resource_model_overrides(path)["proposal"][process.name]
    assert sorted(group["resources"]) == sorted(
        [main.entity_type.name, other.entity_type.name]
    )
    assert group["main_resources"] == [main.entity_type.name]


def test_a_reviewed_override_replaces_the_groups(
    state_model, object_generation, tmp_path
):
    main, other, third = _resources(state_model)
    process, executions = _process_with_execution(state_model, main, other)
    path = tmp_path / "resource_model_overrides.yml"
    reviewed = {
        "resources": [third.entity_type.name, other.entity_type.name],
        "main_resources": [third.entity_type.name],
    }
    save_review_state(path, overrides={process.name: [reviewed]})

    ResourceModelUpdate(object_generation, review_overrides_path=path).create_model(
        process, executions, state_model
    )

    assert _group_names(process) == [
        (sorted(reviewed["resources"]), [third.entity_type.name])
    ]


def _review_run(state_model, path, mode):
    main, other, _ = _resources(state_model)
    save_resource_model_proposals(
        path,
        {
            "screen printing": [
                {
                    "resources": [main.entity_type.name, other.entity_type.name],
                    "main_resources": [main.entity_type.name],
                }
            ]
        },
    )
    run = PipelineRun(
        SimpleNamespace(
            get_preprocessing_module=lambda: None,
            get_generation_or_integration_module=lambda: None,
        ),
        PipelineType.MODEL_GENERATION,
        resource_model_review_path=path,
        resource_model_review_mode=mode,
    )
    run._status["ProcessModelUpdate"] = "done"
    run._state_model = state_model
    return run


def test_without_spec_key_the_step_is_skipped(state_model, tmp_path):
    run = _review_run(state_model, tmp_path / "overrides.yml", None)

    assert run.run_resource_model_review()["status"] == "skipped"


def test_interactive_review_pauses_and_approve_persists(state_model, tmp_path):
    path = tmp_path / "overrides.yml"
    run = _review_run(state_model, path, "interactive")
    main = _resources(state_model)[0].entity_type.name
    reviewed = [{"resources": [main], "main_resources": [main]}]

    assert run.run_resource_model_review()["status"] == "review-pending"
    result = run.approve_resource_model_review(processes={"screen printing": reviewed})

    artifact = load_resource_model_overrides(path)
    assert result["status"] == "done"
    assert artifact["overrides"] == {"screen printing": reviewed}
    assert artifact["reviewed_at"]


def test_approve_rejects_an_unknown_entity_type(state_model, tmp_path):
    run = _review_run(state_model, tmp_path / "overrides.yml", "interactive")
    run.run_resource_model_review()

    result = run.approve_resource_model_review(
        processes={"screen printing": [{"resources": ["no such type"]}]}
    )

    assert result["status"] == "review-pending"
    assert "no such type" in result["msg"]


def test_approve_rejects_a_main_resource_outside_its_group(state_model, tmp_path):
    run = _review_run(state_model, tmp_path / "overrides.yml", "interactive")
    run.run_resource_model_review()
    main, other, _ = (r.entity_type.name for r in _resources(state_model))

    result = run.approve_resource_model_review(
        processes={
            "screen printing": [{"resources": [other], "main_resources": [main]}]
        }
    )

    assert result["status"] == "review-pending"
    assert main in result["msg"]


def test_an_unchanged_proposal_does_not_pause(state_model, tmp_path):
    path = tmp_path / "overrides.yml"
    run = _review_run(state_model, path, "interactive")
    proposal = load_resource_model_overrides(path)["proposal"]
    run._resource_model_reviewed_proposal = {
        name: [dict(group, resources=group["resources"][::-1]) for group in groups]
        for name, groups in proposal.items()
    }

    assert run.run_resource_model_review()["status"] == "done"


def test_auto_mode_approves_without_pausing(state_model, tmp_path):
    path = tmp_path / "overrides.yml"
    run = _review_run(state_model, path, "auto")

    assert run.run_resource_model_review()["status"] == "done"
    assert load_resource_model_overrides(path)["reviewed_at"]


def test_invalid_review_key_value_raises(tmp_path):
    spec_path = tmp_path / "pipeline_spec.yaml"
    spec_path.write_text("general:\n  Resource Model Review: yes\n")

    with pytest.raises(ValueError):
        _resource_model_review_mode(spec_path)
