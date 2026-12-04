# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the availability review pause point of the pipeline (ADR 0045, T-0247).

It runs the t_shirt model generation pipeline on project copies and guards the ADR 0041
mechanics on the availability artifact: pause on change, approve persists overrides,
resume applies them through the existing update, 'auto' approves without pausing.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_availability_review_step.py
"""

import re
import shutil
from pathlib import Path

import yaml

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline import create_step_executor
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
    default_availability_overrides_path,
    load_availability_overrides,
)
from ofact.planning_services.model_generation.resource_settings import (
    get_schedules_resource,
)

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_DATA_FILES = ("executions.xlsx", "orders.xlsx", "resource_layout.xlsx")

# the committed t_shirt spec opts into the availability review; the review
# key of the base spec is stripped so a test copy carries exactly one key
_AVAILABILITY_KEY_LINE = re.compile(r"^  Availability Review:.*\n", re.MULTILINE)


def _project_copy(tmp_path, review_key: str = None):
    """A t_shirt project copy with the availability review key set in the spec."""
    project = tmp_path / "t_shirt"
    generation = project / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    (project / "data").mkdir()
    for name in _DATA_FILES:
        shutil.copy(_T_SHIRT / "data" / name, project / "data" / name)
    for name in ("pipeline_spec.yaml", "subtype_review/subtype_overrides.yml"):
        shutil.copy(_T_SHIRT / "models" / "generation" / name, generation / name)
    spec_path = generation / "pipeline_spec.yaml"
    text = _AVAILABILITY_KEY_LINE.sub("", spec_path.read_text())
    if review_key is not None:
        assert "general:\n" in text
        text = text.replace(
            "general:\n", f"general:\n  Availability Review: {review_key}\n", 1
        )
    spec_path.write_text(text)
    return project


def _executor(project):
    return create_step_executor(
        project / "models" / "generation" / "pipeline_spec.yaml",
        project,
        pipeline_type=PipelineType.MODEL_GENERATION,
    )


def test_without_spec_key_the_step_is_skipped(tmp_path):
    project = _project_copy(tmp_path)  # no key: existing projects stay unchanged
    executor = _executor(project)
    state_model = executor.run_all()

    assert state_model is not None
    assert executor.status["AvailabilityReview"] == "skipped"


def test_interactive_review_pauses_approves_and_resumes(tmp_path):
    project = _project_copy(tmp_path, review_key="interactive")
    executor = _executor(project)
    artifact_path = default_availability_overrides_path(
        project / "models" / "generation" / "pipeline_spec.yaml"
    )

    assert executor.run_all() is None  # paused on the review
    assert executor.status["AvailabilityReview"] == "review-pending"

    artifact = load_availability_overrides(artifact_path)
    snapshot_keys = set(artifact["proposal"])
    assert artifact["reviewed_at"] is None  # the reviewed marker was cleared
    assert set(artifact["blocks"]) == snapshot_keys  # Gantt evidence (ADR 0045)
    first_resource_blocks = next(iter(artifact["blocks"].values()))
    assert set(first_resource_blocks[0]) == {"start", "end", "operations"}

    # all proposals are "skipped" (single-day horizon) -> no export yet
    assert not (
        project
        / "models"
        / "state"
        / "resource"
        / "schedule_derived_from_executions.xlsx"
    ).exists()

    reviewed_name = sorted(artifact["proposal"])[0]
    result = executor.approve_availability_review(resources={reviewed_name: "Single"})
    assert result["status"] == "done"
    artifact = load_availability_overrides(artifact_path)
    assert artifact["overrides"] == {reviewed_name: "Single"}
    assert artifact["reviewed_at"]

    state_model = executor.run_all()  # resume: the update re-runs with the override
    assert state_model is not None
    assert executor.status["AvailabilityReview"] == "done"

    # the reviewed mode became simulation-effective through the export (ADR 0045)
    artifact = load_availability_overrides(artifact_path)
    assert artifact["proposal"][reviewed_name] == {"mode": "Single"}
    derived_schedule = get_schedules_resource(
        project
        / "models"
        / "state"
        / "resource"
        / "schedule_derived_from_executions.xlsx"
    )
    assert reviewed_name in derived_schedule[0]


def test_approve_rejects_unknown_resource_names(tmp_path):
    project = _project_copy(tmp_path, review_key="interactive")
    executor = _executor(project)
    assert executor.run_all() is None  # paused on the review

    result = executor.approve_availability_review(
        resources={"no such resource": "Week"}
    )
    assert result["status"] == "review-pending"  # rejection keeps the review pending
    assert "no such resource" in result["msg"]
    assert executor.status["AvailabilityReview"] == "review-pending"


def test_auto_mode_approves_without_pausing(tmp_path):
    project = _project_copy(tmp_path, review_key="auto")
    executor = _executor(project)

    assert executor.run_all() is not None
    assert executor.status["AvailabilityReview"] == "done"
    artifact = load_availability_overrides(
        default_availability_overrides_path(
            project / "models" / "generation" / "pipeline_spec.yaml"
        )
    )
    assert artifact["reviewed_at"]


def test_invalid_review_key_value_raises(tmp_path):
    project = _project_copy(tmp_path, review_key="yes")
    try:
        _executor(project)
    except ValueError as error:
        assert "Availability Review" in str(error)
    else:
        raise AssertionError("an invalid 'Availability Review' value must raise")


def test_artifact_writes_preserve_reviewed_overrides(tmp_path):
    project = _project_copy(tmp_path, review_key="auto")
    executor = _executor(project)
    executor.run_all()
    artifact_path = default_availability_overrides_path(
        project / "models" / "generation" / "pipeline_spec.yaml"
    )

    # a hand-reviewed override survives a later artifact write (upsert semantics)
    raw = yaml.safe_load(artifact_path.read_text()) or {}
    raw["overrides"] = {"label_attacher": "Single"}
    artifact_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))

    from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
        save_review_state,
    )

    save_review_state(artifact_path, reviewed_at="2026-11-27T10:00:00")
    reloaded = load_availability_overrides(artifact_path)
    assert reloaded["overrides"] == {"label_attacher": "Single"}
