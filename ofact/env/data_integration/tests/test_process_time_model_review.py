# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the process time model review of the pipeline (ADR 0048).

Pipeline-level tests run the t_shirt model generation on project copies and
guard the ADR 0041 mechanics on the process time model artifact: pause on
change, approve persists model type and parameter overrides, resume applies
them through the existing update, 'auto' approves without pausing. Unit tests
exercise the update (freeze + reviewed overrides) and the artifact helpers.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_process_time_model_review.py
"""

import re
import shutil
from datetime import datetime
from pathlib import Path

import ofact.twin.state_model.process_models as pm
import ofact.twin.state_model.processes as pro
from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline import create_step_executor
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model import (
    ProcessTimeModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model_review import (
    default_process_time_model_overrides_path,
    load_process_time_model_overrides,
    save_model_proposals,
    save_review_state,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact.twin.state_model.process_models import (
    SimpleNormalDistributedProcessTimeModel,
)

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_DATA_FILES = ("executions.xlsx", "orders.xlsx", "resource_layout.xlsx")
# the availability review key, whether or not the project spec carries it
_AVAILABILITY_KEY_LINE = re.compile(r"^  Availability Review:.*\n", re.MULTILINE)


def _project_copy(tmp_path, review_key: str = None):
    """A t_shirt project copy with the process time model review key in the spec.

    The availability review key of the base spec is removed, so the copied
    pipeline pauses only at the process time model review.
    """
    project = tmp_path / "t_shirt"
    generation = project / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    (project / "data").mkdir()
    for name in _DATA_FILES:
        shutil.copy(_T_SHIRT / "data" / name, project / "data" / name)
    for name in ("pipeline_spec.yaml", "subtype_review/subtype_overrides.yml"):
        shutil.copy(_T_SHIRT / "models" / "generation" / name, generation / name)
    spec_path = generation / "pipeline_spec.yaml"
    without_availability = _AVAILABILITY_KEY_LINE.sub("", spec_path.read_text())
    if review_key is not None:
        assert "general:\n" in without_availability
        without_availability = without_availability.replace(
            "general:\n", f"general:\n  Process Time Model Review: {review_key}\n", 1
        )
    spec_path.write_text(without_availability)
    return project


def _executor(project):
    return create_step_executor(
        project / "models" / "generation" / "pipeline_spec.yaml",
        project,
        pipeline_type=PipelineType.MODEL_GENERATION,
    )


def _minimal_process():
    """A real Process with all controllers, as the update consumes it."""
    import ofact.twin.state_model.entities as ent

    entity_type = ent.EntityType(identification=None, name="Test Entity Type")
    main_entity_node = pro.EntityTransformationNode(
        identification=None,
        entity_type=entity_type,
        amount=1,
        quality=1,
        transformation_type=pro.EntityTransformationNode.TransformationTypes.MAIN_ENTITY,
        io_behaviour=pro.EntityTransformationNode.IoBehaviours.CREATED,
    )
    transformation_model = pro.TransformationModel(
        identification=None, root_nodes=[main_entity_node]
    )
    resource_model = pro.ResourceModel(identification=None, resource_groups=[])
    transition_model = pro.TransitionModel(
        identification=None, possible_origins=[], possible_destinations=[]
    )
    quality_model = pm.SimpleBernoulliDistributedQualityModel(
        probability=1.0, identification=None
    )
    process_time_model = pm.SimpleSingleValueDistributedProcessTimeModel(
        value=1, identification=None
    )
    return pro.Process(
        name="Test Process",
        identification=None,
        lead_time_controller=pro.ProcessTimeController(
            process_time_model, identification=None
        ),
        quality_controller=pro.QualityController(quality_model, identification=None),
        resource_controller=pro.ResourceController(resource_model, identification=None),
        transition_controller=pro.TransitionController(
            transition_model, identification=None
        ),
        transformation_controller=pro.TransformationController(
            transformation_model, identification=None
        ),
    )


def test_without_spec_key_the_step_is_skipped(tmp_path):
    project = _project_copy(tmp_path)  # no key: existing projects stay unchanged
    executor = _executor(project)
    state_model = executor.run_all()

    assert state_model is not None
    assert executor.status["ProcessTimeModelReview"] == "skipped"

    # the update froze its proposal into the artifact anyway (ADR 0048)
    artifact = load_process_time_model_overrides(
        default_process_time_model_overrides_path(
            project / "models" / "generation" / "pipeline_spec.yaml"
        )
    )
    assert artifact["proposal"]
    first_proposal = next(iter(artifact["proposal"].values()))
    assert set(first_proposal) == {"model_type", "parameters", "evidence"}


def test_interactive_review_pauses_approves_and_resumes(tmp_path):
    project = _project_copy(tmp_path, review_key="interactive")
    executor = _executor(project)
    artifact_path = default_process_time_model_overrides_path(
        project / "models" / "generation" / "pipeline_spec.yaml"
    )

    assert executor.run_all() is None  # paused on the review
    assert executor.status["ProcessTimeModelReview"] == "review-pending"

    artifact = load_process_time_model_overrides(artifact_path)
    assert artifact["reviewed_at"] is None  # the reviewed marker was cleared
    # a SingleValue process: its fitted type is stable across runs, so the
    # parameters-only override cannot contradict the re-derived model type
    # (a type override would outrank the proposal and re-open the review on
    # every following run, ADR 0048 precedence)
    reviewed_name = next(
        name
        for name, proposal in sorted(artifact["proposal"].items())
        if proposal["model_type"] == "SingleValue"
    )
    proposal = artifact["proposal"][reviewed_name]
    assert proposal["model_type"] in ProcessTimeModelUpdate.DISTRIBUTION_TYPES
    assert proposal["evidence"]["executions"] > 0

    reviewed_override = {"parameters": {"value": 42.0}}
    result = executor.approve_process_time_model_review(
        processes={reviewed_name: reviewed_override}
    )
    assert result["status"] == "done"
    artifact = load_process_time_model_overrides(artifact_path)
    assert artifact["overrides"][reviewed_name]["parameters"] == {"value": 42.0}
    assert artifact["reviewed_at"]

    state_model = executor.run_all()  # resume: the update re-runs with the override
    for _ in range(3):
        if state_model is not None:
            break
        # borderline data re-derived another process's model type (t_shirt's
        # jarque-bera test sits on the fence) — the review correctly re-opened
        # on that change ("only when changed", ADR 0041): re-approve the same
        # override until the re-derived types stay stable
        assert executor.status["ProcessTimeModelReview"] == "review-pending"
        executor.approve_process_time_model_review(
            processes={reviewed_name: reviewed_override}
        )
        state_model = executor.run_all()
    assert state_model is not None
    assert executor.status["ProcessTimeModelReview"] == "done"

    # the reviewed model became effective through the update (ADR 0048): the
    # update applies it on the Process objects carried by the re-planned
    # process executions — the registered processes of a resumed
    # PipelineRun run diverge (pre-existing re-run issue, out of scope here)
    reviewed_process = next(
        process_execution.process
        for process_execution in state_model.get_process_executions_list(
            event_type=ProcessExecutionTypes.PLAN
        )
        if process_execution.check_plan()
        and process_execution.process.name == reviewed_name
    )
    model = reviewed_process.lead_time_controller.process_time_model
    assert isinstance(model, pm.SimpleSingleValueDistributedProcessTimeModel)
    assert model.value == 42.0


def test_approve_rejects_unknown_process_names(tmp_path):
    project = _project_copy(tmp_path, review_key="interactive")
    executor = _executor(project)
    assert executor.run_all() is None  # paused on the review

    result = executor.approve_process_time_model_review(
        processes={"no such process": {"model_type": "SingleValue"}}
    )
    assert result["status"] == "review-pending"  # rejection keeps the review pending
    assert "no such process" in result["msg"]
    assert executor.status["ProcessTimeModelReview"] == "review-pending"


def test_approve_rejects_invalid_model_type(tmp_path):
    project = _project_copy(tmp_path, review_key="interactive")
    executor = _executor(project)
    assert executor.run_all() is None  # paused on the review

    process_name = sorted(
        load_process_time_model_overrides(
            default_process_time_model_overrides_path(
                project / "models" / "generation" / "pipeline_spec.yaml"
            )
        )["proposal"]
    )[0]

    result = executor.approve_process_time_model_review(
        processes={process_name: {"model_type": "Bimodal"}}
    )
    assert result["status"] == "review-pending"  # rejection keeps the review pending
    assert "Bimodal" in result["msg"]
    assert executor.status["ProcessTimeModelReview"] == "review-pending"


def test_auto_mode_approves_without_pausing(tmp_path):
    project = _project_copy(tmp_path, review_key="auto")
    executor = _executor(project)

    assert executor.run_all() is not None
    assert executor.status["ProcessTimeModelReview"] == "done"
    artifact = load_process_time_model_overrides(
        default_process_time_model_overrides_path(
            project / "models" / "generation" / "pipeline_spec.yaml"
        )
    )
    assert artifact["reviewed_at"]


def test_invalid_review_key_value_raises(tmp_path):
    project = _project_copy(tmp_path, review_key="yes")
    try:
        _executor(project)
    except ValueError as error:
        assert "Process Time Model Review" in str(error)
    else:
        raise AssertionError("an invalid 'Process Time Model Review' value must raise")


def test_reviewed_override_of_model_type_and_parameters_wins(tmp_path):
    artifact_path = tmp_path / "process_time_model_review" / "overrides.yml"
    process = _minimal_process()
    executions = [
        pro.ProcessExecution(
            event_type=pro.ProcessExecutionTypes.ACTUAL,
            process=process,
            executed_start_time=datetime(2026, 1, 1, 8),
            executed_end_time=datetime(2026, 1, 1, 8, 1),
        ),
        pro.ProcessExecution(
            event_type=pro.ProcessExecutionTypes.ACTUAL,
            process=process,
            executed_start_time=datetime(2026, 1, 1, 9),
            executed_end_time=datetime(2026, 1, 1, 9, 1),
        ),
    ]
    save_review_state(
        artifact_path,
        overrides={
            "Test Process": {
                "model_type": "NormalDistribution",
                "parameters": {"mue": 40.0, "sigma": 2.0},
            }
        },
        reviewed_at="2026-11-27T12:00:00",
    )

    update = ProcessTimeModelUpdate(review_overrides_path=artifact_path)
    update.create_model(
        process=process, process_executions=executions, state_model=None
    )

    model = process.lead_time_controller.process_time_model
    assert isinstance(model, SimpleNormalDistributedProcessTimeModel)
    assert model.mue == 40.0
    assert model.sigma == 2.0

    # the computed proposal was frozen alongside, untouched by the override
    artifact = load_process_time_model_overrides(artifact_path)
    assert artifact["proposal"]["Test Process"]["model_type"] == "SingleValue"
    assert artifact["proposal"]["Test Process"]["parameters"] == {"value": 60.0}
    assert artifact["proposal"]["Test Process"]["evidence"]["executions"] == 2
    assert artifact["overrides"]["Test Process"]["parameters"] == {
        "mue": 40.0,
        "sigma": 2.0,
    }


def test_reviewed_parameters_keep_the_proposed_model_type(tmp_path):
    artifact_path = tmp_path / "process_time_model_review" / "overrides.yml"
    process = _minimal_process()
    executions = [
        pro.ProcessExecution(
            event_type=pro.ProcessExecutionTypes.ACTUAL,
            process=process,
            executed_start_time=datetime(2026, 1, 1, 8),
            executed_end_time=datetime(2026, 1, 1, 8, 1),
        )
    ]
    save_review_state(
        artifact_path,
        overrides={"Test Process": {"parameters": {"value": 90.0}}},
        reviewed_at="2026-11-27T12:00:00",
    )

    update = ProcessTimeModelUpdate(review_overrides_path=artifact_path)
    update.create_model(
        process=process, process_executions=executions, state_model=None
    )

    assert process.lead_time_controller.process_time_model.value == 90.0


def test_model_proposal_upsert_preserves_reviewed_state(tmp_path):
    artifact_path = tmp_path / "process_time_model_review" / "overrides.yml"
    save_review_state(
        artifact_path,
        overrides={"screen_printing": {"model_type": "NormalDistribution"}},
        reviewed_at="2026-11-27T12:00:00",
    )

    save_model_proposals(
        artifact_path,
        {"screen_printing": {"model_type": "SingleValue", "parameters": {"value": 60}}},
    )

    artifact = load_process_time_model_overrides(artifact_path)
    assert artifact["reviewed_at"] == "2026-11-27T12:00:00"
    assert artifact["overrides"]["screen_printing"] == {
        "model_type": "NormalDistribution"
    }
    assert artifact["proposal"]["screen_printing"]["model_type"] == "SingleValue"
