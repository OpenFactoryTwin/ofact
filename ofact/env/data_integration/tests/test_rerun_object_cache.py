# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests a re-run of the generation on the same pipeline (object cache).

The pipeline runs twice on one copy of the t_shirt Event Log (`orders.xlsx`,
`executions.xlsx`, `resource_layout.xlsx`); the second run must rebuild the
state model from scratch instead of mixing in the objects of the first run.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_rerun_object_cache.py
"""

import re
import shutil
from pathlib import Path

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline import create_step_executor
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_DATA_FILES = ("executions.xlsx", "orders.xlsx", "resource_layout.xlsx")
_GENERATION_FILES = ("pipeline_spec.yaml", "subtype_review/subtype_overrides.yml")

# the committed t_shirt spec opts into the availability review; this test is
# about the re-run mechanics, not about the review pause point, so the
# interactive key is stripped from the copied spec
_AVAILABILITY_KEY_LINE = re.compile(r"^  Availability Review:.*\n", re.MULTILINE)


def _project_copy(tmp_path) -> Path:
    """Runnable copy of the t_shirt project without the review pause points."""
    project = tmp_path / "t_shirt"
    generation = project / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    (project / "data").mkdir()
    for name in _DATA_FILES:
        shutil.copy(_T_SHIRT / "data" / name, project / "data" / name)
    for name in _GENERATION_FILES:
        shutil.copy(_T_SHIRT / "models" / "generation" / name, generation / name)
    spec_path = generation / "pipeline_spec.yaml"
    spec_path.write_text(_AVAILABILITY_KEY_LINE.sub("", spec_path.read_text()))
    return project


def test_second_run_registers_the_objects_the_executions_carry(tmp_path):
    project = _project_copy(tmp_path)
    executor = create_step_executor(
        project / "models" / "generation" / "pipeline_spec.yaml",
        project,
        pipeline_type=PipelineType.MODEL_GENERATION,
    )

    first = executor.run_all()
    assert first is not None
    second = executor.run_all()  # re-run on the same pipeline instance

    first_processes = [
        process for processes in first.processes.values() for process in processes
    ]
    second_processes = [
        process for processes in second.processes.values() for process in processes
    ]

    assert second is not None
    # no object of the first run leaked into the second state model
    assert len(second_processes) == len(first_processes)

    registered_ids = {id(process) for process in second_processes}
    plan_executions = [
        entry["Process Execution"]
        for entry in second.process_executions
        if entry["Event Type"] == ProcessExecutionTypes.PLAN.name
    ]
    assert plan_executions
    # the executions carry exactly the Process objects the state model registered
    assert all(
        id(process_execution.process) in registered_ids
        for process_execution in plan_executions
    )
