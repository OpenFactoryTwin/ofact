# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that a generated State Model holds each Process once.

The t_shirt data come from three sources; from the second source on the
generation extends the State Model. Value Added Processes of the first source
were added a second time (under the key ``Process``), so the Step Results
showed each Process twice.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_generated_processes_once.py
"""

import shutil
import warnings
from collections import Counter
from pathlib import Path

import pytest
import yaml

from ofact.env.data_integration.pipeline import PipelineType, create_pipeline_run
from ofact.twin.state_model.model import StateModel
from ofact.twin.state_model.processes import Process, ValueAddedProcess

_T_SHIRT = Path(__file__).parents[4] / "projects" / "t_shirt"
_DATA_FILES = ("executions.xlsx", "orders.xlsx", "resource_layout.xlsx")


@pytest.fixture(scope="module")
def generated_state_model(tmp_path_factory):
    project = tmp_path_factory.mktemp("t_shirt")
    generation = project / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    (project / "data").mkdir()
    for name in _DATA_FILES:
        shutil.copy(_T_SHIRT / "data" / name, project / "data" / name)
    shutil.copy(
        _T_SHIRT / "models/generation/subtype_review/subtype_overrides.yml",
        generation / "subtype_review" / "subtype_overrides.yml",
    )
    spec = yaml.safe_load(
        (_T_SHIRT / "models/generation/pipeline_spec.yaml").read_text()
    )
    # the interactive reviews would pause the run
    spec["general"].pop("Availability Review", None)
    spec["general"].pop("Process Time Model Review", None)
    spec_path = generation / "pipeline_spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return create_pipeline_run(
            spec_path, project, pipeline_type=PipelineType.MODEL_GENERATION
        ).run_all()


def test_each_process_is_held_once(generated_state_model):
    processes = generated_state_model.get_all_processes()

    assert len(processes) == len({id(process) for process in processes})


def test_each_process_name_occurs_once(generated_state_model):
    names = Counter(
        process.name for process in generated_state_model.get_all_processes()
    )

    assert [name for name, count in names.items() if count > 1] == []


def test_value_added_processes_are_held_under_their_class(generated_state_model):
    assert all(
        type(process) is not ValueAddedProcess
        for process in generated_state_model.processes.get(Process, [])
    )


def test_add_process_files_a_value_added_process_under_its_class():
    state_model = StateModel.__new__(StateModel)
    state_model.processes = {Process: [], ValueAddedProcess: []}
    process = ValueAddedProcess.__new__(ValueAddedProcess)

    state_model.add_process(process)
    state_model.add_process(process)

    assert state_model.processes == {Process: [], ValueAddedProcess: [process]}
