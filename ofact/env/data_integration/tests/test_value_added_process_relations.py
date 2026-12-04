# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the predecessors and successors the model generation derives.

The event data of the tutorial bicycle factory repeat activities within an Order;
the repeated runs cannot be resolved to a Process and must not appear as None.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_value_added_process_relations.py
"""

import shutil
import warnings
from pathlib import Path

import pytest

from ofact.env.data_integration.pipeline import PipelineType, create_pipeline_run

_TUTORIAL = Path(__file__).parents[4] / "projects" / "tutorial"


@pytest.fixture(scope="module")
def generated_state_model(tmp_path_factory):
    project = tmp_path_factory.mktemp("tutorial")
    shutil.copytree(_TUTORIAL / "data" / "input", project / "data" / "input")
    generation = project / "models" / "generation"
    generation.mkdir(parents=True)
    shutil.copy(
        _TUTORIAL / "models" / "generation" / "pipeline_spec.yaml",
        generation / "pipeline_spec.yaml",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return create_pipeline_run(
            generation / "pipeline_spec.yaml",
            project,
            pipeline_type=PipelineType.MODEL_GENERATION,
        ).run_all()


def test_predecessors_hold_only_processes(generated_state_model):
    value_added_processes = generated_state_model.get_value_added_processes()

    assert all(
        process is not None
        for value_added_process in value_added_processes
        for predecessors in value_added_process.predecessors
        for process in predecessors
    )


def test_successors_hold_only_processes(generated_state_model):
    value_added_processes = generated_state_model.get_value_added_processes()

    assert all(
        process is not None
        for value_added_process in value_added_processes
        for process in value_added_process.successors
    )
