# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file characterises the model update path of the data integration (T-0309).

The pipeline of type DATA_INTEGRATION integrates the t_shirt event data into the
static State Model `generated_model.xlsx` (generated from the same data, without
Process Executions), wired like `projects/bicycle_world`: DataIntegrationPipeline
plus ChangeHandlerPhysicalWorld. Snapshot of 2026-12-03.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_model_update_path.py
"""

import shutil
from collections import Counter
from pathlib import Path

import pytest
import yaml

from ofact.env.data_integration.pipeline.environment import DataIntegrationPipeline
from ofact.twin.change_handler.change_handler import ChangeHandlerPhysicalWorld
from ofact.twin.repository_services.persistence import deserialize_state_model

_T_SHIRT = Path(__file__).parents[4] / "projects" / "t_shirt"
_DATA_FILES = ("executions.xlsx", "orders.xlsx", "resource_layout.xlsx")


@pytest.fixture(scope="module")
def model_update(tmp_path_factory):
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

    state_model = deserialize_state_model(
        # frozen copy: Model Generation runs in the UI overwrite models/state (T-0329)
        source_file_path=_T_SHIRT / "test_data/generated_model.xlsx",
        deserialization_required=True,
    )
    orders_before = len(state_model.get_orders())
    pipeline = DataIntegrationPipeline(spec_path, project, state_model=state_model)
    pipeline.add_change_handler(
        ChangeHandlerPhysicalWorld(
            digital_twin=state_model, environment=pipeline, agents=None
        )
    )
    updated = pipeline.update_state_model(state_model=state_model)
    return pipeline, state_model, updated, orders_before


def test_the_update_runs_all_steps(model_update):
    pipeline, _, _, _ = model_update

    assert all(status != "error" for status in pipeline.run.status.values()), (
        pipeline.run.status
    )
    assert pipeline.run.status["StateModelRefinement"] == "done"


def test_the_update_changes_the_given_state_model(model_update):
    _, state_model, updated, _ = model_update

    assert updated is state_model


def test_the_update_keeps_the_orders(model_update):
    _, _, updated, orders_before = model_update

    assert len(updated.get_orders()) == orders_before == 20


def test_each_execution_becomes_a_planned_and_an_executed_process_execution(
    model_update,
):
    _, _, updated, _ = model_update

    assert Counter(
        process_execution.event_type.name
        for process_execution in updated.get_process_executions_list()
    ) == {"PLAN": 180, "ACTUAL": 180}
