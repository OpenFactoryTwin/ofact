# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that the model generation derives no resource failures (T-0313).

Whether an idle gap between two Process Executions is a failure needs domain
knowledge the gap rule does not have, so the derivation is off: the generated
resources carry no failure model.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_no_derived_resource_failures.py
"""

import shutil
import warnings
from pathlib import Path

import pytest
import yaml

from ofact.env.data_integration.pipeline import PipelineType, create_pipeline_run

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


def test_no_resource_gets_a_failure_model_from_the_data(generated_state_model):
    resources = generated_state_model.get_all_resources()

    assert resources
    assert [
        resource.name
        for resource in resources
        if resource.resource_failure_controller is not None
    ] == []
