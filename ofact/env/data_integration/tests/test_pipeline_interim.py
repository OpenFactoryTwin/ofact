# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is a smoke test for the interim results of the pipeline.

The pipeline runs once on a copy of the t_shirt event log with its
`pipeline_spec.yaml` (same fixture pattern as `test_pipeline_invariants.py`),
so the test does not depend on project files outside the repository.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_pipeline_interim.py
"""

import re
import shutil
from pathlib import Path

import pytest

from ofact.env.data_integration.interim import (
    InterimStage,
    InterimResultReader,
    InterimResultWriter,
    InterimResultsConfig,
    stages_upto,
)
from ofact.env.data_integration.pipeline import PipelineType, create_pipeline_run
from ofact.env.data_integration.pipeline.run import StepStatus

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_DATA_FILES = ("executions.xlsx", "orders.xlsx", "resource_layout.xlsx")
_GENERATION_FILES = ("pipeline_spec.yaml", "subtype_review/subtype_overrides.yml")

# the committed t_shirt spec opts into the availability review; this test is
# about the interim mechanics, not about the review pause point, so the
# interactive key is stripped from the copied spec
_AVAILABILITY_KEY_LINE = re.compile(r"^  Availability Review:.*\n", re.MULTILINE)


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Path:
    """Runnable copy of the t_shirt project: data files plus generation spec."""
    project_path = tmp_path_factory.mktemp("t_shirt")
    generation = project_path / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    (project_path / "data").mkdir()
    for name in _DATA_FILES:
        shutil.copy(_T_SHIRT / "data" / name, project_path / "data" / name)
    for name in _GENERATION_FILES:
        shutil.copy(_T_SHIRT / "models" / "generation" / name, generation / name)
    spec_path = generation / "pipeline_spec.yaml"
    spec_path.write_text(_AVAILABILITY_KEY_LINE.sub("", spec_path.read_text()))
    return project_path


def _spec(project: Path) -> Path:
    return project / "models" / "generation" / "pipeline_spec.yaml"


def test_writer_reader_round_trip(tmp_path):
    import pandas as pd

    writer = InterimResultWriter(
        InterimResultsConfig(enabled=True, base_path=tmp_path, checkpoint=True)
    )
    df = pd.DataFrame({"Order'_0": ["A"], "executed_end_time_4": ["2024-01-15 08:00"]})
    writer.write_many(InterimStage.ADAPTER, {"Shop Floor": df})

    reader = InterimResultReader.latest(tmp_path)
    assert reader.available_stages() == [InterimStage.ADAPTER]
    assert list(reader.read_all(InterimStage.ADAPTER)) == ["Shop Floor"]
    assert not hasattr(writer, "read")  # writer must not read


def test_run_all_and_resume(project):
    run = create_pipeline_run(
        _spec(project), project, PipelineType.MODEL_GENERATION, interim_results=True
    )
    assert run.interim_writer.config.base_path == project / "data" / "interim"
    assert run.run_all(store_interim_results=True) is not None
    assert run.status["Aggregation"] == StepStatus.DONE
    run_dir = run.interim_writer.run_dir

    fresh = create_pipeline_run(
        _spec(project), project, PipelineType.MODEL_GENERATION, interim_results=True
    )
    assert (
        fresh.load_interim(InterimStage.STANDARDIZATION, run_dir=run_dir)["status"]
        != StepStatus.ERROR
    )
    for stage in stages_upto(InterimStage.STANDARDIZATION):
        assert fresh.status[fresh._STAGE_BINDING[stage][0]] == StepStatus.LOADED
    assert fresh.status["Preprocessing"] == StepStatus.IDLE  # downstream untouched
    assert fresh.run_preprocessing_step()["status"] == StepStatus.DONE


def test_reset_clears_every_bound_cache(project):
    run = create_pipeline_run(_spec(project), project, PipelineType.MODEL_GENERATION)
    run.run_preprocessing()
    run.reset("Standardization")
    assert run._raw_preprocessed_event_logs is not None  # upstream kept
    for stage, (_, attribute) in run._STAGE_BINDING.items():
        if stage.value >= InterimStage.STANDARDIZATION.value:
            assert getattr(run, attribute) is None
