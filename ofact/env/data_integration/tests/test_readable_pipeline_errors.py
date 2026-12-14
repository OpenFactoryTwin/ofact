# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the readable pipeline errors for data and spec mismatches (ADR 0059).

The column check lists mapped spec columns missing in the source data; a
``PipelineDataError`` reaches the step result with its readable message first and
the missing columns as hint. The pipeline test runs the t_shirt spec on
executions whose process column was renamed.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_readable_pipeline_errors.py
"""

import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.errors import PipelineDataError
from ofact.env.data_integration.pipeline import create_step_executor
from ofact.env.data_integration.pipeline.run import PipelineRun
from ofact.env.data_integration.preprocessing.data_entry_mapping import (
    DataEntryMapping,
)
from ofact.env.data_integration.preprocessing.standardization.standardization import (
    spec_columns_missing_in_source,
)

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"


def test_missing_mapped_columns_and_unmapped_source_columns_are_listed():
    mappers = [
        DataEntryMapping(external_name="Process Name"),
        DataEntryMapping(external_name="Start Time"),
    ]

    missing, unmapped = spec_columns_missing_in_source(
        mappers, ["Operation", "Start Time"]
    )

    assert missing == ["Process Name"]
    assert unmapped == ["Operation"]


def test_a_missing_column_with_a_static_value_is_no_finding():
    mappers = [DataEntryMapping(external_name="Plant", value="Berlin")]

    assert spec_columns_missing_in_source(mappers, ["Start Time"])[0] == []


def test_the_message_names_what_where_and_what_to_do():
    error = PipelineDataError(
        what="Process Execution 910 has no Process",
        where="source 'executions'",
        fix="check the process column",
    )

    assert str(error) == (
        "Process Execution 910 has no Process (source 'executions') — "
        "check the process column."
    )


def test_the_step_result_starts_with_the_readable_message():
    run = PipelineRun(
        SimpleNamespace(
            get_preprocessing_module=lambda: None,
            get_generation_or_integration_module=lambda: None,
        ),
        PipelineType.MODEL_GENERATION,
    )
    run._missing_spec_columns = {"executions": (["Process Name"], ["Operation"])}

    result = run._handle_exc(
        "ObjectsCollection",
        PipelineDataError("Process Execution 910 has no Process", "here", "fix it"),
    )

    first_line = result["msg"].split("\n")[0]
    assert first_line.startswith("Process Execution 910 has no Process")
    assert "'executions' lacks Process Name (not mapped: Operation)" in first_line


def test_a_renamed_process_column_stops_with_a_readable_message(tmp_path):
    project = tmp_path / "t_shirt"
    generation = project / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    (project / "data").mkdir()
    for name in ("orders.xlsx", "resource_layout.xlsx"):
        shutil.copy(_T_SHIRT / "data" / name, project / "data" / name)
    executions = pd.read_excel(_T_SHIRT / "data" / "executions.xlsx")
    process_column = "Process Name" if "Process Name" in executions else "Operation"
    executions.rename(columns={process_column: "Activity"}).to_excel(
        project / "data" / "executions.xlsx", index=False
    )
    shutil.copy(
        _T_SHIRT / "models" / "generation" / "pipeline_spec.yaml",
        generation / "pipeline_spec.yaml",
    )
    executor = create_step_executor(
        generation / "pipeline_spec.yaml",
        project,
        pipeline_type=PipelineType.MODEL_GENERATION,
    )

    with pytest.raises(RuntimeError) as error:
        if executor.run_all() is None:  # paused on a fresh subtype review
            executor.approve_subtype_review()
            executor.run_all()

    first_line = str(error.value).split("\n")[0]
    assert "Process Execution" in first_line
    assert "has no Process" in first_line
    assert "Process Name" in first_line
