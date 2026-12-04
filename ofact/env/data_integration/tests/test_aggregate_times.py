# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""Tests for ObjectLevelPhase._extract_event_rows_and_times EXECUTION branch.

This file is a unit test module for the EXECUTION-branch time aggregation.
Usage: pytest ofact/env/data_integration/tests/test_aggregate_times.py
"""

import pandas as pd

from ofact.env.data_integration.generation_and_integration.collection_context import (
    CollectionContext,
    TimeExpression,
)
from ofact.env.data_integration.generation_and_integration.object_collection import (
    ObjectLevelPhase,
    _ProcessExecutionBuildContext,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes


def _make_ctx() -> CollectionContext:
    """CollectionContext wired for the EXECUTION time expression."""
    ctx = CollectionContext(source_name="TestSource")
    ctx.time_expression = TimeExpression.EXECUTION
    return ctx


def _make_context(times_required: bool = True) -> _ProcessExecutionBuildContext:
    """Minimal build context exercising the EXECUTION branch."""
    return _ProcessExecutionBuildContext(
        event_type=ProcessExecutionTypes.ACTUAL,
        execution_id_column_name="exec_id",
        connected_execution_id_column_name=None,
        part_tag_execution_id_column_name="exec_id",
        part_columns_in_execution=[],
        event_time_single_column_name=None,
        event_time_trace_column_name=None,
        execution_start_time_column_name="start",
        execution_end_time_column_name="end",
        event_trace=None,
        process_id_column_names=[],
        resulting_quality_column_name=None,
        origin_column_name=None,
        destination_column_name=None,
        order_id_column_name="order_id",
        number_of_process_executions_name=None,
        times_required=times_required,
        resource_columns_in_execution=[],
        individual_attributes_column_names=[],
        individual_attribute_names=None,
    )


def _make_phase() -> ObjectLevelPhase:
    """ObjectLevelPhase whose ctx is wired for EXECUTION; unused deps are None."""
    return ObjectLevelPhase(_make_ctx(), None, None, None, "")


def test_execution_branch_aggregates_min_max_across_rows():
    """EXECUTION branch returns the min start and max end across all rows."""
    rows = pd.DataFrame({"start": [10, 5, 20], "end": [30, 50, 25]}, index=[0, 1, 2])
    phase = _make_phase()
    _, _, start, end = phase._extract_event_rows_and_times(rows, _make_context())
    assert start == 5
    assert end == 50


def test_execution_branch_single_row_returns_row_values():
    """EXECUTION branch with a single row returns that row's start and end."""
    rows = pd.DataFrame({"start": [100], "end": [200]}, index=[0])
    phase = _make_phase()
    _, _, start, end = phase._extract_event_rows_and_times(rows, _make_context())
    assert start == 100
    assert end == 200


def test_execution_branch_times_required_false_returns_none():
    """EXECUTION branch with times_required=False leaves both times as None."""
    rows = pd.DataFrame({"start": [10, 5], "end": [30, 50]}, index=[0, 1])
    phase = _make_phase()
    context = _make_context(times_required=False)
    _, _, start, end = phase._extract_event_rows_and_times(rows, context)
    assert start is None
    assert end is None


def test_execution_branch_first_last_event_rows_are_positional():
    """EXECUTION branch first/last event rows are both iloc[0], not time-ordered."""
    rows = pd.DataFrame({"start": [20, 5, 10], "end": [50, 30, 25]}, index=[10, 20, 30])
    phase = _make_phase()
    first, last, _, _ = phase._extract_event_rows_and_times(rows, _make_context())
    assert first.name == 10
    assert last.name == 10


def test_execution_branch_all_nat_times_return_none():
    """EXECUTION branch returns None when the start/end columns are all NaT."""
    rows = pd.DataFrame(
        {"start": [pd.NaT, pd.NaT], "end": [pd.NaT, pd.NaT]}, index=[0, 1]
    )
    rows["start"] = pd.to_datetime(rows["start"])
    rows["end"] = pd.to_datetime(rows["end"])
    phase = _make_phase()
    _, _, start, end = phase._extract_event_rows_and_times(rows, _make_context())
    assert start is None
    assert end is None
