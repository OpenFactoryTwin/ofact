# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests executions with empty part / resource cells (E-023 F10, T-0204).

Usage example:
    pytest -q ofact/env/data_integration/tests/test_executions_without_part.py
"""

from ofact.env.data_integration.generation_and_integration.collection_context import (
    CollectionContext,
)
from ofact.env.data_integration.generation_and_integration.object_collection import (
    ObjectLevelPhase,
    _ProcessExecutionBuildContext,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes


def _context() -> _ProcessExecutionBuildContext:
    """Build context of a source with one part and one resource column."""
    return _ProcessExecutionBuildContext(
        event_type=ProcessExecutionTypes.ACTUAL,
        execution_id_column_name="exec_id",
        connected_execution_id_column_name=None,
        part_tag_execution_id_column_name="exec_id",
        part_columns_in_execution=["part_0"],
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
        times_required=True,
        resource_columns_in_execution=["resource_0"],
        individual_attributes_column_names=[],
        individual_attribute_names=None,
    )


def _phase() -> ObjectLevelPhase:
    return ObjectLevelPhase(
        CollectionContext(source_name="executions"), None, None, None, ""
    )


def _match(parts, resources, **filled):
    return _phase()._match_parts_and_resources(
        parts, resources, 1, _context(), {"order_id": 1}, 7, "transport_p", **filled
    )


def test_unresolved_part_cells_skip_the_execution():
    assert _match([[]], [[("agv",)]]) is None


def test_empty_part_cells_build_an_execution_without_parts():
    assert _match([[]], [[("agv",)]], parts_filled=False) == ([([], [("agv",)])], 1)


def test_empty_resource_cells_build_an_execution_without_further_resources():
    assert _match([[("shirt",)]], [[]], resources_filled=False) == (
        [([("shirt",)], [])],
        1,
    )


def test_filled_but_unresolved_resource_cells_still_skip_the_execution():
    assert _match([[("shirt",)]], [[]], resources_filled=True) is None
