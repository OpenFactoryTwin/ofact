# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for NaN-free domain-specific attributes.

Empty event log cells read as NaN / NaT must not enter the StateModel as
domain-specific attribute values: the serialization renders them as the
bare name ``nan``, which ``ast.literal_eval`` cannot parse back on load
(Replay of a saved Dynamic State Model would fail).

Usage example:
    pytest -q ofact/env/data_integration/tests/test_domain_attribute_nan_safety.py
"""

import math

import numpy as np
import pandas as pd

from ofact.env.data_integration.generation_and_integration.collection_context import (
    CollectionContext,
    TimeExpression,
)
from ofact.env.data_integration.generation_and_integration.object_collection import (
    ObjectLevelPhase,
    _ProcessExecutionBuildContext,
)
from ofact.env.data_integration.generation_and_integration.table_preparation import (
    _nan_to_none,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes


def _make_context() -> _ProcessExecutionBuildContext:
    """Minimal build context with one individual attribute column."""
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
        times_required=True,
        resource_columns_in_execution=[],
        individual_attributes_column_names=["Individual Attribute_9"],
        individual_attribute_names=["Individual Attribute_9"],
    )


def _make_phase() -> ObjectLevelPhase:
    """ObjectLevelPhase whose ctx is wired for EXECUTION; unused deps are None."""
    ctx = CollectionContext(source_name="TestSource")
    ctx.time_expression = TimeExpression.EXECUTION
    return ObjectLevelPhase(ctx, None, None, None, "")


def test_extract_domain_specific_attributes_replaces_nan_with_none():
    context = _make_context()
    phase = _make_phase()
    execution_rows = pd.DataFrame(
        {"Individual Attribute_9": [float("nan"), 5]}, index=[0, 1]
    )

    extracted = phase._extract_domain_specific_attributes(execution_rows, context)

    assert extracted == [
        {"Individual Attribute_9": None},
        {"Individual Attribute_9": 5},
    ]


def test_order_attribute_index_form_replaces_nan_with_none():
    attribute_values = {
        "o1": {"Individual Attribute_9": float("nan"), "price": 0},
        "o2": {"Individual Attribute_9": 5},
    }

    cleaned = _nan_to_none(attribute_values)

    assert cleaned == {
        "o1": {"Individual Attribute_9": None, "price": 0},
        "o2": {"Individual Attribute_9": 5},
    }


def test_nan_to_none_replaces_nat_and_infinity_with_none():
    attribute_values = [
        {"Individual Attribute_9": np.nan},
        {"Individual Attribute_9": float("inf")},
        {"Individual Attribute_9": pd.NaT},
        {"Individual Attribute_9": math.nan},
    ]

    cleaned = _nan_to_none(attribute_values)

    assert cleaned == [{"Individual Attribute_9": None} for _ in range(4)]


def test_nan_to_none_keeps_finite_values():
    attribute_values = [
        {"Individual Attribute_9": 1.5, "flag": True, "name": "x", "missing": None}
    ]

    cleaned = _nan_to_none(attribute_values)

    assert cleaned == [
        {"Individual Attribute_9": 1.5, "flag": True, "name": "x", "missing": None}
    ]
