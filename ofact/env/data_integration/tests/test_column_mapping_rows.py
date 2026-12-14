# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the editor rows the column mapping proposes.

A row whose class only repeats the object its attribute belongs to keeps the
class empty, like the stored pipeline specs. A classified source gets every
column the rules match, even if they match only a part.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_column_mapping_rows.py
"""

from pathlib import Path

import pytest

from ofact.env.data_integration.integration_assistant.core.column_mapping import (
    propose_columns,
)

_T_SHIRT_INITIAL = (
    Path(__file__).parents[4] / "projects/t_shirt/data/ocel/initial/executions.xlsx"
)


@pytest.fixture(scope="module")
def rows_by_column():
    suggestion = propose_columns(
        _T_SHIRT_INITIAL,
        source="executions",
        classification="OCEL - Executions",
        use_llm=False,
    )
    return {row["external"]: row for row in suggestion.rows}


@pytest.mark.parametrize("column", ["Start Time", "End Time", "Resulting Quality"])
def test_an_attribute_of_the_process_execution_gets_no_class(rows_by_column, column):
    assert rows_by_column[column]["class"] is None


def test_an_attribute_keeps_the_class_of_the_referenced_object(rows_by_column):
    row = rows_by_column["Destination Resource"]

    assert (row["class"], row["attribute"]) == ("STATIONARY_RESOURCE", "DESTINATION")


def test_the_process_execution_column_keeps_its_class(rows_by_column):
    assert rows_by_column["Process Execution ID"]["class"] == "PROCESS_EXECUTION"


def test_a_classified_order_source_gets_the_columns_the_rules_match():
    suggestion = propose_columns(
        _T_SHIRT_INITIAL.with_name("orders.xlsx"),
        source="orders",
        classification="OCEL - Order",
        use_llm=False,
    )

    assert {row["external"] for row in suggestion.rows} >= {"Customer", "Feature 0"}


@pytest.mark.parametrize(
    "column, attribute",
    [
        ("Order Date", "ORDER_DATE"),
        ("Release Date", "RELEASE_DATE_ACTUAL"),
        ("Delivery Date Planned", "DELIVERY_DATE_PLANNED"),
        ("Delivery Date Actual", "DELIVERY_DATE_ACTUAL"),
        ("Product Class", "PRODUCT_CLASSES"),
    ],
)
def test_an_order_column_gets_its_order_attribute(column, attribute):
    suggestion = propose_columns(
        _T_SHIRT_INITIAL.with_name("orders.xlsx"),
        source="orders",
        classification="OCEL - Order",
        use_llm=False,
    )
    row = next(row for row in suggestion.rows if row["external"] == column)

    assert (row["class"], row["attribute"]) == (None, attribute)
