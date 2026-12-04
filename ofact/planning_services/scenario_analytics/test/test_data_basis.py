# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the references of the scenario analytics data basis.

``update_digital_twin_df`` copies each view's display value into the ``reference``
column. A data-driven generated model has integer Order Identifiers; with the
pandas string dtype the column must still take them (T-0178).

Usage example:
    pytest -q ofact/planning_services/scenario_analytics/test/test_data_basis.py
"""

import pandas as pd

from ofact.planning_services.scenario_analytics.data_basis import (
    ScenarioAnalyticsDataBase,
)

_VIEW_COLUMNS = [
    column
    for pair in ScenarioAnalyticsDataBase.reference_value_mapper
    for column in pair
]


def _references(*rows: dict) -> list:
    """``reference`` column after ``update_digital_twin_df`` for *rows*."""
    data_basis = object.__new__(ScenarioAnalyticsDataBase)
    frame = pd.DataFrame([{c: None for c in _VIEW_COLUMNS} | row for row in rows])
    data_basis.process_execution_df = frame
    data_basis.process_execution_resource_df = pd.DataFrame()
    data_basis.process_execution_part_df = pd.DataFrame()
    data_basis.process_execution_order_df = pd.DataFrame()
    data_basis.order_df = pd.DataFrame()
    data_basis.update_digital_twin_df()
    return data_basis.digital_twin_df["reference"].tolist()


def test_string_order_identifier_becomes_the_reference():
    assert _references({"Order ID": 1, "Order Identifier": "O-799"}) == ["O-799"]


def test_integer_order_identifier_becomes_the_reference():
    assert _references({"Order ID": 1, "Order Identifier": 799}) == [799]


def test_process_name_becomes_the_reference():
    assert _references({"Process ID": 10, "Process Name": "paint"}) == ["paint"]


def test_row_without_a_view_keeps_the_blank_reference():
    assert _references({"Order ID": 1, "Order Identifier": 799}, {}) == [799, " "]
