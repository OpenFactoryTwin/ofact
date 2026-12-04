# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the Data Sources panel visibility rule.

The panel below the DAG is only visible while sources are being worked on:
no source exists yet, or a source node (label box, Adapter, stage nodes) is
selected. General nodes and an untouched selection hide it. Importing the
module also registers all callbacks, so collection doubles as an
app-import smoke test (same pattern as ``test_source_upload.py``).

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_src_panel_visibility.py
"""

from ofact_ui.modules.data_driven_model_generation.callbacks.source_callbacks import (
    toggle_src_panel,
)

_SHOWING = {"display": "block"}
_HIDDEN = {"display": "none"}

_SRC_ROW = {"source": "orders", "path": "data/orders.xlsx"}
_GEN_ROW = {"source": "", "path": ""}


def test_panel_shows_when_no_source_exists_and_nothing_is_selected():
    assert toggle_src_panel(None, []) == _SHOWING


def test_panel_shows_when_no_source_exists_even_on_a_general_node():
    assert toggle_src_panel("ObjectsCollection", [_GEN_ROW]) == _SHOWING


def test_empty_source_names_do_not_count_as_a_source():
    rows = [{"source": "nan"}, {"source": ""}, {"source": None}]
    assert toggle_src_panel("StateModelCreation", rows) == _SHOWING


def test_panel_shows_when_the_source_label_node_is_selected():
    assert toggle_src_panel("source", [_SRC_ROW]) == _SHOWING


def test_panel_shows_when_the_adapter_node_is_selected():
    assert toggle_src_panel("Adapter", [_SRC_ROW]) == _SHOWING


def test_panel_shows_when_a_stage_node_is_selected():
    for node in ("RawPreprocessing", "Standardization", "Preprocessing"):
        assert toggle_src_panel(node, [_SRC_ROW]) == _SHOWING


def test_panel_hides_when_sources_exist_and_nothing_is_selected():
    assert toggle_src_panel(None, [_SRC_ROW]) == _HIDDEN


def test_panel_hides_when_a_general_node_is_selected():
    for node in ("Aggregation", "ObjectsCollection", "StateModelCreation"):
        assert toggle_src_panel(node, [_SRC_ROW]) == _HIDDEN
