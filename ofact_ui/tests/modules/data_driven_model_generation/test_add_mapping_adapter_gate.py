# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the Adapter gate of the Add Mapping action.

The external columns of a source are known only after its Adapter step ran
(step_result_callbacks fills mg-store-adapter-columns from the raw logs), so
adding a mapping row before that is blocked with a hint, and
set_external_columns_hint shows the same state below the mapping toolbar as
soon as a source is selected. Importing the module also registers all
callbacks, so collection doubles as an app-import smoke test (same pattern as
``test_source_upload.py``).

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_add_mapping_adapter_gate.py
"""

from ofact_ui.modules.data_driven_model_generation.callbacks.column_callbacks import (
    add_mapping,
    set_external_columns_hint,
)

_ARGS = (1, "orders", "product", None, "PROCESS", None, ["mg"], ["di"], None, [], None)


def test_mapping_is_added_when_the_adapter_ran_for_the_source():
    result = add_mapping(*_ARGS, {"orders": ["product", "quantity"]})

    assert len(result[0]) == 1
    assert result[0][0]["source"] == "orders"
    assert result[0][0]["external"] == "product"
    assert result[7] == ""


def test_the_selected_source_survives_the_add():
    """The preview and further mappings keep the source (user, 2026-11-19)."""
    result = add_mapping(*_ARGS, {"orders": ["product", "quantity"]})

    assert result[1] == "orders"


def test_mapping_is_blocked_when_the_adapter_has_not_run():
    result = add_mapping(*_ARGS, None)

    assert result[0] == []  # no row appended
    assert result[1] == "orders"  # user input is preserved
    assert "execute the Adapter" in result[7].children


def test_mapping_is_blocked_when_the_adapter_ran_for_other_sources_only():
    result = add_mapping(*_ARGS, {"other_source": ["product"]})

    assert result[0] == []
    assert "execute the Adapter" in result[7].children


def test_mapping_is_blocked_when_no_source_is_selected():
    result = add_mapping(
        1, None, "product", None, None, None, [], [], None, [], None, {}
    )

    assert result[0] == []
    assert "select a source" in result[7].children


# ── Panel hint below the mapping toolbar ─────────────────────────────────────


def test_hint_asks_to_execute_the_adapter_when_columns_are_missing():
    hint = set_external_columns_hint("orders", {})

    assert "execute the Adapter" in hint.children
    assert "orders" in hint.children


def test_hint_asks_to_execute_the_adapter_for_other_sources_only():
    hint = set_external_columns_hint("orders", {"other_source": ["product"]})

    assert "execute the Adapter" in hint.children


def test_hint_confirms_available_columns_after_the_adapter_ran():
    hint = set_external_columns_hint("orders", {"orders": ["product", "quantity"]})

    assert "2 external columns" in hint.children
    assert "Adapter executed" in hint.children


def test_hint_names_one_single_column_correctly():
    hint = set_external_columns_hint("orders", {"orders": ["product"]})

    assert "1 external column " in hint.children


def test_hint_is_empty_without_a_selected_source():
    assert set_external_columns_hint(None, {"orders": ["product"]}) == ""
