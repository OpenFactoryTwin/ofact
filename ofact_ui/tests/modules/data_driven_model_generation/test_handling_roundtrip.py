# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is a round-trip test module for the special_handling cell format.

The column table stores the token list of one mapping row as one cell
string. Parameterized tokens (``{"EXTRACT_VALUE": {...}}``, ADR 0014)
must survive the cell format unchanged so the yml keeps a working rule
after "Add as mapping row" → "Save" in the UI.

Usage:
    pytest ofact_ui/tests/modules/data_driven_model_generation -q
"""

from modules.data_driven_model_generation.utils.dataframe_utils import (
    format_handling,
    parse_handling,
)

_EXTRACT = {
    "EXTRACT_VALUE": {
        "name": "diameter_mm",
        "pattern": r"[øØ⌀]\s*(\d+)",
        "type": "float",
        "occurrence": "max",
    }
}


def test_bare_tokens_keep_the_legacy_comma_format():
    assert format_handling(["ffill", "dropna"]) == "ffill, dropna"
    assert parse_handling("ffill, dropna") == ["ffill", "dropna"]


def test_parameterized_token_round_trips_through_the_cell():
    cell = format_handling([_EXTRACT])

    assert parse_handling(cell) == [_EXTRACT]


def test_mixed_bare_and_parameterized_tokens_round_trip():
    tokens = ["ffill", _EXTRACT]

    cell = format_handling(tokens)

    assert parse_handling(cell) == tokens


def test_saved_yml_list_with_dict_entries_survives_the_load():
    assert parse_handling([_EXTRACT]) == [_EXTRACT]


def test_empty_and_missing_cells_yield_no_tokens():
    assert format_handling([]) is None
    assert parse_handling(None) == []
    assert parse_handling("nan") == []


def test_a_row_set_to_the_generic_resource_shows_the_subtype_classification():
    from ofact_ui.modules.data_driven_model_generation.utils.dataframe_utils import (
        handling_tokens,
        with_resource_classification,
    )

    rows = with_resource_classification(
        [
            {"class": "RESOURCE", "special_handling": "ffill"},
            {"class": "STATIONARY_RESOURCE", "special_handling": None},
        ]
    )

    assert handling_tokens(rows[0]) == [
        "ffill",
        {"CLASSIFY_SUBTYPE": {"interactive": True}},
    ]
    assert rows[0]["special_handling"] == "ffill, CLASSIFY_SUBTYPE"
    assert handling_tokens(rows[1]) == []


def test_a_generic_resource_with_its_classification_changes_nothing():
    from ofact_ui.modules.data_driven_model_generation.utils.dataframe_utils import (
        with_resource_classification,
    )

    rows = [{"class": "RESOURCE", "special_handling": "CLASSIFY_SUBTYPE"}]

    assert with_resource_classification(rows) is None


def test_a_newly_selected_subtype_classification_is_interactive():
    from ofact_ui.modules.data_driven_model_generation.callbacks.column_callbacks import (
        merge_handling_tokens,
    )

    tokens = merge_handling_tokens(["ffill"], ["ffill", "CLASSIFY_SUBTYPE"])

    assert tokens == ["ffill", {"CLASSIFY_SUBTYPE": {"interactive": True}}]


def test_an_existing_subtype_classification_keeps_its_form():
    from ofact_ui.modules.data_driven_model_generation.callbacks.column_callbacks import (
        merge_handling_tokens,
    )

    bare = merge_handling_tokens(["CLASSIFY_SUBTYPE"], ["CLASSIFY_SUBTYPE"])
    off = {"CLASSIFY_SUBTYPE": {"interactive": False}}
    kept = merge_handling_tokens([off], ["CLASSIFY_SUBTYPE"])

    assert bare == ["CLASSIFY_SUBTYPE"]
    assert kept == [off]
