# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the header info of the Table View tables.

Every column header of the Column Mapping and Data Sources tables carries a
small info marker; hovering the header shows the tooltip_header with what
belongs in the column. The texts follow the DataEntryMapping reference
(generation_and_integration/README.md) and the building-blocks group map.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_col_table_header_info.py
"""

import pandas as pd

from ofact_ui.modules.data_driven_model_generation.file_io.yaml_io import (
    DEFAULT_COL_ORDER,
    SOURCE_TABLE_COLS,
)
from ofact_ui.modules.data_driven_model_generation.ui.tables import (
    grouped_table,
    sources_table,
)
from ofact_ui.modules.data_driven_model_generation.utils.dataframe_utils import (
    COLUMN_INFO,
    INFO_MARKER,
    SRC_COLUMN_INFO,
    build_header_tooltips,
    info_label,
)


def test_every_column_mapping_column_has_an_info_text():
    assert set(DEFAULT_COL_ORDER) <= set(COLUMN_INFO)


def test_every_sources_table_column_has_an_info_text():
    assert set(SOURCE_TABLE_COLS) <= set(SRC_COLUMN_INFO)


def test_info_label_adds_the_marker_only_for_info_columns():
    assert info_label("external", COLUMN_INFO) == f"external{INFO_MARKER}"
    assert info_label("class", COLUMN_INFO, "MODEL CLASS") == (
        f"MODEL CLASS{INFO_MARKER}"
    )
    assert info_label("unknown", COLUMN_INFO) == "unknown"


def test_header_tooltips_carry_markdown_info_per_column():
    tooltips = build_header_tooltips(["external", "unknown", "class"], COLUMN_INFO)

    assert set(tooltips) == {"external", "class"}
    assert tooltips["external"] == {
        "value": COLUMN_INFO["external"],
        "type": "markdown",
    }


def test_grouped_table_headers_carry_the_info_marker_and_tooltip():
    df = pd.DataFrame(columns=["source", "external", "class"])
    table = grouped_table("mg-tbl-col", df)

    leaf_names = [c["name"][1] for c in table.columns]
    assert all(name.endswith(INFO_MARKER) for name in leaf_names)
    assert set(table.tooltip_header) == {"source", "external", "class"}
    assert table.tooltip_header["class"]["type"] == "markdown"


def test_sources_table_headers_carry_the_info_marker_and_tooltip():
    df = pd.DataFrame(columns=SOURCE_TABLE_COLS)
    table = sources_table("mg-tbl-src", df)

    names = [c["name"] for c in table.columns]
    assert all(name.endswith(INFO_MARKER) for name in names)
    assert set(table.tooltip_header) == set(SOURCE_TABLE_COLS)
    adapter = next(c for c in table.columns if c["id"] == "Adapter")
    assert adapter["presentation"] == "dropdown"
