# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the Table View column-mapping headers.

The "class" header is displayed as "MODEL CLASS" while the column id stays
"class" — the data key that saved YAMLs, copilot proposals and the mapper
share. Every other header keeps its group + id naming. Headers of columns
with an info text (info_label) carry the info marker.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_col_table_labels.py
"""

import pandas as pd

from ofact_ui.modules.data_driven_model_generation.utils.dataframe_utils import (
    INFO_MARKER,
    build_col_columns,
)


def test_class_column_shows_the_model_class_header():
    cols = build_col_columns(pd.DataFrame(columns=["source", "class"]))

    class_col = next(c for c in cols if c["id"] == "class")

    assert class_col["name"] == ["Mapping", f"MODEL CLASS{INFO_MARKER}"]
    assert class_col["editable"] is True
    assert class_col["presentation"] == "dropdown"


def test_other_headers_keep_group_and_id_naming():
    cols = build_col_columns(pd.DataFrame(columns=["external", "attribute"]))

    assert [c["name"] for c in cols] == [
        ["Input", f"external{INFO_MARKER}"],
        ["Mapping", f"attribute{INFO_MARKER}"],
    ]
