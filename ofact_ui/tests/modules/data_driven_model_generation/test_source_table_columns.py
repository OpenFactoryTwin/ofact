# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the hidden stage columns of the sources table.

The Data Sources table shows only the display columns (general group plus
skiprows); the stage fields (Standardization, Preprocessing)
stay in the row records where the DAG sublabels, the inline stage editors and
the pipeline defaults read them. Importing the module also registers all
callbacks, so collection doubles as an app-import smoke test (same pattern as
``test_source_upload.py``).

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_source_table_columns.py
"""

import pandas as pd

from ofact.env.data_integration.config import SRC_COLS, SRC_COL_GROUPS
from ofact_ui.modules.data_driven_model_generation.file_io.yaml_io import (
    SOURCE_TABLE_COLS,
)
from ofact_ui.modules.data_driven_model_generation.ui.tables import sources_table

_STAGE_FIELDS = SRC_COL_GROUPS["stage_fields"]


def test_source_table_cols_exclude_the_stage_fields():
    for stage in _STAGE_FIELDS:
        assert stage not in SOURCE_TABLE_COLS


def test_source_table_cols_keep_the_display_groups():
    expected = SRC_COL_GROUPS["general"] + SRC_COL_GROUPS["Excel Adapter"]

    assert SOURCE_TABLE_COLS == expected


def test_sources_table_hides_stage_columns_but_keeps_their_values():
    df = pd.DataFrame(
        [
            {
                "source": "orders",
                "Standardization": "EventLogStandardization",
                "Preprocessing": "Preprocessing",
            }
        ],
        columns=SRC_COLS,
    )

    table = sources_table("mg-tbl-src", df)

    shown_ids = [c["id"] for c in table.columns]
    assert all(stage not in shown_ids for stage in _STAGE_FIELDS)
    assert all(c in shown_ids for c in SOURCE_TABLE_COLS)
    assert table.data[0]["Standardization"] == "EventLogStandardization"
    assert table.data[0]["Preprocessing"] == "Preprocessing"


def test_load_sources_still_returns_the_stage_fields():
    from ofact_ui.modules.data_driven_model_generation.file_io.yaml_io import (
        load_sources,
    )

    df = load_sources("")

    assert all(stage in df.columns for stage in _STAGE_FIELDS)
