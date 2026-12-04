# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""Tests for TablePreparation._prepare_entity_frames origin/destination id collection.

This file is a unit test module for the NaN handling of the collected ids.
Usage: pytest ofact/env/data_integration/tests/test_table_preparation.py
"""

import numpy as np
import pandas as pd

from ofact.env.data_integration.generation_and_integration.collection_context import (
    CollectionContext,
)
from ofact.env.data_integration.generation_and_integration.table_preparation import (
    TablePreparation,
)


def _make_preparation(df: pd.DataFrame) -> TablePreparation:
    """TablePreparation on a context whose mappings are empty, wired for origin/destination."""
    ctx = CollectionContext(source_name="TestSource")
    ctx.df = df
    ctx._col_origin = "Origin Resource"
    ctx._col_destination = "Destination Resource"
    return TablePreparation(ctx, [])


def _make_df() -> pd.DataFrame:
    """Event log frame with valid and empty origin/destination cells (e.g. customer delivery)."""
    return pd.DataFrame(
        {
            "Origin Resource": [
                "main_warehouse_w",
                "main_warehouse_w",
                "body_kit_ws",
            ],
            "Destination Resource": ["body_kit_ws", np.nan, "painting_ws"],
        }
    )


def test_origin_destination_ids_contain_no_nan():
    """Empty origin/destination cells do not surface as NaN ids."""
    preparation = _make_preparation(_make_df())
    preparation._prepare_entity_frames()
    ctx = preparation.ctx
    assert not any(pd.isna(id) for id in ctx._origin_resource_ids)
    assert not any(pd.isna(id) for id in ctx._destination_resource_ids)


def test_origin_destination_ids_keep_valid_values():
    """Non-empty origin/destination cells are collected as ids, no true id is lost."""
    preparation = _make_preparation(_make_df())
    preparation._prepare_entity_frames()
    ctx = preparation.ctx
    assert set(ctx._origin_resource_ids) == {
        "main_warehouse_w",
        "body_kit_ws",
    }
    assert set(ctx._destination_resource_ids) == {"body_kit_ws", "painting_ws"}


def test_origin_destination_all_empty_yields_empty_id_lists():
    """A column that is empty in every row yields an empty id list."""
    df = pd.DataFrame(
        {
            "Origin Resource": [np.nan, np.nan],
            "Destination Resource": [np.nan, np.nan],
        }
    )
    preparation = _make_preparation(df)
    preparation._prepare_entity_frames()
    ctx = preparation.ctx
    assert ctx._origin_resource_ids == []
    assert ctx._destination_resource_ids == []


# ---------- ADR 0033: located resource columns are no participating resources ----------


def _with_resource_columns() -> TablePreparation:
    df = pd.DataFrame(
        {
            "Execution'_11": [1],
            "StationaryResource'_15": ["main_part_agv3_nsr"],
            "StationaryResource'_origin_30": ["main_warehouse_w"],
            "StationaryResource'_destination_31": ["main_part_agv3_nsr"],
            "StationaryResource'_main_resource_32": ["main_part_agv3_nsr"],
        }
    )
    preparation = TablePreparation(CollectionContext(source_name="TestSource"), [])
    preparation._set_initial_settings(event_log_df=df)
    return preparation


def test_origin_destination_and_main_resource_are_no_participating_resources():
    preparation = _with_resource_columns()
    assert preparation.ctx.resource_id_columns == ["StationaryResource'_15"]


def test_main_resource_column_is_found():
    preparation = _with_resource_columns()
    assert preparation.ctx._col_main_resource == "StationaryResource'_main_resource_32"


def test_main_resource_ids_contain_no_nan():
    preparation = _make_preparation(_make_df())
    preparation.ctx.df["Main Resource"] = ["main_part_agv3_nsr", np.nan, "body_kit_ws"]
    preparation.ctx._col_main_resource = "Main Resource"
    preparation._prepare_entity_frames()
    assert set(preparation.ctx._main_resource_ids) == {
        "main_part_agv3_nsr",
        "body_kit_ws",
    }
