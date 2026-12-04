# This file was developed with AI assistance.
"""DataTable factory functions."""

from __future__ import annotations

import pandas as pd
from dash import dash_table

from ofact.env.data_integration.config import ADAPTER_TYPES
from styles import BASE_COND, TBL
from ..file_io.yaml_io import SOURCE_TABLE_COLS
from ..utils.dataframe_utils import (
    COLUMN_INFO,
    HANDLING_FULL_KEY,
    SRC_COLUMN_INFO,
    build_col_columns,
    build_col_dropdown,
    build_header_tooltips,
    build_tooltip_data,
    info_label,
    note_styles,
    to_records,
    to_records_col,
)


def sources_table(tid: str, df: pd.DataFrame) -> dash_table.DataTable:
    # Only the display columns become DataTable cells; the stage values
    # (Standardization, Preprocessing, …) ride along in the row records.
    shown = [c for c in df.columns if c in SOURCE_TABLE_COLS]
    columns = [
        {
            "name": info_label(c, SRC_COLUMN_INFO),
            "id": c,
            "editable": True,
            **({"presentation": "dropdown"} if c == "Adapter" else {}),
        }
        for c in shown
    ]
    return dash_table.DataTable(
        id=tid,
        columns=columns,
        data=to_records(df),
        dropdown={
            "Adapter": {
                "options": [{"label": v, "value": v} for v in ADAPTER_TYPES],
                "clearable": True,
            }
        },
        tooltip_header=build_header_tooltips(shown, SRC_COLUMN_INFO),
        **TBL,
    )


def simple_table(tid: str, df: pd.DataFrame) -> dash_table.DataTable:
    return dash_table.DataTable(
        id=tid,
        columns=[{"name": c, "id": c, "editable": True} for c in df.columns],
        data=to_records(df),
        **TBL,
    )


def grouped_table(tid: str, df: pd.DataFrame) -> dash_table.DataTable:
    records = to_records_col(df)
    visible_cols = [c for c in df.columns if c != HANDLING_FULL_KEY]
    return dash_table.DataTable(
        id=tid,
        columns=build_col_columns(df),
        data=records,
        dropdown=build_col_dropdown(df),
        merge_duplicate_headers=True,
        **{
            **TBL,
            "fixed_columns": {"headers": True, "data": 2},  # source + external
            "style_table": {
                **TBL.get("style_table", {}),
                "minWidth": "100%",
                "overflowX": "auto",
            },
            "tooltip_data": build_tooltip_data(records),
            "tooltip_header": build_header_tooltips(visible_cols, COLUMN_INFO),
            "style_data_conditional": BASE_COND + note_styles(records),
        },
    )
