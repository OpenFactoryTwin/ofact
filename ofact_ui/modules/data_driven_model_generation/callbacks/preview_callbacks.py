# callbacks/preview_callbacks.py
"""Callbacks for the DataFrame preview modal."""

from __future__ import annotations

import dash
from dash import Input, Output, State, no_update
from dash.exceptions import PreventUpdate

from ..dash_app import app


@app.callback(
    Output("mg-df-preview-modal", "style"),
    Output("mg-df-preview-table", "data"),
    Output("mg-df-preview-table", "columns"),
    Output("mg-df-preview-info", "children"),
    Input("mg-btn-show-df-preview", "n_clicks"),
    Input("mg-btn-close-df-preview", "n_clicks"),
    Input("mg-df-preview-backdrop", "n_clicks"),
    State("mg-tbl-col", "data"),
    State("mg-df-preview-modal", "style"),
    prevent_initial_call=True,
)
def toggle_preview_modal(
    open_clicks, close_clicks, backdrop_clicks, table_data, current_style
):
    """Open/close the preview modal and populate the table."""
    ctx = dash.callback_context
    if not ctx.triggered:
        raise PreventUpdate

    trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]

    # Close modal
    if trigger_id in ("mg-btn-close-df-preview", "mg-df-preview-backdrop"):
        return {"display": "none"}, no_update, no_update, no_update

    # Open modal
    if trigger_id == "mg-btn-show-df-preview":
        if not table_data:
            return (
                {"display": "block"},
                [],
                [],
                "No data available.",
            )

        # Build columns list for DataTable
        all_keys = list(dict.fromkeys(k for row in table_data for k in row.keys()))
        columns = [{"name": col, "id": col, "editable": True} for col in all_keys]

        n_rows = len(table_data)
        n_cols = len(all_keys)
        info_text = f"{n_rows} row(s) × {n_cols} column(s)"

        return {"display": "block"}, table_data, columns, info_text

    raise PreventUpdate


@app.callback(
    Output("mg-df-preview-table", "data", allow_duplicate=True),
    Output("mg-df-preview-table", "columns", allow_duplicate=True),
    Input("mg-df-preview-filter", "value"),
    State("mg-tbl-col", "data"),
    prevent_initial_call=True,
)
def filter_preview_table(filter_text, table_data):
    """Client-side column/value filter for the preview."""
    if not table_data:
        raise PreventUpdate

    all_keys = list(dict.fromkeys(k for row in table_data for k in row.keys()))

    if not filter_text or not filter_text.strip():
        columns = [{"name": c, "id": c, "editable": True} for c in all_keys]
        return table_data, columns

    query = filter_text.strip().lower()

    # Filter: show only columns whose name matches OR rows that contain the value
    matching_cols = [c for c in all_keys if query in c.lower()]

    # If columns match, show those columns with all rows
    if matching_cols:
        columns = [{"name": c, "id": c, "editable": True} for c in matching_cols]
        filtered_data = [{k: row.get(k) for k in matching_cols} for row in table_data]
        return filtered_data, columns

    # Otherwise: filter rows where any cell contains the search string
    columns = [{"name": c, "id": c, "editable": True} for c in all_keys]
    filtered_data = [
        row
        for row in table_data
        if any(query in str(v).lower() for v in row.values() if v is not None)
    ]
    return filtered_data, columns
