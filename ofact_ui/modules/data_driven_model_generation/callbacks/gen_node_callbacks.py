"""General building-block callbacks: add, save, DAG update."""

from __future__ import annotations

import dash
from dash import Input, Output, State, no_update

from ofact.env.data_integration.config import GENERAL_COLS, PIPELINE_CONFIG_PATH
from ofact_ui.modules.shared import unsaved
from ofact_ui.modules.shared.state.store import STORE_DIRTY, STORE_SAVE_REQUEST
from ..dash_app import app
from ..file_io.yaml_io import df_to_yaml_records, load_full_config, save_full_config
from ..ui.components import err, no_path_warning, ok
from ..utils.dataframe_utils import from_records

_GEN_COL_PMU = "Process Model Update"  # col value that identifies the PMU node


# ── Add row ───────────────────────────────────────────────────────────────────


@app.callback(
    Output("mg-tbl-gen", "data"),
    Input("mg-btn-add-gen", "n_clicks"),
    State("mg-tbl-gen", "data"),
    State("mg-tbl-gen", "columns"),
    prevent_initial_call=True,
)
def add_gen(_, rows, cols):
    return list(rows or []) + [{c["id"]: None for c in cols}]


# ── Save table ────────────────────────────────────────────────────────────────


@app.callback(
    Output("mg-msg-gen", "children"),
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
    Input("mg-btn-save-gen", "n_clicks"),
    # ADR 0049: the popup's "Save" requests this flow
    Input(STORE_SAVE_REQUEST, "data"),
    State("mg-tbl-gen", "data"),
    State("mg-tbl-gen", "columns"),
    State("mg-store-filepath", "data"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def save_gen(_, request, data, cols, filepath, dirty):
    dirty_key = "mg-btn-save-gen"
    # ADR 0049: idle on a renderer page-mount (no click, no popup request)
    if unsaved.is_mount_fire(_, request):
        raise dash.exceptions.PreventUpdate
    # ADR 0049: idle when the popup requested another surface's save, not ours
    if unsaved.requested_keys(request) and dirty_key not in unsaved.requested_keys(
        request
    ):
        raise dash.exceptions.PreventUpdate
    try:
        path = filepath or PIPELINE_CONFIG_PATH
        if not path:
            return no_path_warning(), no_update, no_update
        df = from_records(data, [c["id"] for c in cols])
        cfg = load_full_config(path)
        cfg["general"] = (
            df_to_yaml_records(df)[0] if len(df) else {c: None for c in GENERAL_COLS}
        )
        save_full_config(path, cfg)
        # ADR 0049: saved — the surface is clean, the request is acknowledged
        return (
            ok("General saved."),
            unsaved.mark_clean(dirty, dirty_key),
            unsaved.request_done(request, dirty_key),
        )
    except Exception as exc:
        return err(exc), no_update, no_update


# ── Toggle + populate Process Time Model fields ───────────────────────────────
# Fires whenever the user clicks a general DAG node (store-dag-gen-col changes).
# Shows the two PT-model inputs only for ProcessModelUpdate —
# same pattern as toggle_skiprows_visibility for the Excel adapter.


@app.callback(
    Output("mg-div-gen-process-time-model-fields", "style"),
    Output("mg-edit-gen-distribution-type", "value"),
    Output("mg-edit-gen-outlier-handling", "value"),
    Input("mg-store-dag-gen-col", "data"),
    State("mg-store-filepath", "data"),
    prevent_initial_call=True,
)
def toggle_process_time_model_fields(gen_col, filepath):
    _HIDE = {"display": "none"}
    _SHOW = {"display": "block", "marginTop": "4px"}

    if gen_col != _GEN_COL_PMU:
        return _HIDE, no_update, no_update

    dist_type = None
    outlier_handling = None

    if filepath:
        try:
            gen = (load_full_config(filepath) or {}).get("general") or {}

            dt = gen.get("process_time_distribution_type")
            if dt not in (None, "None", "nan", "NaN", "", float("nan")):
                dist_type = str(dt)

            oh = gen.get("process_time_outlier_handling")
            if oh is True or str(oh).lower() == "true":
                outlier_handling = "true"
            elif oh is False or str(oh).lower() == "false":
                outlier_handling = "false"
            # else: remains None → dropdown shows placeholder
        except Exception:
            pass

    return _SHOW, dist_type, outlier_handling


# ── Update general node from DAG edit panel ───────────────────────────────────


@app.callback(
    Output("mg-tbl-gen", "data", allow_duplicate=True),
    Output("mg-msg-dag-gen", "children"),
    # ADR 0049: "Update" persists the whole general row — success is a save
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Input("mg-btn-update-dag-gen", "n_clicks"),
    State("mg-store-dag-gen-col", "data"),
    State("mg-tbl-gen", "data"),
    State("mg-edit-gen-class", "value"),
    State("mg-edit-gen-distribution-type", "value"),
    State("mg-edit-gen-outlier-handling", "value"),
    State("mg-store-filepath", "data"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def update_gen_from_dag(
    _,
    gen_col,
    gen_data,
    class_val,
    dist_type,
    outlier_handling,
    filepath,
    dirty,
):
    if _ is None:
        # ADR 0049: renderer page-mount fires every guard writer with the
        # button's layout default; the session ``mg-store-dag-gen-col``
        # outlives the remount, so its value alone is no user action
        raise dash.exceptions.PreventUpdate
    if not gen_col:
        raise dash.exceptions.PreventUpdate

    data = list(gen_data or [])
    if not data:
        data = [{c: None for c in GENERAL_COLS}]
    data[0] = {**data[0], gen_col: (class_val.strip() or None) if class_val else None}

    try:
        path = filepath or PIPELINE_CONFIG_PATH
        if not path:
            return data, no_path_warning(), no_update

        cfg = load_full_config(path)
        cfg["general"] = data[0]

        # Persist Process Time Model settings when editing ProcessModelUpdate
        if gen_col == _GEN_COL_PMU:
            cfg["general"]["process_time_distribution_type"] = (
                dist_type or None  # None when dropdown is cleared
            )
            if outlier_handling == "true":
                cfg["general"]["process_time_outlier_handling"] = True
            elif outlier_handling == "false":
                cfg["general"]["process_time_outlier_handling"] = False
            else:
                cfg["general"]["process_time_outlier_handling"] = None

        save_full_config(path, cfg)
        # ADR 0049: persisted — the surface is clean, no popup needed
        return (
            data,
            ok(f"'{gen_col}' updated and saved."),
            unsaved.mark_clean(dirty, "mg-btn-save-gen"),
        )
    except Exception as exc:
        return data, err(exc), no_update


# ── Unsaved-changes guard, general surface (ADR 0049) ─────────────────────────


@app.callback(
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Input("mg-tbl-gen", "data_timestamp"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def watch_gen_surface(_timestamp, dirty):
    """Mark the general surface dirty on a user cell edit (ADR 0049).

    ``data_timestamp`` bumps only on client-side edits, so file loads and
    the save flush never re-dirty the surface. A renderer page-mount fires
    this watch with the layout default (``None``) — not a user edit.
    """
    if _timestamp is None:
        # renderer page-mount: value-less fire
        raise dash.exceptions.PreventUpdate
    return unsaved.mark_dirty(dirty, "mg-btn-save-gen")


# Adding a row is a server-side write the table timestamp cannot see — the
# button marks the surface directly (ADR 0049)
unsaved.register_button_watch(app, "mg-btn-add-gen", "mg-btn-save-gen")
