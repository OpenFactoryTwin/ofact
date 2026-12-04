# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# callbacks/view_callbacks.py
"""View state callbacks: tab/sub-tab switching and content visibility."""

import dash
from dash import Input, Output

from ..dash_app import app

# store-view values:
#   "pipeline"    → DAG editor
#   "col-mapping" → Column Mapping
#   "control"     → Control tab


@app.callback(
    Output("mg-store-view", "data"),
    Input("mg-btn-tab-state", "n_clicks"),
    Input("mg-btn-tab-control", "n_clicks"),
    Input("mg-btn-subtab-dag", "n_clicks"),
    Input("mg-btn-subtab-table", "n_clicks"),
    prevent_initial_call=True,
)
def switch_view(*_):
    triggered = dash.ctx.triggered_id
    if triggered == "mg-btn-tab-control":
        return "control"
    if triggered == "mg-btn-subtab-table":
        return "col-mapping"
    return "pipeline"


@app.callback(
    Output("mg-view-pipeline", "style"),
    Output("mg-view-col-mapping", "style"),
    Output("mg-view-control", "style"),
    Input("mg-store-view", "data"),
)
def toggle_view(view: str):
    show, hide = {"display": "block"}, {"display": "none"}
    return (
        show if view == "pipeline" else hide,
        show if view == "col-mapping" else hide,
        show if view == "control" else hide,
    )


@app.callback(
    Output("mg-btn-tab-state", "className"),
    Output("mg-btn-tab-control", "className"),
    Input("mg-store-view", "data"),
)
def update_tab_styles(view: str):
    state_views = ("pipeline", "col-mapping")
    return (
        "mg-tab-active" if view in state_views else "mg-tab-inactive",
        "mg-tab-active" if view == "control" else "mg-tab-inactive",
    )


@app.callback(
    Output("mg-btn-subtab-dag", "className"),
    Output("mg-btn-subtab-table", "className"),
    Input("mg-store-view", "data"),
)
def update_subtab_styles(view: str):
    return (
        "mg-subtab-active" if view == "pipeline" else "mg-subtab-inactive",
        "mg-subtab-active" if view == "col-mapping" else "mg-subtab-inactive",
    )


@app.callback(
    Output("mg-generation-subtab-bar", "style"),
    Input("mg-store-view", "data"),
    Input("mg-store-filepath", "data"),
)
def toggle_subtab_bar(view: str, filepath: str):
    # No project loaded → always hidden
    if not filepath or not str(filepath).strip():
        return {"display": "none"}
    # Control tab active → no Generation sub-tabs. Every state view keeps a
    # visible way back to the pipeline sub-tab (the factory-layout view that
    # run-13 defect 2 was about was removed with the Step Results Layout tab)
    if view == "control":
        return {"display": "none"}
    return {
        "display": "flex",
        "gap": "0",
        "paddingLeft": "8px",
        "borderBottom": "1px solid #dce1e7",
        "backgroundColor": "#fafbfc",
    }


# ── Moved from gen_node_callbacks.py ──────────────────────────────────────────
# Manages top-level content visibility → belongs with the other view-state
# callbacks, not with the "general building blocks" domain logic.


@app.callback(
    Output("mg-pipeline-empty-state", "style"),
    Output("mg-pipeline-empty-state", "children"),
    Output("mg-pipeline-main-content", "style"),
    Output("mg-main-tab-bar", "style"),
    Output("mg-manual-nav-grid", "style"),
    Output("mg-msg-pipeline-init", "style"),
    Output("mg-dd-header", "style"),
    Input("mg-store-filepath", "data"),
    Input("mg-store-model-creation-mode", "data"),
    prevent_initial_call=False,
)
def update_content_visibility(filepath: str, mode: str):
    """Show main content only for a loaded config on the data-driven path.

    The sixth output hides the ``mg-msg-pipeline-init`` status line in
    manual mode: the shared Manually header then supplies the status
    line, and the dead MG status row would only push the grid down.

    The seventh output hides the DD-MG header (title, project picker,
    Factotum) in manual mode: the embedded Manually header of the nav
    grid replaces it as the one and only first row (same layout as the
    standalone Manually page).
    """
    _EMPTY_SHOW = {
        "display": "flex",
        "alignItems": "center",
        "justifyContent": "center",
        "height": "55vh",
        "fontSize": "22px",
        "fontWeight": "600",
        "color": "#b0b8c4",
        "letterSpacing": "0.3px",
    }
    _EMPTY_HIDE = {"display": "none"}
    _MAIN_SHOW = {"position": "relative", "minHeight": "400px"}
    _MAIN_HIDE = {"display": "none"}
    _TAB_SHOW = {
        "display": "flex",
        "gap": "2px",
        "paddingLeft": "4px",
        "borderBottom": "2px solid #2c3e50",
        "marginTop": "10px",
    }
    _TAB_HIDE = {"display": "none"}
    _NAV_SHOW = {"display": "block"}
    _NAV_HIDE = {"display": "none"}
    _MSG_SHOW = {"fontSize": "13px", "minHeight": "20px", "marginBottom": "8px"}
    _MSG_HIDE = {"display": "none"}
    _HEADER_SHOW = {"display": "block"}
    _HEADER_HIDE = {"display": "none"}

    if mode == "from_data" and filepath and str(filepath).strip():
        return (
            _EMPTY_HIDE,
            "",
            _MAIN_SHOW,
            _TAB_SHOW,
            _NAV_HIDE,
            _MSG_SHOW,
            (_HEADER_SHOW),
        )

    if mode == "manual":
        return (
            _EMPTY_HIDE,
            "",
            _MAIN_HIDE,
            _TAB_HIDE,
            _NAV_SHOW,
            _MSG_HIDE,
            (_HEADER_HIDE),
        )

    hints = {
        "from_data": "📊  Select or create a pipeline configuration above.",
    }
    return (
        _EMPTY_SHOW,
        hints.get(mode, "Select a project folder to get started."),
        _MAIN_HIDE,
        _TAB_HIDE,
        _NAV_HIDE,
        _MSG_SHOW,
        _HEADER_SHOW,
    )
