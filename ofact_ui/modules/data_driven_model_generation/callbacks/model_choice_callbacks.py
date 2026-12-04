# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Model-creation choice: manual vs. data-driven, asked after project selection.

Example: browse project -> inline choice card -> "manual" (empty screen) | "from_data" (config picker)
"""

from __future__ import annotations

from pathlib import Path

import dash
from dash import Input, Output, State
from dash.exceptions import PreventUpdate

from ..dash_app import app
from ..ui.layout import (
    _DEV_PROJECT,
    _INITIAL_CONFIG,
    CHOICE_CARD_HIDE,
    CHOICE_CARD_SHOW,
    MODAL_OVERLAY_HIDE,
)
from modules.shared.project_url import get_param

MODE_MANUAL = "manual"
MODE_FROM_DATA = "from_data"

_PICKER_SHOW = {"display": "block"}
_PICKER_HIDE = {"display": "none"}


def _dev_config_for(project_path: str | None) -> str | None:
    """Dev shortcut: reuse the preconfigured config, but only for the dev project."""
    if not (_DEV_PROJECT and _INITIAL_CONFIG and project_path):
        return None
    if Path(project_path) != Path(_DEV_PROJECT):
        return None
    return _INITIAL_CONFIG if Path(_INITIAL_CONFIG).is_file() else None


@app.callback(
    Output("mg-modal-model-choice", "style", allow_duplicate=True),
    Output("mg-modal-model-choice-project", "children"),
    Output("mg-store-model-creation-mode", "data", allow_duplicate=True),
    Output("mg-store-filepath", "data", allow_duplicate=True),
    Input("mg-store-project-selected", "data"),
    State("mg-store-project-path", "data"),
    State("mg-url-location", "search"),
    prevent_initial_call=True,
)
def ask_model_creation_mode(trigger, project_path: str, url_search: str):
    """Each project selection needs a fresh decision -> reset the stale mode.

    The 'how should the model be created?' modal was removed; the inline choice
    card (``mg-div-model-choice-inline``) is now the fallback prompt. The sidebar
    'Manually' / 'Data-Driven' sub-items carry that decision as ``?mode=`` in the
    module URL. When present, this callback is skipped and the dedicated
    ``apply_mode_from_url`` callback applies the mode instead.
    """
    if not trigger:
        raise PreventUpdate
    if get_param(url_search or "", "mode") in (MODE_MANUAL, MODE_FROM_DATA):
        raise PreventUpdate
    name = Path(project_path).name if project_path else ""
    print(f"[model_choice] resetting choice for project '{name}'")
    return MODAL_OVERLAY_HIDE, f"Project: {name}", None, ""


@app.callback(
    Output("mg-modal-model-choice", "style", allow_duplicate=True),
    Output("mg-store-model-creation-mode", "data", allow_duplicate=True),
    Output("mg-dd-config-file", "value", allow_duplicate=True),
    Input("mg-btn-model-choice-manual", "n_clicks"),
    Input("mg-btn-model-choice-from-data", "n_clicks"),
    Input("mg-btn-model-choice-manual-inline", "n_clicks"),
    Input("mg-btn-model-choice-from-data-inline", "n_clicks"),
    State("mg-store-project-path", "data"),
    prevent_initial_call=True,
)
def apply_model_creation_mode(*args):
    """Modal and inline buttons share one handler — the id suffix is irrelevant."""
    project_path = args[-1]
    ctx = dash.callback_context
    triggered = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else ""

    if not triggered:
        raise PreventUpdate

    if "manual" in triggered:
        return MODAL_OVERLAY_HIDE, MODE_MANUAL, None

    preselect = _dev_config_for(project_path)

    return MODAL_OVERLAY_HIDE, MODE_FROM_DATA, preselect


@app.callback(
    Output("mg-modal-model-choice", "style", allow_duplicate=True),
    Output("mg-store-model-creation-mode", "data", allow_duplicate=True),
    Output("mg-dd-config-file", "value", allow_duplicate=True),
    Input("mg-url-location", "search"),
    State("mg-store-project-path", "data"),
    prevent_initial_call=True,
)
def apply_mode_from_url(search: str, project_path: str):
    """Sidebar sub-item shortcut: ``?mode=`` in the module URL preselects the
    creation mode and keeps the 'how should the model be created?' popup closed.

    Mirrors ``apply_model_creation_mode`` but is driven by the URL instead of
    the modal/inline buttons, so a sub-item click that leaves the project
    dropdown unchanged (project already selected) still applies the mode.
    """
    mode = get_param(search or "", "mode")
    if mode == MODE_MANUAL:
        return MODAL_OVERLAY_HIDE, MODE_MANUAL, None
    if mode == MODE_FROM_DATA:
        return MODAL_OVERLAY_HIDE, MODE_FROM_DATA, _dev_config_for(project_path)
    raise PreventUpdate


@app.callback(
    Output("mg-div-config-picker", "style"),
    Input("mg-store-model-creation-mode", "data"),
)
def toggle_config_picker(mode: str):
    """The config dropdown only makes sense for the data-driven path."""
    return _PICKER_SHOW if mode == MODE_FROM_DATA else _PICKER_HIDE


@app.callback(
    Output("mg-div-config-picker", "className"),
    Input("mg-store-model-creation-mode", "data"),
    Input("mg-store-project-path", "data"),
    Input("mg-dd-config-file", "value"),
    prevent_initial_call=True,
)
def blink_config_picker(mode: str | None, project_path: str, config_value):
    """Pulse the config dropdown while it is the next thing to fill in.

    The operator lands on Model Generation with a project already selected;
    until a pipeline configuration is chosen (or the create/delete flow is
    opened via the ``__new__`` / ``__delete__`` sentinels), the header
    dropdown glows.  Choosing a value stops the pulse.

    Example: blink_config_picker("from_data", "/projects/t_shirt", None)
    """
    next_step_pending = bool(
        mode == MODE_FROM_DATA and project_path and config_value in (None, "")
    )
    return "mg-attention-blink" if next_step_pending else ""


@app.callback(
    Output("mg-div-model-choice-inline", "style"),
    Input("mg-store-model-creation-mode", "data"),
    State("mg-store-project-path", "data"),
    State("mg-modal-model-choice", "style"),
    prevent_initial_call=True,
)
def toggle_inline_choice(mode: str, project_path: str, modal_style):
    is_modal_open = (
        isinstance(modal_style, dict) and modal_style.get("display") != "none"
    )
    if mode or not project_path or is_modal_open:
        return CHOICE_CARD_HIDE
    return CHOICE_CARD_SHOW


@app.callback(
    Output("mg-model-choice-probe-log", "children"),
    Input("mg-store-model-choice-probe", "data"),
    prevent_initial_call=False,  # the initial chain must not be swallowed
)
def log_choice_probe(result: str):
    """Mirror browser diagnostics into the server log."""
    if result:
        print(f"[model_choice] probe: {result}")
    return ""
