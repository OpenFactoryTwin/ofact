# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the header config picker of the scenario_analytics plugin.

Layout + callbacks for the project config dropdown top right. Mirrors the
model-generation picker: project -> ``models/scenario_analytics/*.yaml``
with "New config..." / "Delete config..." entries. The selection is stored
in the project (``.active``) and the loaded version-2 config (Use Case
Templates, ADR 0038) lands in ``sa-use-case-config-store``, which applies to
all active scenarios.

Usage example:
    from ofact_ui.modules.scenario_analytics.config_picker import (
        config_picker, register_config_picker,
    )

    create_header(..., extra_children=[project_picker, config_picker()])
    register_config_picker(app)
"""

from __future__ import annotations

from pathlib import Path

import dash_bootstrap_components as dbc
import yaml
from dash import Dash, Input, Output, State, dcc, html, no_update
from dash.exceptions import PreventUpdate
from pydantic import ValidationError

from ofact_ui.modules.shared.helpers import get_scenario_path
from ofact_ui.modules.shared.project_discovery import find_projects_base

from .config_apply import register_config_apply
from .config_form import config_form_modal, register_config_form
from .config.project_config import config_dir, get_active, list_configs, set_active
from .config.use_case_config import create_config, load_project_config

# Store with the Use Case Templates of an active version-2 config (ADR 0038)
USE_CASE_STORE = "sa-use-case-config-store"

_NEW = "__new__"
_DELETE = "__delete__"
_SHOW = {"display": "flex", "alignItems": "center", "gap": "6px"}
_HIDE = {"display": "none"}


def _project_path(settings_state: dict | None) -> Path | None:
    """Active project folder — same source as simulation.py (path_segments)."""
    if not (settings_state or {}).get("path_segments"):
        return None
    return get_scenario_path(find_projects_base(), settings_state)


def _file_options(project_path: Path) -> list[dict]:
    return [{"label": p.name, "value": str(p)} for p in list_configs(project_path)]


def _options(project_path: Path) -> list[dict]:
    return _file_options(project_path) + [
        {"label": "🆕  New config…", "value": _NEW},
        {"label": "🗑️  Delete config…", "value": _DELETE},
    ]


def _msg(text: str, color: str) -> html.Span:
    return html.Span(text, style={"color": color})


# ── Layout ───────────────────────────────────────────────────────────────────


def config_picker() -> html.Div:
    """Config dropdown + edit button + inline New/Delete panels."""
    return html.Div(
        [
            dcc.Store(id=USE_CASE_STORE, data=None),
            html.Div(
                [
                    dcc.Dropdown(
                        id="sa-config-select",
                        options=[],
                        value=None,
                        clearable=False,
                        placeholder="Select config…",
                        style={"width": "220px", "fontSize": "13px"},
                    ),
                    dbc.Button(
                        html.I(className="fas fa-pen"),
                        id="sa-config-edit-btn",
                        color="secondary",
                        outline=True,
                        size="sm",
                        n_clicks=0,
                        disabled=True,
                        title="Edit config",
                    ),
                ],
                style=_SHOW,
            ),
            html.Div(
                [
                    dcc.Input(
                        id="sa-config-new-name",
                        type="text",
                        placeholder="name",
                        style={"width": "150px", "fontSize": "13px"},
                    ),
                    dbc.Button(
                        "Create", id="sa-config-create-btn", size="sm", n_clicks=0
                    ),
                ],
                id="sa-config-new-panel",
                style=_HIDE,
            ),
            html.Div(
                [
                    dcc.Dropdown(
                        id="sa-config-delete-select",
                        options=[],
                        value=None,
                        placeholder="Config to delete…",
                        style={"width": "180px", "fontSize": "13px"},
                    ),
                    dbc.Button(
                        "Delete",
                        id="sa-config-delete-btn",
                        color="danger",
                        size="sm",
                        n_clicks=0,
                    ),
                ],
                id="sa-config-delete-panel",
                style=_HIDE,
            ),
            html.Div(id="sa-config-status", style={"fontSize": "11px"}),
            config_form_modal(),
        ],
        style={"display": "flex", "flexDirection": "column", "gap": "4px"},
    )


# ── Callbacks ────────────────────────────────────────────────────────────────


def register_config_picker(app: Dash) -> None:
    register_config_form(app)
    register_config_apply(app)

    @app.callback(
        Output("sa-config-select", "options"),
        Output("sa-config-select", "value"),
        Input("sa-settings-state-store", "data"),
    )
    def on_project_selected(settings_state):
        """Scan the project's config folder and preselect the active config."""
        pp = _project_path(settings_state)
        if pp is None:
            return [], None
        active = get_active(pp)
        return _options(pp), str(active) if active else None

    @app.callback(
        Output("sa-config-status", "children"),
        Output("sa-config-edit-btn", "disabled"),
        Output("sa-config-new-panel", "style"),
        Output("sa-config-delete-panel", "style"),
        Output("sa-config-delete-select", "options"),
        Output(USE_CASE_STORE, "data"),
        Input("sa-config-select", "value"),
        State("sa-settings-state-store", "data"),
    )
    def on_config_selected(value, settings_state):
        """Load + validate the chosen config, persist it as active."""
        pp = _project_path(settings_state)
        if pp is None:
            # while the page loads the settings are not there yet: no hint
            # flashes up (user, 2026-12-02)
            hint = (
                _msg("Select a project first", "#6c757d")
                if settings_state is not None
                else ""
            )
            return hint, True, _HIDE, _HIDE, no_update, None

        if value == _NEW:
            return "", True, _SHOW, _HIDE, no_update, no_update
        if value == _DELETE:
            return "", True, _HIDE, _SHOW, _file_options(pp), no_update
        if not value:
            # a project with configs gets its selection in a moment
            hint = (
                ""
                if list_configs(pp)
                else _msg("No config yet — create one via 'New config…'", "#6c757d")
            )
            return hint, True, _HIDE, _HIDE, no_update, None

        try:
            cfg = load_project_config(value)
        except (ValidationError, ValueError, OSError, yaml.YAMLError) as exc:
            return _msg(f"❌ {exc}", "#c0392b"), True, _HIDE, _HIDE, no_update, None

        set_active(pp, value)
        data = {"path": value, **cfg.model_dump()}
        # a valid config shows in the project status as "Ready and valid"
        return "", False, _HIDE, _HIDE, no_update, data

    @app.callback(
        Output("sa-config-select", "options", allow_duplicate=True),
        Output("sa-config-select", "value", allow_duplicate=True),
        Output("sa-config-status", "children", allow_duplicate=True),
        Input("sa-config-create-btn", "n_clicks"),
        State("sa-config-new-name", "value"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=True,
    )
    def on_create(_, name, settings_state):
        pp = _project_path(settings_state)
        if pp is None:
            raise PreventUpdate
        try:
            path = create_config(pp, name)
        except FileExistsError as exc:
            return no_update, no_update, _msg(f"⚠️ {exc}", "#e67e22")
        return _options(pp), str(path), no_update

    @app.callback(
        Output("sa-config-select", "options", allow_duplicate=True),
        Output("sa-config-select", "value", allow_duplicate=True),
        Output("sa-config-status", "children", allow_duplicate=True),
        Input("sa-config-delete-btn", "n_clicks"),
        State("sa-config-delete-select", "value"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=True,
    )
    def on_delete(_, path, settings_state):
        pp = _project_path(settings_state)
        if pp is None:
            raise PreventUpdate
        if not path:
            return no_update, no_update, _msg("⚠️ Select a config first.", "#e67e22")
        target = Path(path)
        if target.parent != config_dir(pp):  # only files of this project
            return no_update, no_update, _msg("❌ Not a project config.", "#c0392b")
        target.unlink(missing_ok=True)
        active = get_active(pp)  # falls back to first remaining file
        return _options(pp), str(active) if active else None, no_update
