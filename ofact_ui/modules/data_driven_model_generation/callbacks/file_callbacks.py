# This file was developed with AI assistance.
"""File-level callbacks: project selection, file select, new config."""

from __future__ import annotations

import os
import time
from pathlib import Path

import dash
from dash import Input, Output, State, html

from ..dash_app import app
from ..ui.components import err, ok
from ..file_io.yaml_io import (
    SOURCE_TABLE_COLS,
    create_new_yaml_config,
    load_columns,
    load_general,
    load_sources,
)
from ..utils.spec_files import pipeline_spec_files, spec_options
from ..utils.dataframe_utils import (
    SRC_COLUMN_INFO,
    build_col_columns,
    build_col_dropdown,
    info_label,
    to_records,
    to_records_col,
)
from modules.shared.project_discovery import find_projects_base
from modules.shared.project_url import get_param

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

# Sentinel value for "create new" option in the dropdown
_NEW_VALUE = "__new__"
_NEW_OPTION = {"label": "🆕  New config…", "value": _NEW_VALUE}

_DELETE_VALUE = "__delete__"
_DELETE_OPTION = {"label": "🗑️  Delete config…", "value": _DELETE_VALUE}

# Set to False by register_callbacks(standalone=False) to suppress the
# in-module project picker in the combined app (sidebar owns selection).
STANDALONE = True


# ── Show / hide "New" inline panel ───────────────────────────────────────────


@app.callback(
    Output("mg-panel-new", "style"),
    Input("mg-dd-config-file", "value"),
)
def toggle_new_panel(value: str):
    """Show the name-input + Create button when "New config…" is chosen."""
    show = {"display": "flex", "alignItems": "center", "gap": "6px"}
    hide = {"display": "none"}
    return show if value == _NEW_VALUE else hide


# ── URL ?project= → hide picker and preselect ──────────────────────────────


@app.callback(
    Output("mg-dd-project-select", "value"),
    Output("mg-project-picker-group", "style"),
    Input("mg-url-location", "search"),
    prevent_initial_call=False,
)
def sync_project_from_url(search: str):
    """When the sidebar passes ?project=, hide the picker and preselect it."""
    project = get_param(search or "", "project")
    if project:
        return project, {"display": "none"}
    if not STANDALONE:
        return dash.no_update, {"display": "none"}
    return dash.no_update, {"display": "flex", "flexDirection": "column", "gap": "4px"}


# ── Project dropdown → scan models/generation ───────────────────────────────


@app.callback(
    Output("mg-store-project-path", "data"),
    Output("mg-dd-config-file", "options"),
    Output("mg-dd-config-file", "value"),
    Output("mg-msg-project-path", "children"),
    Output("mg-store-project-selected", "data"),
    Input("mg-dd-project-select", "value"),
    prevent_initial_call=False,
)
def on_project_selected(selected: str | None):
    """Resolve the dropdown value to a project path and scan for YAML configs."""
    if not selected:
        raise dash.exceptions.PreventUpdate

    projects_base = find_projects_base()
    project = projects_base / selected
    dsm_path = project / "models" / "generation"

    if not dsm_path.is_dir():
        return (
            str(project),
            [_NEW_OPTION],
            None,
            html.Div(
                [
                    html.Span("⚠️  Subfolder not found: ", style={"color": "#e67e22"}),
                    html.Code(
                        str(dsm_path), style={"fontSize": "11px", "color": "#c0392b"}
                    ),
                ]
            ),
            time.time(),
        )

    yaml_files = pipeline_spec_files(dsm_path)
    options = spec_options(dsm_path)
    options.append(_NEW_OPTION)
    options.append(_DELETE_OPTION)

    if len(yaml_files) == 0:
        all_files = sorted(dsm_path.iterdir())
        found_list = ", ".join(f.name for f in all_files) or "— folder is empty —"
        return (
            str(project),
            options,
            None,
            html.Div(
                [
                    html.Div(
                        [
                            html.Span(
                                "⚠️  No .yaml/.yml files in: ",
                                style={"color": "#e67e22", "fontWeight": "bold"},
                            ),
                            html.Code(
                                str(dsm_path),
                                style={"fontSize": "11px", "color": "#555"},
                            ),
                        ]
                    ),
                    html.Div(
                        f"Files found: {found_list}",
                        style={"fontSize": "11px", "color": "#888", "marginTop": "3px"},
                    ),
                ]
            ),
            time.time(),
        )

    return (
        str(project),
        options,
        None,
        "",
        time.time(),
    )


# ── Select yaml → load all tables ────────────────────────────────────────────


@app.callback(
    Output("mg-store-filepath", "data", allow_duplicate=True),
    Output("mg-tbl-src", "data", allow_duplicate=True),
    Output("mg-tbl-src", "columns", allow_duplicate=True),
    Output("mg-tbl-gen", "data", allow_duplicate=True),
    Output("mg-tbl-gen", "columns", allow_duplicate=True),
    Output("mg-tbl-col", "data", allow_duplicate=True),
    Output("mg-tbl-col", "columns", allow_duplicate=True),
    Output("mg-tbl-col", "dropdown", allow_duplicate=True),
    Output("mg-store-col-order", "data", allow_duplicate=True),
    Output("mg-store-adapter-columns", "data", allow_duplicate=True),
    Output("mg-msg-reload", "children", allow_duplicate=True),
    Input("mg-dd-config-file", "value"),
    prevent_initial_call="initial_duplicate",
)
def on_config_file_selected(filepath):
    no = dash.no_update
    if not filepath or filepath in (_NEW_VALUE, _DELETE_VALUE):
        raise dash.exceptions.PreventUpdate

    print(f"[select] Loading: {filepath}")
    try:
        src = load_sources(filepath)
        gen = load_general(filepath)
        col = load_columns(filepath)

        # Stage columns (Standardization, Preprocessing, …) stay in the row
        # records but are not shown as table cells.
        src_cols = [
            {
                "name": info_label(c, SRC_COLUMN_INFO),
                "id": c,
                "editable": True,
                **({"presentation": "dropdown"} if c == "Adapter" else {}),
            }
            for c in src.columns
            if c in SOURCE_TABLE_COLS
        ]
        gen_cols = [{"name": c, "id": c, "editable": True} for c in gen.columns]

        print(f"[select] OK — {len(src)} source(s)")
        return (
            filepath,
            to_records(src),
            src_cols,
            to_records(gen),
            gen_cols,
            to_records_col(col),
            build_col_columns(col),
            build_col_dropdown(col),
            list(col.columns),
            {},
            "",
        )
    except Exception:
        import traceback

        print(f"[select] FAILED:\n{traceback.format_exc()}")
        return filepath, no, no, no, no, no, no, no, no, {}, ""


# ── Create new config file ────────────────────────────────────────────────────


@app.callback(
    Output("mg-store-new-file-path", "data"),
    Input("mg-btn-new-project", "n_clicks"),
    State("mg-input-new-project-name", "value"),
    State("mg-store-project-path", "data"),
    prevent_initial_call=True,
)
def on_new_project(_, name: str, project_path: str) -> str:
    """Frontend: resolve target path and write to signal store."""
    raw = (name or "new_config").strip() or "new_config"
    filename = raw if raw.endswith((".yml", ".yaml")) else f"{raw}.yml"

    if project_path and project_path.strip():
        dsm_path = Path(project_path) / "models" / "generation"
        dsm_path.mkdir(parents=True, exist_ok=True)
        path = str(dsm_path / filename)
    else:
        path = os.path.join(_ROOT, filename)

    return path


# ── (2) BACKEND: create file → refresh dropdown ────────────────────────────────


@app.callback(
    Output("mg-store-filepath", "data", allow_duplicate=True),
    Output("mg-dd-config-file", "options", allow_duplicate=True),
    Output("mg-dd-config-file", "value", allow_duplicate=True),
    Output("mg-msg-reload", "children", allow_duplicate=True),
    Input("mg-store-new-file-path", "data"),
    prevent_initial_call=True,
)
def on_create_file(path: str):
    """Backend: create YAML config, rescan directory, auto-select new file."""
    if not path:
        raise dash.exceptions.PreventUpdate

    try:
        create_new_yaml_config(path)
    except Exception as exc:
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            err(f"Error creating file: {exc}"),
        )

    target_dir = Path(path).parent
    options = spec_options(target_dir)
    options.append(_NEW_OPTION)
    options.append(_DELETE_OPTION)

    return path, options, path, ok(f"Created: {Path(path).name}")


@app.callback(
    Output("mg-panel-delete", "style"),
    Output("mg-dd-delete-config-file", "options"),
    Output("mg-dd-delete-config-file", "value"),
    Input("mg-dd-config-file", "value"),
    State("mg-dd-config-file", "options"),
)
def toggle_delete_panel(value, current_options):
    show = {"display": "flex", "alignItems": "center", "gap": "6px", "marginTop": "4px"}
    hide = {"display": "none"}
    if value != _DELETE_VALUE:
        return hide, [], None
    # Only real files — no sentinels
    file_opts = [
        o
        for o in (current_options or [])
        if o["value"] not in (_NEW_VALUE, _DELETE_VALUE)
    ]
    return show, file_opts, None


# ── execute deletion ──────────────────────────────────
@app.callback(
    Output("mg-store-filepath", "data", allow_duplicate=True),
    Output("mg-dd-config-file", "options", allow_duplicate=True),
    Output("mg-dd-config-file", "value", allow_duplicate=True),
    Output("mg-tbl-src", "data", allow_duplicate=True),
    Output("mg-tbl-gen", "data", allow_duplicate=True),
    Output("mg-tbl-col", "data", allow_duplicate=True),
    Output("mg-msg-reload", "children", allow_duplicate=True),
    Input("mg-btn-delete-config", "n_clicks"),
    State("mg-dd-delete-config-file", "value"),
    prevent_initial_call=True,
)
def on_delete_config(_, filepath_to_delete):
    if not filepath_to_delete or not Path(filepath_to_delete).exists():
        return (
            dash.no_update,
            dash.no_update,
            None,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            html.Span(
                "⚠️  Please select a config to delete first.", style={"color": "#e67e22"}
            ),
        )
    try:
        p = Path(filepath_to_delete)
        p.unlink()
        generation_dir = p.parent if p.parent.name == "generation" else p.parent.parent
        options = spec_options(generation_dir)
        options.append(_NEW_OPTION)
        options.append(_DELETE_OPTION)
        return "", options, None, [], [], [], ok(f"Deleted: {p.name}")
    except Exception as exc:
        return (
            dash.no_update,
            dash.no_update,
            None,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            err(exc),
        )
