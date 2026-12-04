# This file was developed with AI assistance.
"""Source-related callbacks: add, save, DAG click, update, delete."""

from __future__ import annotations

import base64
import binascii
import time
import dash
from dash import Input, Output, State, ctx, html
from pathlib import Path

from ofact.env.data_integration.config import PIPELINE_CONFIG_PATH
from ofact.env.data_integration.integration_assistant.core.source_classification import (
    ADAPTER_BY_SUFFIX,
)
from ofact.env.data_integration.helper import new_data_source_entry
from ofact_ui.modules.shared import unsaved
from ofact_ui.modules.shared.state.store import STORE_DIRTY, STORE_SAVE_REQUEST
from ..dag.builder import GEN_NODE_TO_COL, build_dag_figure, dag_label
from ..dash_app import app
from ..file_io.yaml_io import (
    df_to_yaml_records,
    load_full_config,
    save_full_config,
)

from ..ui.components import err, no_path_warning, ok
from ..utils.dataframe_utils import from_records

# Reverse of ofact's canonical suffix→adapter map: adapter → supported file
# suffixes. Single source of truth lives in source_classification; this view-side
# map only drives the add-source file dropdown.
_ADAPTER_EXTENSIONS: dict[str, frozenset[str]] = {}
for _suffix, (_adapter, _conf) in ADAPTER_BY_SUFFIX.items():
    _ADAPTER_EXTENSIONS.setdefault(_adapter, set()).add(_suffix.lower())
_ADAPTER_EXTENSIONS = {a: frozenset(s) for a, s in _ADAPTER_EXTENSIONS.items()}


@app.callback(
    Output("mg-dd-col-source", "options"),
    Input("mg-tbl-src", "data"),
)
def sync_source_options(src_data):
    if not src_data:
        return []
    return [
        {"label": str(r["source"]), "value": str(r["source"])}
        for r in src_data
        if r.get("source") and str(r["source"]).strip()
    ]


@app.callback(
    Output("mg-dag-graph", "figure"),
    Input("mg-tbl-src", "data"),
    State("mg-store-exec-state", "data"),
)
def update_dag(src_data, exec_state):
    return build_dag_figure(src_data or [], exec_state=exec_state or {})


@app.callback(
    Output("mg-tbl-src", "data"),
    Output("mg-input-src-name", "value"),
    Output("mg-dd-src-add-adapter", "value"),
    Output("mg-dd-src-add-path", "value"),
    Output("mg-input-src-path", "value"),
    Output("mg-tbl-src", "active_cell"),
    Output("mg-msg-src", "children", allow_duplicate=True),
    Input("mg-btn-add-src", "n_clicks"),
    Input("mg-input-src-name", "n_submit"),
    Input("mg-input-src-path", "n_submit"),
    State("mg-input-src-name", "value"),
    State("mg-dd-src-add-adapter", "value"),
    State("mg-dd-src-add-path", "value"),
    State("mg-input-src-path", "value"),
    State("mg-tbl-src", "data"),
    prevent_initial_call=True,
)
def add_src(
    _clicks, _submit_name, _submit_path, name, adapter, path_dd, path_input, rows
):
    """Append a source row (name + optional path + optional adapter) and select
    it: select_src_row opens the inline editor pre-filled, which in turn
    triggers classification.

    The row carries all SRC_COLS — including the stage fields hidden in the
    table (new_data_source_entry fills their defaults) — so the DAG sublabels
    and the stage editors see the same row as before.
    The path is read from the active path control: the file dropdown for file
    adapters (Excel/csv/PDF/Word/Markdown) and the free-text input for MSSQL.
    """
    is_file_adapter = bool(adapter) and adapter != "MSSQL"
    path = (path_dd or "").strip() if is_file_adapter else (path_input or "").strip()

    if not name or not name.strip():
        return (
            dash.no_update,
            name,
            adapter,
            path_dd,
            path_input,
            dash.no_update,
            html.Span(
                "⚠️  Please enter a source name first.",
                style={"color": "#e67e22", "fontWeight": "bold"},
            ),
        )

    entry = new_data_source_entry(name.strip(), adapter=(adapter or None))
    if path:
        entry["path"] = path

    data = list(rows or []) + [entry]
    return (
        data,
        "",
        None,
        None,
        "",
        {"row": len(data) - 1, "column": 0, "column_id": "source"},
        "",
    )


# ── Add-source path control ───────────────────────────────────────────────────


@app.callback(
    Output("mg-dd-src-add-path", "style"),
    Output("mg-dd-src-add-path", "disabled"),
    Output("mg-input-src-path", "style"),
    Output("mg-input-src-path", "disabled"),
    Output("mg-input-src-path", "placeholder"),
    Output("mg-dd-src-add-path", "value", allow_duplicate=True),
    Output("mg-input-src-path", "value", allow_duplicate=True),
    Input("mg-dd-src-add-adapter", "value"),
    prevent_initial_call=True,
)
def toggle_src_path_control(adapter: str | None):
    """Switch the path control by adapter type.

    - No adapter → free-text input visible but disabled, hinting the user to
      pick an adapter first; file dropdown hidden.
    - MSSQL → free-text input visible and enabled for the connection string;
      file dropdown hidden.
    - File adapter → file dropdown visible and enabled; free-text input hidden.
      Both path values are reset on every adapter switch so a stale choice
      from one control does not leak into the other.
    """
    if not adapter:
        return (
            {"display": "none"},
            True,
            {"width": "280px"},
            True,
            "Select adapter type first",
            None,
            "",
        )
    if adapter == "MSSQL":
        return (
            {"display": "none"},
            True,
            {"width": "280px"},
            False,
            "Server=…;Database=…;Driver=…",
            None,
            "",
        )
    return (
        {"width": "280px"},
        False,
        {"display": "none"},
        True,
        dash.no_update,
        None,
        "",
    )


@app.callback(
    Output("mg-dd-src-add-path", "options"),
    Output("mg-dd-src-add-path", "placeholder"),
    Input("mg-dd-src-add-adapter", "value"),
    Input("mg-store-project-path", "data"),
    prevent_initial_call=True,
)
def populate_src_file_options(adapter: str | None, project_path: str | None):
    """List files under <project>/data whose suffix matches the chosen adapter.

    Returns an empty option list (and a descriptive placeholder) when no
    adapter is chosen, the adapter is MSSQL, no project is selected, or the
    data/ folder is missing — the dropdown never crashes.
    """
    options, placeholder, reason = _scan_data_files(adapter, project_path)
    if options:
        return options, placeholder
    return [], reason


def _scan_data_files(
    adapter: str | None, project_path: str | None
) -> tuple[list[dict], str, str]:
    """Scan ``<project>/data`` for files matching the adapter's suffixes.

    Args:
        adapter: Chosen adapter type of the add-source row.
        project_path: Absolute project directory from the project store.

    Returns:
        A ``(options, placeholder, reason)`` tuple; *options* is the file
        dropdown option list, *placeholder* the dropdown placeholder while
        options exist, and *reason* a descriptive placeholder for the empty
        case (equal to *placeholder* when files were found).
    """
    if not adapter or adapter == "MSSQL":
        return [], "Select file…", "Select file…"
    extensions = _ADAPTER_EXTENSIONS.get(adapter)
    if not extensions:
        return (
            [],
            "No file filter for adapter",
            "No file filter for adapter",
        )
    if not project_path:
        return [], "Select a project first", "Select a project first"

    data_dir = Path(project_path) / "data"
    if not data_dir.is_dir():
        return [], "No data/ folder in project", "No data/ folder in project"

    files = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions
    )
    base = Path(project_path)
    options = [
        {"label": str(p.relative_to(base)), "value": str(p.relative_to(base))}
        for p in files
    ]
    if options:
        placeholder = "Select file…"
    else:
        placeholder = "No matching files in data/"
    return options, placeholder, placeholder


# ── Upload raw file into <project>/data ──────────────────────────────────────


@app.callback(
    Output("mg-dd-src-add-path", "options", allow_duplicate=True),
    Output("mg-dd-src-add-path", "placeholder", allow_duplicate=True),
    Output("mg-dd-src-add-path", "value", allow_duplicate=True),
    Output("mg-msg-src", "children", allow_duplicate=True),
    Input("mg-upload-src-data", "contents"),
    Input("mg-upload-src-data", "filename"),
    State("mg-dd-src-add-adapter", "value"),
    State("mg-store-project-path", "data"),
    prevent_initial_call=True,
)
def upload_src_data(
    contents: str | None,
    filename: str | None,
    adapter: str | None,
    project_path: str | None,
):
    """Store an uploaded raw file under ``<project>/data/`` and refresh the
    file dropdown, pre-selecting the uploaded file.

    The file is written verbatim (no re-encoding); only suffixes the adapters
    support are accepted, matching the ``accept`` filter of the upload
    component. Uploads land in ``data/`` directly — subfolders are preserved
    only in the dropdown listing, not created by the upload.

    Args:
        contents: Base64 payload of ``dcc.Upload`` (``data:<mime>;base64,…``).
        filename: Original local filename of the upload.
        adapter: Currently chosen adapter type (file dropdown stays disabled
            without one; the upload itself accepts any supported suffix).
        project_path: Absolute project directory from the project store.

    Returns:
        Fresh options/placeholder for the file dropdown, the uploaded file
        pre-selected, and a status message for the add-source hint line.
    """
    if not contents or not filename:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update

    suffix = Path(filename).suffix.lower()
    allowed = (
        set().union(*_ADAPTER_EXTENSIONS.values()) if _ADAPTER_EXTENSIONS else set()
    )
    if suffix not in allowed:
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            html.Span(
                f"⚠️  Unsupported file type '{suffix or '(none)'}'. "
                "Supported: " + ", ".join(sorted(allowed)),
                style={"color": "#e67e22", "fontWeight": "bold"},
            ),
        )

    if not project_path:
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            html.Span(
                "⚠️  Select a project first — uploads go to <project>/data/.",
                style={"color": "#e67e22", "fontWeight": "bold"},
            ),
        )

    data_dir = Path(project_path) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / Path(filename).name

    _, _, payload = contents.partition(",")
    try:
        target.write_bytes(base64.b64decode(payload))
    except (binascii.Error, ValueError) as exc:
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            err(exc),
        )

    options, placeholder_or_reason, _ = _scan_data_files(adapter, project_path)
    if not adapter or adapter == "MSSQL":
        value = None
        message = ok(f"Uploaded '{target.name}' → data/ (pick an adapter to select it)")
    else:
        rel = str(target.relative_to(Path(project_path)))
        if rel in {o["value"] for o in options}:
            value = rel
            message = ok(f"Uploaded & selected '{rel}'")
        else:
            value = None
            message = ok(
                f"Uploaded '{target.name}' (not listed for adapter '{adapter}')"
            )
    return options, placeholder_or_reason, value, message


# ── Sources table fold ────────────────────────────────────────────────────────


@app.callback(
    Output("mg-store-src-collapsed", "data"),
    Input("mg-btn-toggle-src-table", "n_clicks"),
    State("mg-store-src-collapsed", "data"),
    prevent_initial_call=True,
)
def toggle_src_table(_clicks, collapsed):
    """Fold/unfold the sources table — the add-source row stays visible."""
    return not (True if collapsed is None else bool(collapsed))


@app.callback(
    Output("mg-div-src-table", "style"),
    Output("mg-span-src-caret", "children"),
    Input("mg-store-src-collapsed", "data"),
)
def render_src_table_fold(collapsed):
    folded = True if collapsed is None else bool(collapsed)
    return (
        {"display": "none"} if folded else {"display": "block"},
        "▸" if folded else "▾",
    )


@app.callback(
    Output("mg-store-src-collapsed", "data", allow_duplicate=True),
    Input("mg-btn-add-src", "n_clicks"),
    prevent_initial_call=True,
)
def expand_src_table_on_add(_clicks):
    """Unfold so the newly appended row is visible."""
    return False


@app.callback(
    Output("mg-tbl-src", "data", allow_duplicate=True),  # flush row first
    Output("mg-msg-src", "children"),  # save status
    Output("mg-store-reload-trigger", "data", allow_duplicate=True),
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
    Input("mg-btn-save-src", "n_clicks"),
    # ADR 0049: the popup's "Save" requests this flow
    Input(STORE_SAVE_REQUEST, "data"),
    State("mg-store-dag-src-idx", "data"),
    State("mg-tbl-src", "data"),
    State("mg-tbl-src", "columns"),
    State("mg-store-filepath", "data"),
    State("mg-edit-src-name", "value"),
    State("mg-edit-src-path", "value"),
    State("mg-edit-src-classification", "value"),
    State("mg-edit-src-skiprows", "value"),
    State("mg-edit-src-namespace", "value"),
    State("mg-edit-src-sequence", "value"),
    State("mg-edit-src-adapter-dd", "value"),
    State("mg-edit-src-standardization", "value"),
    State("mg-edit-src-preprocessing", "value"),
    State("mg-edit-src-stdpath", "value"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def save_src(
    _,
    request,
    row_idx,
    data,
    cols,
    filepath,
    name,
    path,
    classification,
    skiprows,
    namespace,
    sequence,
    adapter,
    standardization,
    preprocessing,
    stdpath,
    dirty,
):
    dirty_key = "mg-btn-save-src"
    # ADR 0049: idle on a renderer page-mount (no click, no popup request)
    if unsaved.is_mount_fire(_, request):
        raise dash.exceptions.PreventUpdate
    # ADR 0049: idle when the popup requested another surface's save, not ours
    if unsaved.requested_keys(request) and dirty_key not in unsaved.requested_keys(
        request
    ):
        raise dash.exceptions.PreventUpdate
    try:
        # ── 1. Flush inline-edit fields into tbl-src (= Reload) ──────────
        updated = list(data or [])
        if row_idx is not None and updated and row_idx < len(updated):

            def _s(v):
                return (v.strip() or None) if isinstance(v, str) else v

            row = dict(updated[row_idx])
            if name and name.strip():
                row["source"] = name.strip()
            row.update(
                {
                    "path": _s(path),
                    "classification": _s(classification),
                    "skiprows": _s(skiprows),
                    "name space": _s(namespace),
                    "sequence": _s(sequence),
                    "Adapter": adapter,
                    "Standardization": _s(standardization),
                    "Preprocessing": _s(preprocessing),
                    "standardized data path": _s(stdpath),
                }
            )
            updated[row_idx] = row

        # ── 2. Persist to YAML ────────────────────────────────────────────
        file_path = filepath or PIPELINE_CONFIG_PATH
        if not file_path:
            return (
                updated,
                no_path_warning(),
                dash.no_update,
                dash.no_update,
                dash.no_update,
            )
        # Table columns plus every extra key riding along in the rows: the
        # stage fields (Standardization, Preprocessing, …) are hidden in the
        # table but must survive the save (same pattern as save_col).
        col_ids = [c["id"] for c in (cols or [])]
        all_keys = list(dict.fromkeys([*col_ids, *(k for row in updated for k in row)]))
        df = from_records(updated, all_keys)
        cfg = load_full_config(file_path)
        cfg["data_sources"] = df_to_yaml_records(df)
        save_full_config(file_path, cfg)
        # ADR 0049: saved — the surface is clean, the request is acknowledged
        return (
            updated,
            ok(f"Saved — {len(df)} row(s)."),
            time.time(),
            unsaved.mark_clean(dirty, dirty_key),
            unsaved.request_done(request, dirty_key),
        )
    except Exception as exc:
        return (
            dash.no_update,
            err(exc),
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )


# ── Inline panel / section styles ─────────────────────────────────────────────
_HIDE = {"display": "none"}
_FLEX = {"display": "flex", "flexWrap": "wrap", "gap": "10px", "marginBottom": "14px"}
_BLOCK = {"display": "block", "marginBottom": "14px"}

_SHOW_SRC = {
    "display": "block",
    "backgroundColor": "#eaf4fb",
    "border": "1px solid #aed6f1",
    "borderRadius": "6px",
    "padding": "16px 18px",
    "marginTop": "12px",
}
_SHOW_GEN = {
    "display": "block",
    "backgroundColor": "#f5eef8",
    "border": "1px solid #d2b4de",
    "borderRadius": "6px",
    "padding": "16px 18px",
    "marginTop": "12px",
}
_SHOW_RUN = {
    "display": "flex",
    "alignItems": "center",
    "marginTop": "8px",
    "padding": "8px 14px",
    "backgroundColor": "#e8f8f5",
    "borderRadius": "6px",
    "border": "1px solid #a3e4d7",
}

# Both panels are node-driven — the src panel additionally shows when no
# source exists yet (see toggle_src_panel).
_PANEL_SHOW = {
    "display": "block",
    "backgroundColor": "#fff",
    "border": "1px solid #dce1e7",
    "borderRadius": "6px",
    "padding": "12px",
    "marginBottom": "12px",
}
_PANEL_HIDE = {"display": "none"}
_SRC_NODES = {
    "source",
    "Adapter",
    "RawPreprocessing",
    "Standardization",
    "Preprocessing",
}


@app.callback(
    Output("mg-tbl-src", "data", allow_duplicate=True),
    Output("mg-msg-dag-src", "children", allow_duplicate=True),
    Output("mg-dag-src-edit-section", "style", allow_duplicate=True),
    Output("mg-store-dag-src-idx", "data", allow_duplicate=True),
    Input("mg-btn-delete-dag-src", "n_clicks"),
    State("mg-store-dag-src-idx", "data"),
    State("mg-tbl-src", "data"),
    prevent_initial_call=True,
)
def delete_src_from_dag(_, row_idx, src_data):
    """Drop the selected source and clear the selection, so a later save_src
    cannot flush the edit fields into the row that shifted into this index."""
    if row_idx is None or not src_data:
        raise dash.exceptions.PreventUpdate
    data = list(src_data)
    if row_idx < len(data):
        data.pop(row_idx)
    return data, ok("Source deleted — click 💾 Save to persist."), _HIDE, None


# ── Main DAG click handler ────────────────────────────────────────────────────

_FLEX = {"display": "flex", "flexWrap": "wrap", "gap": "10px", "marginBottom": "14px"}
_BLOCK = {"display": "block", "marginBottom": "14px"}
_HIDE = {"display": "none"}

# Mapping: Node-Name → welche Divs sichtbar sind
_NODE_VISIBILITY: dict[str, dict] = {
    # (general, rawpre, std, pre)
    "source": (_FLEX, _HIDE, _HIDE, _HIDE),  # source label node
    "Adapter": (_FLEX, _HIDE, _HIDE, _HIDE),  # adapter node (incl. adapter dropdown)
    "RawPreprocessing": (_HIDE, _BLOCK, _HIDE, _HIDE),
    "Standardization": (_HIDE, _HIDE, _BLOCK, _HIDE),
    "Preprocessing": (_HIDE, _HIDE, _HIDE, _BLOCK),
}


@app.callback(
    Output("mg-dag-src-edit-section", "style"),
    Output("mg-dag-gen-edit-section", "style"),
    Output("mg-dag-src-edit-title", "children"),
    Output("mg-edit-src-name", "value"),
    Output("mg-edit-src-path", "value"),
    Output("mg-edit-src-classification", "value"),
    Output("mg-edit-src-skiprows", "value"),
    Output("mg-edit-src-namespace", "value"),
    Output("mg-edit-src-sequence", "value"),
    Output("mg-edit-src-adapter-dd", "value"),
    Output("mg-edit-src-standardization", "value"),
    Output("mg-edit-src-preprocessing", "value"),
    Output("mg-edit-src-stdpath", "value"),
    Output("mg-store-dag-src-idx", "data"),
    Output("mg-dag-gen-edit-title", "children"),
    Output("mg-edit-gen-class", "value"),
    Output("mg-store-dag-gen-col", "data"),
    Output("mg-store-dag-node-key", "data"),
    Output("mg-dag-run-section", "style"),
    Output("mg-dag-run-label", "children"),
    Output("mg-store-dag-run-trigger", "data"),
    Output("mg-div-src-general-fields", "style"),
    Output("mg-div-src-rawpreprocessing", "style"),
    Output("mg-div-src-standardization", "style"),
    Output("mg-div-src-preprocessing", "style"),
    # ADR 0049: the population snapshot the field watchdog compares against
    Output("mg-store-src-edit-snapshot", "data"),
    Input("mg-dag-graph", "clickData"),
    State("mg-tbl-src", "data"),
    State("mg-tbl-gen", "data"),
    prevent_initial_call=True,
)
def populate_edit_panel(click_data, src_data, gen_data):
    no = dash.no_update
    if not click_data:
        raise dash.exceptions.PreventUpdate
    points = click_data.get("points", [])
    if not points:
        raise dash.exceptions.PreventUpdate
    cd = points[0].get("customdata")
    if not cd or len(cd) < 4:
        raise dash.exceptions.PreventUpdate

    ntype = str(cd[0])
    name = str(cd[1])
    src_name = str(cd[2])
    action = str(cd[3])

    def _v(row, k):
        val = row.get(k)
        return "" if (val is None or str(val) in ("nan", "None", "NaN")) else str(val)

    def _run_trigger(key):
        return {"key": key, "ts": time.time()}

    def _src_row(target):
        for i, r in enumerate(src_data or []):
            if str(r.get("source", "")).strip() == target:
                return i, r
        return None, {}

    def _visibility(node_name):
        """Return (general, rawpre, std, pre) visibility tuple for the given node."""
        return _NODE_VISIBILITY.get(node_name, (_FLEX, _HIDE, _HIDE, _HIDE))

    # ── SOURCE LABEL ──────────────────────────────────────────────────────
    if ntype == "source":
        row_idx, row = _src_row(name)
        g, rp, st, pr = _visibility("source")
        return (
            _SHOW_SRC,
            _HIDE,
            f"✏️  Edit Source: {name}",
            _v(row, "source"),
            _v(row, "path"),
            _v(row, "classification") or None,
            _v(row, "skiprows"),
            _v(row, "name space"),
            _v(row, "sequence"),
            _v(row, "Adapter") or None,
            _v(row, "Standardization"),
            _v(row, "Preprocessing"),
            _v(row, "standardized data path"),
            row_idx,
            no,
            no,
            None,
            "source",
            _HIDE,
            "",
            no,
            g,
            rp,
            st,
            pr,
            list(_src_edit_values(row)),
        )

    # ── STAGE: RIGHT → run ────────────────────────────────────────────────
    if ntype == "stage" and action == "run":
        return (
            _HIDE,
            _HIDE,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            None,
            no,
            no,
            None,
            name,
            _HIDE,
            "",
            _run_trigger(name),
            no,
            no,
            no,
            no,
            no,
        )

    # ── STAGE: LEFT → edit ────────────────────────────────────────────────
    if ntype == "stage" and action == "edit":
        row_idx, row = _src_row(src_name)
        g, rp, st, pr = _visibility(name)

        # Section title varies by clicked node type
        titles = {
            "Adapter": f"✏️  Adapter: {src_name}",
            "RawPreprocessing": f"✏️  Raw Preprocessing: {src_name}",
            "Standardization": f"✏️  Standardization: {src_name}",
            "Preprocessing": f"✏️  Preprocessing: {src_name}",
        }
        title = titles.get(name, f"✏️  Edit: {dag_label(name)} › {src_name}")

        return (
            _SHOW_SRC,
            _HIDE,
            title,
            _v(row, "source"),
            _v(row, "path"),
            _v(row, "classification") or None,
            _v(row, "skiprows"),
            _v(row, "name space"),
            _v(row, "sequence"),
            _v(row, "Adapter") or None,
            _v(row, "Standardization"),
            _v(row, "Preprocessing"),
            _v(row, "standardized data path"),
            row_idx,
            no,
            no,
            None,
            name,
            _HIDE,
            "",
            no,
            g,
            rp,
            st,
            pr,
            list(_src_edit_values(row)),
        )

    # ── GENERAL: RIGHT → run ──────────────────────────────────────────────
    if ntype == "general" and action == "run":
        return (
            _HIDE,
            _HIDE,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            None,
            no,
            no,
            None,
            name,
            _HIDE,
            "",
            _run_trigger(name),
            no,
            no,
            no,
            no,
            no,
        )

    # ── GENERAL: LEFT → edit ──────────────────────────────────────────────
    if ntype == "general":
        gen_col = GEN_NODE_TO_COL.get(name, "")
        gen_rows = gen_data or []
        class_val = ""
        if gen_rows and gen_col:
            v = gen_rows[0].get(gen_col, "")
            class_val = (
                "" if (v is None or str(v) in ("nan", "None", "NaN")) else str(v)
            )
        return (
            _HIDE,
            _SHOW_GEN,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            no,
            None,
            f"✏️  Edit: {dag_label(name)}",
            class_val,
            gen_col or None,
            name,
            _HIDE,
            "",
            no,
            no,
            no,
            no,
            no,
            no,
        )

    raise dash.exceptions.PreventUpdate


@app.callback(
    Output("mg-div-src-skiprows", "style"),
    Input("mg-edit-src-adapter-dd", "value"),
    Input("mg-store-dag-node-key", "data"),
)
def toggle_skiprows_visibility(adapter_value, node_key):
    # Source-Label → ALLE Felder zeigen, also skiprows immer sichtbar
    if node_key is None:
        return {"display": "block", "marginBottom": "10px"}

    # Adapter-Node → nur bei Excel sichtbar
    if node_key == "Adapter":
        if adapter_value and any(
            k in str(adapter_value).lower() for k in ["excel", "xlsx"]
        ):
            return {"display": "block", "marginBottom": "10px"}
        return {"display": "none"}

    # RawPreprocessing / Standardization / Preprocessing - not visible
    return {"display": "none"}


def _has_source_rows(src_data) -> bool:
    """True when at least one table row carries a non-empty source name."""
    return any(
        str(r.get("source", "")).strip() not in ("", "nan", "None")
        for r in (src_data or [])
    )


@app.callback(
    Output("mg-panel-src-editor", "style"),
    Input("mg-store-dag-node-key", "data"),
    Input("mg-tbl-src", "data"),
)
def toggle_src_panel(node_key, src_data):
    """Show the Data Sources panel below the DAG only while sources are being
    worked on: no source exists yet, or a source node (label box, Adapter,
    stage nodes) is selected. General nodes switch to the gen panel instead."""
    if not _has_source_rows(src_data) or node_key in _SRC_NODES:
        return {"display": "block"}
    return _PANEL_HIDE


@app.callback(
    Output("mg-panel-gen-editor", "style"),
    Input("mg-store-dag-node-key", "data"),
    prevent_initial_call=True,
)
def toggle_gen_panel(node_key):
    """Both editor panels are node-driven, mirrored: source nodes show the
    sources panel, general nodes the node configuration panel."""
    if not node_key or node_key in _SRC_NODES:
        return _PANEL_HIDE
    return _PANEL_SHOW


_CLASSIFIABLE = frozenset(
    {
        ".xlsx",
        ".xls",
        ".xlsm",
        ".csv",
        ".tsv",
        ".xes",
        ".pdf",
        ".docx",
        ".doc",
        ".md",
        ".txt",
        ".jpg",
        ".jpeg",
        ".png",
    }
)


@app.callback(
    Output("mg-factotum-store-request", "data"),
    Input("mg-edit-src-path", "value"),
    State("mg-edit-src-skiprows", "value"),
    State("mg-edit-src-name", "value"),
    State("mg-store-project-path", "data"),
    State("mg-factotum-store-request", "data"),
    prevent_initial_call=True,
)
def request_source_classification(path, skiprows, source_name, project_path, previous):
    """Ask Factotum to classify the source — only when the file path really changed."""
    from pathlib import Path

    text = (path or "").strip()
    if not text or Path(text).suffix.lower() not in _CLASSIFIABLE:
        raise dash.exceptions.PreventUpdate

    root = str(project_path or ".")
    resolved = Path(text) if Path(text).is_absolute() else Path(root) / text
    if not resolved.is_file():
        raise dash.exceptions.PreventUpdate
    # DAG clicks re-write the same path into the field -> stay silent.
    if str(resolved) == str((previous or {}).get("resolved", "")):
        raise dash.exceptions.PreventUpdate

    rows = str(skiprows or "").strip()
    return {
        "kind": "classify_source",
        # `path` stays as entered — agent.classify_source resolves it against project_path.
        "path": text,
        "project_path": root,
        "resolved": str(resolved),  # dedupe key only
        "source": source_name,
        "skiprows": int(rows) if rows.isdigit() else None,
        "ts": time.time(),
    }


@app.callback(
    Output("mg-edit-src-classification", "value", allow_duplicate=True),
    Output("mg-edit-src-adapter-dd", "value", allow_duplicate=True),
    Output("mg-src-classification-hint", "children"),
    Output("mg-src-adapter-hint", "children"),
    Input("mg-factotum-store-proposal", "data"),
    State("mg-edit-src-classification", "value"),
    State("mg-edit-src-adapter-dd", "value"),
    prevent_initial_call=True,
)
def apply_classification_proposal(proposal, current_label, current_adapter):
    """Pre-fill classification and adapter from Factotum — never overwrite a user choice."""
    if not proposal:
        raise dash.exceptions.PreventUpdate

    label, adapter = proposal.get("label"), proposal.get("adapter")
    if not label and not adapter:
        raise dash.exceptions.PreventUpdate

    label_hint = (
        f"🤖 {label} ({proposal.get('confidence', 0.0):.0%}) "
        f"— {proposal.get('reason', '')}"
        if label
        else ""
    )
    adapter_hint = (
        f"🤖 {adapter} ({proposal.get('adapter_confidence', 0.0):.0%}) "
        f"— {proposal.get('adapter_reason', '')}"
        if adapter
        else ""
    )

    fill_label = (
        label
        if label and not current_label and proposal.get("auto_fill")
        else dash.no_update
    )
    fill_adapter = (
        adapter
        if adapter and not current_adapter and proposal.get("adapter_auto_fill")
        else dash.no_update
    )
    return fill_label, fill_adapter, label_hint, adapter_hint


@app.callback(
    Output("mg-src-classification-hint", "children", allow_duplicate=True),
    Output("mg-src-adapter-hint", "children", allow_duplicate=True),
    Input("mg-store-dag-src-idx", "data"),
    prevent_initial_call=True,
)
def clear_classification_hints(_row_idx):
    """Drop stale proposal hints when another source is selected."""
    return "", ""


# ── Inline source editor ──────────────────────────────────────────────────────


def _src_edit_values(row: dict) -> tuple:
    """Editor field values for one source row, in callback output order."""

    def _v(key):
        val = row.get(key)
        return "" if val is None or str(val) in ("nan", "None", "NaN") else str(val)

    return (
        _v("source"),
        _v("path"),
        _v("classification") or None,
        _v("skiprows"),
        _v("name space"),
        _v("sequence"),
        _v("Adapter") or None,
        _v("Standardization"),
        _v("Preprocessing"),
        _v("standardized data path"),
    )


@app.callback(
    Output("mg-dag-src-edit-section", "style", allow_duplicate=True),
    Output("mg-dag-src-edit-title", "children", allow_duplicate=True),
    Output("mg-edit-src-name", "value", allow_duplicate=True),
    Output("mg-edit-src-path", "value", allow_duplicate=True),
    Output("mg-edit-src-classification", "value", allow_duplicate=True),
    Output("mg-edit-src-skiprows", "value", allow_duplicate=True),
    Output("mg-edit-src-namespace", "value", allow_duplicate=True),
    Output("mg-edit-src-sequence", "value", allow_duplicate=True),
    Output("mg-edit-src-adapter-dd", "value", allow_duplicate=True),
    Output("mg-edit-src-standardization", "value", allow_duplicate=True),
    Output("mg-edit-src-preprocessing", "value", allow_duplicate=True),
    Output("mg-edit-src-stdpath", "value", allow_duplicate=True),
    Output("mg-store-dag-src-idx", "data", allow_duplicate=True),
    Output("mg-store-dag-node-key", "data", allow_duplicate=True),
    Output("mg-div-src-general-fields", "style", allow_duplicate=True),
    Output("mg-div-src-rawpreprocessing", "style", allow_duplicate=True),
    Output("mg-div-src-standardization", "style", allow_duplicate=True),
    Output("mg-div-src-preprocessing", "style", allow_duplicate=True),
    # ADR 0049: keep the population snapshot in sync on row selection too
    Output("mg-store-src-edit-snapshot", "data", allow_duplicate=True),
    Input("mg-tbl-src", "active_cell"),
    State("mg-tbl-src", "data"),
    prevent_initial_call=True,
)
def select_src_row(active_cell, src_data):
    """Open the inline editor for the clicked row — the only way to reach the
    path field of a freshly added source (no DAG node exists for it yet)."""
    if not active_cell or not src_data:
        raise dash.exceptions.PreventUpdate
    idx = active_cell.get("row")
    if idx is None or idx >= len(src_data):
        raise dash.exceptions.PreventUpdate

    row = src_data[idx]
    name = str(row.get("source") or "").strip() or f"row {idx + 1}"
    # node_key "source" -> all groups incl. skiprows are shown.
    return (
        _SHOW_SRC,
        f"✏️  Edit Source: {name}",
        *_src_edit_values(row),
        idx,
        "source",
        _FLEX,
        _HIDE,
        _HIDE,
        _HIDE,
        list(_src_edit_values(row)),
    )


# ── Unsaved-changes guard, source surface (ADR 0049) ───────────────────────────


@app.callback(
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Input("mg-tbl-src", "data_timestamp"),
    Input("mg-edit-src-name", "value"),
    Input("mg-edit-src-path", "value"),
    Input("mg-edit-src-classification", "value"),
    Input("mg-edit-src-skiprows", "value"),
    Input("mg-edit-src-namespace", "value"),
    Input("mg-edit-src-sequence", "value"),
    Input("mg-edit-src-adapter-dd", "value"),
    Input("mg-edit-src-standardization", "value"),
    Input("mg-edit-src-preprocessing", "value"),
    Input("mg-edit-src-stdpath", "value"),
    State("mg-store-src-edit-snapshot", "data"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def watch_src_surface(
    _timestamp,
    name,
    path,
    classification,
    skiprows,
    namespace,
    sequence,
    adapter,
    standardization,
    preprocessing,
    stdpath,
    snapshot,
    dirty,
):
    """Mark the source surface dirty on any user edit (ADR 0049, rev. 2026-11-28).

    A cell edit bumps the table's ``data_timestamp`` (server-side loads and
    the save flush never do); the inline editor fields are compared against
    the snapshot their population wrote. Reverting the fields to the snapshot
    keeps the surface dirty — the table may still hold cell edits, and the
    guard must never err towards silent loss.

    Mount-fires (a page switch re-mounts this chunk) deliver every input at
    once; a population write changes several fields at once. Both are no user
    action — ``unsaved.single_trigger`` keeps the watch idle for them.
    """
    if not unsaved.single_trigger():
        # renderer page-mount or a population write, not a user edit
        raise dash.exceptions.PreventUpdate
    if ctx.triggered_id == "mg-tbl-src":
        if _timestamp is None:
            # value-less fire, e.g. a remount of the table
            raise dash.exceptions.PreventUpdate
        return unsaved.mark_dirty(dirty, "mg-btn-save-src")
    if snapshot is None:
        # no population yet — there is no edit state to protect
        raise dash.exceptions.PreventUpdate
    values = [
        name,
        path,
        classification,
        skiprows,
        namespace,
        sequence,
        adapter,
        standardization,
        preprocessing,
        stdpath,
    ]
    if values != snapshot:
        return unsaved.mark_dirty(dirty, "mg-btn-save-src")
    raise dash.exceptions.PreventUpdate


# Structural edits (add / delete source) are server-side writes the table
# timestamp cannot see — their buttons mark the surface directly (ADR 0049)
unsaved.register_button_watch(app, "mg-btn-add-src", "mg-btn-save-src")
unsaved.register_button_watch(app, "mg-btn-delete-dag-src", "mg-btn-save-src")


# ── Source file preview (Table View) ─────────────────────────────────────────


def _read_source_preview(
    src_row: dict, project_path: str | None, n_rows: int = 10
) -> tuple:
    """Read the first *n_rows* of a source file for the Table-View preview.

    Returns ``(df, message)`` where exactly one element is ``None``. A message
    is returned for unsupported adapters (MSSQL, unstructured) or read errors
    instead of raising — the preview must never crash the column-mapping view.
    """
    from pathlib import Path

    import pandas as pd

    adapter = str(src_row.get("Adapter") or "").strip()
    raw_path = str(src_row.get("path") or "").strip()
    if not raw_path:
        return None, "Source has no file path."
    if adapter == "MSSQL":
        return None, "MSSQL sources cannot be previewed as rows."
    if adapter in {"PDF", "Word", "Markdown"}:
        return None, f"{adapter} sources have no tabular row preview."

    target = Path(raw_path)
    if not target.is_absolute():
        target = Path(project_path or ".") / target

    sheet_name = src_row.get("sheet_name")
    skiprows = src_row.get("skiprows")
    skip = int(skiprows) if str(skiprows or "").strip().isdigit() else None

    try:
        if adapter == "Excel":
            df = pd.read_excel(
                target, sheet_name=sheet_name or 0, skiprows=skip, nrows=n_rows
            )
        elif adapter == "csv":
            from ofact.env.data_integration.preprocessing.adapter.table import (
                find_delimiter,
            )

            df = pd.read_csv(
                target, sep=find_delimiter(str(target)), skiprows=skip, nrows=n_rows
            )
        else:
            # No adapter chosen yet — fall back to the file extension.
            suffix = target.suffix.lower()
            if suffix in {".xlsx", ".xls"}:
                df = pd.read_excel(
                    target, sheet_name=sheet_name or 0, skiprows=skip, nrows=n_rows
                )
            elif suffix == ".csv":
                df = pd.read_csv(target, skiprows=skip, nrows=n_rows)
            else:
                return None, f"Cannot preview adapter '{adapter or '—'}'."
    except Exception as exc:  # preview must never crash the UI
        return None, f"⚠️ {exc}"

    # Stringify headers so DataTable column ids match the record keys
    # (headerless CSVs yield integer column names).
    df.columns = [str(c) for c in df.columns]
    return df.fillna(""), None


@app.callback(
    Output("mg-div-src-preview", "style"),
    Output("mg-hdr-src-preview", "children"),
    Output("mg-src-preview-table", "columns"),
    Output("mg-src-preview-table", "data"),
    Output("mg-msg-src-preview", "children"),
    Output("mg-store-src-preview-collapsed", "data", allow_duplicate=True),
    Input("mg-dd-col-source", "value"),
    State("mg-tbl-src", "data"),
    State("mg-store-project-path", "data"),
    prevent_initial_call=True,
)
def load_source_preview(source, src_rows, project_path):
    """Render the first 10 rows of the selected source's file above the table.

    Resets the fold to expanded so the rows are visible the moment a source is
    picked, per the Table-View requirement.
    """
    if not source:
        return (
            {"display": "none"},
            dash.no_update,
            [],
            [],
            dash.no_update,
            False,
        )

    src_row = next(
        (
            r
            for r in (src_rows or [])
            if str(r.get("source", "")).strip() == str(source).strip()
        ),
        None,
    )
    if src_row is None:
        return (
            {"display": "none"},
            dash.no_update,
            [],
            [],
            dash.no_update,
            False,
        )

    header = f"📄 File preview — {source} (first 10 rows)"
    df, message = _read_source_preview(src_row, project_path, n_rows=10)
    if df is None:
        return (
            {"display": "block"},
            header,
            [],
            [],
            html.Span(message or "", style={"color": "#e67e22"}),
            False,
        )

    columns = [{"name": str(c), "id": str(c)} for c in df.columns]
    data = df.to_dict("records")
    return {"display": "block"}, header, columns, data, "", False


@app.callback(
    Output("mg-store-src-preview-collapsed", "data", allow_duplicate=True),
    Input("mg-btn-toggle-src-preview", "n_clicks"),
    State("mg-store-src-preview-collapsed", "data"),
    prevent_initial_call=True,
)
def toggle_src_preview(_clicks, collapsed):
    """Fold/unfold the file-preview body — the header stays visible."""
    return not (True if collapsed is None else bool(collapsed))


@app.callback(
    Output("mg-div-src-preview-body", "style"),
    Output("mg-span-src-preview-caret", "children"),
    Input("mg-store-src-preview-collapsed", "data"),
)
def render_src_preview_fold(collapsed):
    """Reflect the preview fold state on the body container and caret."""
    folded = True if collapsed is None else bool(collapsed)
    return (
        {"display": "none"} if folded else {"display": "block"},
        "▸" if folded else "▾",
    )
