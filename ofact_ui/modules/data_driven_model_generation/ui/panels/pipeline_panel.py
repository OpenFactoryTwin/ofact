# This file was developed with AI assistance.
"""
ui/panels/pipeline_panel.py

Complete Component-ID inventory
─────────────────────────────────────────────────────────────────────────────
Stores
  store-exec-state              step-status dict
  store-dag-node-key            last clicked node key
  store-dag-run-trigger         run-zone click payload
  store-dag-src-idx             clicked source-row index
  store-dag-gen-col             selected general node's YAML column

Intervals
  interval-exec-poll            400 ms
  interval-store-poll           1 s

Top bar
  btn-to-col-mapping            ← view_callbacks.py  (was btn-goto-col-mapping)

Left column
  btn-run-all
  btn-reset-pipeline
  btn-show-step-result
  msg-run-step
  input-store-filename
  chk-store-models              Static / Dynamic State Model (ADR 0026)
  btn-store-results
  msg-store-results
  msg-data-gaps                 data gaps of the pipeline result
  dag-graph
  log-viewer
  dag-run-section               ← source_callbacks Output (always hidden)
    dag-run-label

Right — Source editor
  panel-src-editor                ← toggle_src_panel: no source yet or source node selected
    hdr-src-editor                ← label inside the fold toggle
    btn-toggle-src-table          ← folds div-src-table
    span-src-caret                ← ▸ / ▾ indicator
    div-src-table › tbl-src       ← collapsible container
    btn-save-src
    tbl-src
    input-src-name                ← add-source row, below the table
    btn-add-src
    msg-src
    dag-src-edit-section          ← source_callbacks populate_edit_panel Output
      dag-src-edit-title
      div-src-general-fields
        edit-src-name / edit-src-path
        edit-src-classification / src-classification-hint
        edit-src-namespace / edit-src-sequence
        edit-src-adapter-dd / src-adapter-hint
        src-adapter-hint          ← Factotum adapter proposal text
        div-src-skiprows › edit-src-skiprows
      div-src-rawpreprocessing › info line (raw preprocessor follows the adapter)
      div-src-standardization  › edit-src-standardization, edit-src-stdpath
      div-src-preprocessing    › edit-src-preprocessing
      msg-dag-src
      btn-delete-dag-src

Right — General editor
  panel-gen-editor
    hdr-gen-editor
    btn-add-gen
    btn-update-dag-gen
    btn-save-gen
    tbl-gen
    msg-gen
    dag-gen-edit-section        ← source_callbacks populate_edit_panel Output
      dag-gen-edit-title        ← dynamic title
      edit-gen-class            ← general_callbacks State
    btn-run-dag-gen-step
    btn-view-result-gen
    msg-dag-gen

Right — Node run
  panel-node-run
    hdr-node-run
    btn-run-node-step
  msg-run-node
  panel-no-selection

Modals
  step-result-modal
    step-result-backdrop
    btn-close-step-result
    dd-step-result-source
    step-result-info
    step-result-shape
    step-result-table
"""

from __future__ import annotations

import pandas as pd
import dash_bootstrap_components as dbc
from dash import dash_table, dcc, html

from ofact.env.data_integration.config import ADAPTER_TYPES
from ofact.env.data_integration.integration_assistant.core.source_classification import (
    ADAPTER_BY_SUFFIX,
    load_source_classifications,
)
from ...dag.builder import build_dag_figure
from styles import (
    BASE_COND,
    DD_STYLE,
    FHG_GREEN,
    FHG_GREEN_DARK,
    ANTHRACITE,
    BORDER,
    WHITE,
    BG_PLOT,
)
from ofact_ui.modules.shared.info_icon import info_icon

from ..tables import simple_table, sources_table
from ..review_layout import STEP_SHAPE_BAR
from modules.factory_visualization import create_layout as _fv_create_layout
from ofact_ui.modules.manual_model_generation.components.nav_grid import nav_grid


# ── helpers ───────────────────────────────────────────────────────────────────


def _field(label: str, component) -> html.Div:
    return html.Div(
        style={"marginBottom": "6px", "width": "100%"},
        children=[
            html.Label(label, className="mg-label", style={"marginBottom": "3px"}),
            component,
        ],
    )


# ── Public factory ────────────────────────────────────────────────────────────


def pipeline_spec_panel(src_df: pd.DataFrame, gen_df: pd.DataFrame) -> html.Div:
    """Return the complete Pipeline Specification panel."""
    initial_fig = build_dag_figure(
        src_df.to_dict("records") if not src_df.empty else [],
        exec_state={},
    )
    return html.Div(
        style={"position": "relative"},
        children=[
            # ── Stores ──────────────────────────────────────
            dcc.Store(id="mg-store-exec-state", storage_type="session", data={}),
            dcc.Store(id="mg-store-dag-node-key", storage_type="session", data=None),
            dcc.Store(id="mg-store-reload-trigger", storage_type="session", data=None),
            dcc.Store(id="mg-store-dag-run-trigger", storage_type="session", data=None),
            dcc.Store(id="mg-store-dag-src-idx", storage_type="session", data=None),
            dcc.Store(id="mg-store-dag-gen-col", storage_type="session", data=None),
            dcc.Store(id="mg-store-dag-gen-params", storage_type="session", data={}),
            dcc.Store(id="mg-store-dag-rc-setup", storage_type="session", data=None),
            dcc.Store(id="mg-store-dag-right-click", storage_type="session", data=None),
            # ADR 0049: population snapshot of the inline source editor
            dcc.Store(
                id="mg-store-src-edit-snapshot", storage_type="session", data=None
            ),
            dcc.Interval(
                id="mg-interval-startup", interval=300, max_intervals=1, n_intervals=0
            ),
            dcc.Interval(
                id="mg-interval-rightclick-poll",
                interval=200,
                n_intervals=0,
                disabled=False,
            ),
            dcc.Store(id="mg-store-pipeline-ready", storage_type="session", data=False),
            dcc.Store(id="mg-store-src-collapsed", storage_type="session", data=True),
            dcc.Interval(
                id="mg-interval-exec-poll", interval=400, disabled=True, n_intervals=0
            ),
            dcc.Interval(
                id="mg-interval-store-poll",
                interval=1_000,
                disabled=True,
                n_intervals=0,
            ),
            # ── Top status bar ────────────────────────────────────────────────
            html.Div(
                id="mg-msg-pipeline-init",
                style={"fontSize": "13px", "minHeight": "20px", "marginBottom": "8px"},
            ),
            # ── Empty state ───────────────────────────────────────────────────────────────
            html.Div(
                id="mg-pipeline-empty-state",
                children="No Pipeline Specification loaded",
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "center",
                    "height": "55vh",
                    "fontSize": "22px",
                    "fontWeight": "600",
                    "color": "#b0b8c4",
                    "letterSpacing": "0.3px",
                },
            ),
            # ── Manual-mode nav grid ────────────────────────────────────────────────────
            nav_grid(),
            # ── Main content ──────────────────────────────────────────────────────────────
            html.Div(
                id="mg-pipeline-main-content",
                style={"position": "relative", "minHeight": "400px", "display": "none"},
                children=[_left_column(initial_fig, src_df, gen_df)],
            ),
            # ── dag-run-section ───────────────────────────────────────────────
            # Always display:none.
            # source_callbacks.populate_edit_panel writes .style and
            # dag-run-label.children on every DAG click.
            html.Div(
                id="mg-dag-run-section",
                style={"display": "none"},
                children=[html.Span(id="mg-dag-run-label", children="")],
            ),
        ],
    )


# ── Section builders ──────────────────────────────────────────────────────────


def _mode_controls() -> list:
    """Mode switch Model Generation / Model Update and the State Model to update."""
    return [
        dcc.Dropdown(
            id="mg-pipeline-mode",
            options=[
                {"label": "Model Generation", "value": "MODEL_GENERATION"},
                {"label": "Model Update", "value": "DATA_INTEGRATION"},
            ],
            value="MODEL_GENERATION",
            clearable=False,
            searchable=False,
            style={"width": "190px"},
        ),
        info_icon(
            "mg-info-pipeline-mode",
            "Generation builds a new State Model from the data. "
            "Update adds the data to an existing State Model and overwrites it.",
        ),
        html.Div(
            id="mg-update-state-model-wrap",
            style={"display": "none"},
            children=[
                dcc.Dropdown(
                    id="mg-update-state-model",
                    placeholder="State Model to update",
                    style={"width": "260px"},
                    clearable=False,
                ),
                info_icon(
                    "mg-info-update-state-model",
                    "Static State Model of the project; it is overwritten, "
                    "the Process Executions are stored as .pkl in data/.",
                ),
            ],
        ),
    ]


def _left_column(initial_fig, src_df: pd.DataFrame, gen_df: pd.DataFrame) -> html.Div:
    return html.Div(
        style={"width": "100%"},
        children=[
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "space-between",  # ← left + right
                    "gap": "8px",
                    "flexWrap": "wrap",
                    "marginBottom": "8px",
                },
                children=[
                    # ── left: control ──────────────────────────────────
                    html.Div(
                        style={"display": "flex", "alignItems": "center", "gap": "8px"},
                        children=[
                            *_mode_controls(),
                            dbc.Button(
                                [
                                    html.I(className="fa-solid fa-forward-fast me-1"),
                                    "Run All",
                                ],
                                id="mg-btn-run-all",
                                n_clicks=0,
                                disabled=True,
                            ),
                            dbc.Button(
                                [html.I(className="fa-solid fa-rotate me-1"), "Reset"],
                                id="mg-btn-reset-pipeline",
                                n_clicks=0,
                                color="secondary",
                            ),
                            dbc.Button(
                                [
                                    html.I(
                                        className="fa-solid fa-clipboard-check me-1"
                                    ),
                                    "Automatic Decisions Review",
                                ],
                                id="mg-btn-open-decisions-review",
                                n_clicks=0,
                                color="warning",
                                title="Review the subtype classifications "
                                "(ADR 0041) and the proposed availability "
                                "modes (ADR 0045)",
                            ),
                            dbc.Button(
                                [
                                    html.I(className="fa-solid fa-clipboard-list me-1"),
                                    "Step Results",
                                ],
                                id="mg-btn-show-step-result",
                                n_clicks=0,
                                color="info",
                            ),
                            html.Div(
                                id="mg-msg-run-step",
                                style={"fontSize": "13px", "minHeight": "20px"},
                            ),
                        ],
                    ),
                    # ── right: Export ────────────────────────────────────
                    html.Div(
                        style={"display": "flex", "alignItems": "center", "gap": "8px"},
                        children=[
                            html.Label(
                                "Export filename:",
                                className="mg-label",
                                style={"marginBottom": "0", "whiteSpace": "nowrap"},
                            ),
                            dbc.Input(
                                id="mg-input-store-filename",
                                type="text",
                                placeholder="generated_model",
                                style={"width": "190px"},
                            ),
                            dbc.Checklist(
                                id="mg-chk-store-models",
                                options=[
                                    {
                                        "label": html.Span(
                                            "Static State Model",
                                            title="Structure and Orders, no "
                                            "history — input of the simulation",
                                        ),
                                        "value": "static",
                                    },
                                    {
                                        "label": html.Span(
                                            "Dynamic State Model",
                                            title="Incl. executed "
                                            "ProcessExecutions — input of the "
                                            "replay",
                                        ),
                                        "value": "dynamic",
                                    },
                                ],
                                value=["static", "dynamic"],
                                inline=True,
                                style={"fontSize": "13px"},
                            ),
                            dbc.Button(
                                [
                                    html.I(className="fa-solid fa-floppy-disk me-1"),
                                    "Store Results",
                                ],
                                id="mg-btn-store-results",
                                n_clicks=0,
                                disabled=True,
                            ),
                            html.Div(
                                id="mg-msg-store-results",
                                style={"fontSize": "13px", "minHeight": "20px"},
                            ),
                            html.Div(
                                id="mg-msg-data-gaps",
                                style={"fontSize": "13px", "color": "#b9770e"},
                            ),
                        ],
                    ),
                ],
            ),
            # DAG graph
            dcc.Graph(
                id="mg-dag-graph",
                figure=initial_fig,
                config={"displayModeBar": False, "scrollZoom": False},
                style={"width": "100%"},
            ),
            # Log viewer
            html.Div(
                style={
                    "marginTop": "10px",
                    "padding": "7px 12px",
                    "backgroundColor": "#f8f9fa",
                    "borderRadius": "4px",
                    "border": "1px solid #dce1e7",
                    "fontSize": "12px",
                    "color": "#555",
                    "minHeight": "30px",
                },
                children=[
                    html.Span("ℹ️  ", style={"color": "#888"}),
                    html.Span(
                        id="mg-log-viewer",
                        children="Execution log available in server console.",
                    ),
                ],
            ),
            _src_editor_panel(src_df),
            _gen_editor_panel(gen_df),
            _node_run_panel(),
            html.Div(
                id="mg-msg-run-node",
                style={"fontSize": "12px", "minHeight": "18px", "marginTop": "6px"},
            ),
        ],
    )


def _src_editor_panel(src_df: pd.DataFrame) -> html.Div:
    """Sources panel — shown while a source node is selected (or none exists
    yet, see source_callbacks.toggle_src_panel); the detail editor opens on
    DAG click."""
    return html.Div(
        id="mg-panel-src-editor",
        className="mg-panel",
        style={"display": "block"},
        children=[
            # ── Header — fold toggle + persist ────────────────────────────────
            # ── Header — fold toggle + persist ────────────────────────────────
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "space-between",
                    "marginBottom": "8px",
                },
                children=[
                    html.Button(
                        id="mg-btn-toggle-src-table",
                        n_clicks=0,
                        title="Show / hide the sources table",
                        # Negative margin keeps the title flush with the panel edge
                        # while the click area stays comfortably large.
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "gap": "10px",
                            "background": "none",
                            "border": "none",
                            "padding": "6px 10px",
                            "margin": "-6px -10px",
                            "borderRadius": "4px",
                            "cursor": "pointer",
                        },
                        children=[
                            html.Span(
                                "▸",
                                id="mg-span-src-caret",
                                style={
                                    "fontSize": "22px",
                                    "lineHeight": "1",
                                    "width": "24px",
                                    "textAlign": "center",
                                    "color": "#1a6fa8",
                                },
                            ),
                            html.H4(
                                id="mg-hdr-src-editor",
                                children="Data Sources",
                                style={
                                    "margin": "0",
                                    "fontSize": "16px",
                                    "color": "#2c3e50",
                                    "fontWeight": "600",
                                },
                            ),
                        ],
                    ),
                    dbc.Button(
                        [html.I(className="fa-solid fa-floppy-disk me-1"), "Save"],
                        id="mg-btn-save-src",
                        n_clicks=0,
                        size="sm",
                    ),
                ],
            ),
            # Sources DataTable — folded by default, toggled via the caret.
            # Stage columns (Standardization, Preprocessing, …) are hidden:
            # their values ride along in the row records (ui/tables.sources_table).
            html.Div(
                id="mg-div-src-table",
                style={"display": "none"},
                children=[sources_table("mg-tbl-src", src_df)],
            ),
            # ── Add-source row — always below the table ───────────────────────
            # Order: source name → adapter type → upload data → path (conditional).
            # Path control: file dropdown for file adapters (Excel/csv/PDF/Word/
            # Markdown, listing matching files under <project>/data), free-text
            # input for MSSQL, disabled hint when no adapter is chosen yet.
            # source_callbacks.add_src:
            #   Input   btn-add-src, input-src-name.n_submit, input-src-path.n_submit
            #   State   input-src-name, dd-src-add-adapter, dd-src-add-path,
            #           input-src-path, tbl-src (data)
            #   Output  tbl-src.data, input-src-name.value, dd-src-add-adapter.value,
            #           dd-src-add-path.value, input-src-path.value, msg-src.children
            # source_callbacks.toggle_src_path_control:
            #   Input   dd-src-add-adapter
            #   Output  dd-src-add-path.style/.disabled, input-src-path.style/.disabled,
            #           input-src-path.placeholder, dd-src-add-path.value, input-src-path.value
            # source_callbacks.populate_src_file_options:
            #   Input   dd-src-add-adapter, store-project-path
            #   Output  dd-src-add-path.options, dd-src-add-path.placeholder
            # source_callbacks.upload_src_data (dcc.Upload "Upload Data"):
            #   Input   upload-src-data.contents, upload-src-data.filename
            #   State   dd-src-add-adapter, store-project-path
            #   Output  dd-src-add-path.options/.placeholder/.value, msg-src.children
            html.Div(
                style={
                    "display": "flex",
                    "gap": "6px",
                    "alignItems": "center",
                    "marginTop": "8px",
                },
                children=[
                    dbc.Input(
                        id="mg-input-src-name",
                        type="text",
                        placeholder="Source name…",
                        style={"width": "180px"},
                    ),
                    dcc.Dropdown(
                        id="mg-dd-src-add-adapter",
                        options=[{"label": v, "value": v} for v in ADAPTER_TYPES],
                        placeholder="Adapter type…",
                        clearable=True,
                        searchable=False,
                        style={**DD_STYLE, "width": "160px"},
                    ),
                    # Upload a raw file from the local system into
                    # <project>/data/ so it appears in the path dropdown
                    # (file adapters). Upload happens as dcc.Upload base64;
                    # the same file dropdown refreshes afterwards.
                    html.Div(
                        dcc.Upload(
                            id="mg-upload-src-data",
                            children=dbc.Button(
                                [
                                    html.I(className="fa-solid fa-file-arrow-up me-1"),
                                    "Upload Data",
                                ],
                                size="sm",
                                color="secondary",
                                outline=True,
                                n_clicks=0,
                            ),
                            accept=",".join(sorted(ADAPTER_BY_SUFFIX)),
                        ),
                        style={"display": "inline-block"},
                    ),
                    dcc.Dropdown(
                        id="mg-dd-src-add-path",
                        options=[],
                        placeholder="Select file…",
                        clearable=True,
                        searchable=True,
                        disabled=True,
                        style={**DD_STYLE, "width": "280px", "display": "none"},
                    ),
                    dbc.Input(
                        id="mg-input-src-path",
                        type="text",
                        placeholder="Select adapter type first",
                        disabled=True,
                        style={"width": "280px"},
                    ),
                    dbc.Button(
                        [html.I(className="fa-solid fa-plus me-1"), "Add source"],
                        id="mg-btn-add-src",
                        n_clicks=0,
                        size="sm",
                        color="success",
                    ),
                ],
            ),
            # Add / save status
            html.Div(
                id="mg-msg-src",
                style={"fontSize": "12px", "marginTop": "6px", "minHeight": "18px"},
            ),
            # ── Inline source detail editor ───────────────────────────────────
            # source_callbacks.populate_edit_panel toggles .style and fills
            # every edit-src-* field; the action row lives inside, so per-source
            # buttons only appear once a source is actually selected.
            html.Div(
                id="mg-dag-src-edit-section",
                style={"display": "none"},
                children=[
                    html.Div(
                        style={
                            "marginTop": "10px",
                            "paddingTop": "10px",
                            "borderTop": "1px solid #eee",
                        },
                        children=[
                            html.H5(
                                id="mg-dag-src-edit-title",
                                children="",
                                style={
                                    "margin": "0 0 10px 0",
                                    "fontSize": "13px",
                                    "color": "#1a6fa8",
                                    "fontWeight": "600",
                                },
                            ),
                            # ── Group 1: General fields ───────────────────────
                            html.Div(
                                id="mg-div-src-general-fields",
                                style={"display": "none"},
                                children=[
                                    _field(
                                        "Source name",
                                        dbc.Input(
                                            id="mg-edit-src-name",
                                            type="text",
                                            placeholder="name…",
                                            debounce=True,
                                            style={"width": "100%"},
                                        ),
                                    ),
                                    _field(
                                        "File path",
                                        dbc.Input(
                                            id="mg-edit-src-path",
                                            type="text",
                                            placeholder="…/data/file.xlsx",
                                            debounce=True,
                                            style={"width": "100%"},
                                        ),
                                    ),
                                    _field(
                                        "Classification",
                                        dcc.Dropdown(
                                            id="mg-edit-src-classification",
                                            options=[
                                                {"label": c, "value": c}
                                                for c in load_source_classifications()
                                            ],
                                            placeholder="Not classified…",
                                            clearable=True,
                                            searchable=True,
                                            style={**DD_STYLE, "width": "100%"},
                                        ),
                                    ),
                                    # Filled by Factotum's proposal (read-only hint).
                                    html.Div(
                                        id="mg-src-classification-hint",
                                        style={
                                            "fontSize": "11px",
                                            "color": "#7f8c8d",
                                            "margin": "-2px 0 8px 0",
                                            "minHeight": "14px",
                                        },
                                    ),
                                    _field(
                                        "Name space",
                                        dbc.Input(
                                            id="mg-edit-src-namespace",
                                            type="text",
                                            placeholder="namespace…",
                                            debounce=True,
                                            style={"width": "100%"},
                                        ),
                                    ),
                                    _field(
                                        "Sequence",
                                        dbc.Input(
                                            id="mg-edit-src-sequence",
                                            type="text",
                                            placeholder="sequence…",
                                            debounce=True,
                                            style={"width": "100%"},
                                        ),
                                    ),
                                    _field(
                                        "Adapter type",
                                        dcc.Dropdown(
                                            id="mg-edit-src-adapter-dd",
                                            options=[
                                                {"label": v, "value": v}
                                                for v in ADAPTER_TYPES
                                            ],
                                            placeholder="Select adapter…",
                                            clearable=True,
                                            searchable=False,
                                            style={**DD_STYLE, "width": "100%"},
                                        ),
                                    ),
                                    # Filled by Factotum's adapter proposal (read-only hint).
                                    html.Div(
                                        id="mg-src-adapter-hint",
                                        style={
                                            "fontSize": "11px",
                                            "color": "#7f8c8d",
                                            "margin": "-2px 0 8px 0",
                                            "minHeight": "14px",
                                        },
                                    ),
                                    html.Div(
                                        id="mg-div-src-skiprows",
                                        style={"display": "none"},
                                        children=[
                                            _field(
                                                "Skip rows",
                                                dbc.Input(
                                                    id="mg-edit-src-skiprows",
                                                    type="number",
                                                    min=0,
                                                    placeholder="0",
                                                    style={"width": "90px"},
                                                ),
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            # ── Group 2: Raw Preprocessing ────────────────────
                            # No configurable building block: step_executor
                            # derives the raw preprocessor from the adapter
                            # type (Spreadsheet / Database) per source.
                            html.Div(
                                id="mg-div-src-rawpreprocessing",
                                style={"display": "none"},
                                children=[
                                    html.P(
                                        "ℹ️ Raw preprocessing is derived "
                                        "automatically from the adapter type "
                                        "— nothing to configure here.",
                                        style={
                                            "fontSize": "11px",
                                            "color": "#7f8c8d",
                                            "margin": "0 0 8px 0",
                                        },
                                    ),
                                ],
                            ),
                            # ── Group 3: Standardization ──────────────────────
                            html.Div(
                                id="mg-div-src-standardization",
                                style={"display": "none"},
                                children=[
                                    _field(
                                        "Standardization",
                                        dbc.Input(
                                            id="mg-edit-src-standardization",
                                            type="text",
                                            placeholder="Standardization config…",
                                            debounce=True,
                                            style={"width": "100%"},
                                        ),
                                    ),
                                    _field(
                                        "Standardized data path",
                                        dbc.Input(
                                            id="mg-edit-src-stdpath",
                                            type="text",
                                            placeholder="…/standardized/",
                                            debounce=True,
                                            style={"width": "100%"},
                                        ),
                                    ),
                                ],
                            ),
                            # ── Group 4: Preprocessing ────────────────────────
                            html.Div(
                                id="mg-div-src-preprocessing",
                                style={"display": "none"},
                                children=[
                                    _field(
                                        "Preprocessing",
                                        dbc.Input(
                                            id="mg-edit-src-preprocessing",
                                            type="text",
                                            placeholder="Preprocessing config…",
                                            debounce=True,
                                            style={"width": "100%"},
                                        ),
                                    ),
                                ],
                            ),
                        ],
                    ),
                    # ── Action row — scoped to the selected source ─────────────
                    # Preprocessing runs via the Pipeline View (DAG node-click /
                    # node-run panel); result inspection via the gen editor's
                    # "View Result" button. Source-scoped run/view removed.
                    html.Div(
                        style={
                            "marginTop": "10px",
                            "paddingTop": "8px",
                            "borderTop": "1px solid #eee",
                            "display": "flex",
                            "gap": "6px",
                            "alignItems": "center",
                            "flexWrap": "wrap",
                        },
                        children=[
                            html.Div(
                                id="mg-msg-dag-src",
                                style={
                                    "fontSize": "12px",
                                    "minHeight": "18px",
                                    "flex": "1",
                                },
                            ),
                            dbc.Button(
                                [
                                    html.I(className="fa-solid fa-trash me-1"),
                                    "Delete source",
                                ],
                                id="mg-btn-delete-dag-src",
                                n_clicks=0,
                                size="sm",
                                color="danger",
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )


def _gen_editor_panel(gen_df: pd.DataFrame) -> html.Div:
    return html.Div(
        id="mg-panel-gen-editor",
        className="mg-panel",
        style={"display": "none"},
        children=[
            # Header
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "space-between",
                    "marginBottom": "10px",
                },
                children=[
                    html.H4(
                        id="mg-hdr-gen-editor",
                        children="Node Configuration",
                        style={
                            "margin": "0",
                            "fontSize": "15px",
                            "color": "#2c3e50",
                            "fontWeight": "600",
                        },
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "6px"},
                        children=[
                            dbc.Button(
                                [html.I(className="fa-solid fa-plus me-1"), "Add"],
                                id="mg-btn-add-gen",
                                n_clicks=0,
                                size="sm",
                                color="success",
                            ),
                            dbc.Button(
                                [html.I(className="fa-solid fa-rotate me-1"), "Reload"],
                                id="mg-btn-update-dag-gen",
                                n_clicks=0,
                                size="sm",
                                color="secondary",
                            ),
                            dbc.Button(
                                [
                                    html.I(className="fa-solid fa-floppy-disk me-1"),
                                    "Save",
                                ],
                                id="mg-btn-save-gen",
                                n_clicks=0,
                                size="sm",
                            ),
                        ],
                    ),
                ],
            ),
            # General config DataTable
            simple_table("mg-tbl-gen", gen_df),
            # Save status
            html.Div(
                id="mg-msg-gen",
                style={"fontSize": "12px", "marginTop": "6px", "minHeight": "18px"},
            ),
            # ── Inline general-node detail editor ─────────────────────────────
            # source_callbacks.populate_edit_panel:
            #   Output  dag-gen-edit-section.style   (show/hide)
            #           dag-gen-edit-title.children  (dynamic label)
            #           edit-gen-class.value
            #           store-dag-gen-col.data
            # general_callbacks.update_gen_from_dag:
            #   State   edit-gen-class.value
            html.Div(
                id="mg-dag-gen-edit-section",
                style={"display": "none"},
                children=[
                    html.Div(
                        style={
                            "marginTop": "10px",
                            "paddingTop": "10px",
                            "borderTop": "1px solid #eee",
                        },
                        children=[
                            html.H5(
                                id="mg-dag-gen-edit-title",
                                children="",
                                style={
                                    "margin": "0 0 10px 0",
                                    "fontSize": "13px",
                                    "color": "#6c3483",
                                    "fontWeight": "600",
                                },
                            ),
                            _field(
                                "Class",
                                dbc.Input(
                                    id="mg-edit-gen-class",
                                    type="text",
                                    placeholder="Class name…",
                                    debounce=True,
                                    style={"width": "100%"},
                                ),
                            ),
                            # ── Dynamic parameter form (rendered by manual_model_generation) ──
                            html.Div(id="mg-dag-gen-parameter-form"),
                            # ── Process Time Model settings (only for ProcessModelUpdate) ──
                            html.Div(
                                id="mg-div-gen-process-time-model-fields",
                                style={"display": "none"},
                                children=[
                                    html.Hr(
                                        style={
                                            "margin": "10px 0 8px 0",
                                            "borderColor": "#eee",
                                        }
                                    ),
                                    html.Span(
                                        "Process Time Model",
                                        style={
                                            "fontSize": "11px",
                                            "color": "#888",
                                            "fontWeight": "600",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.5px",
                                        },
                                    ),
                                    html.Div(
                                        style={"marginTop": "8px"},
                                        children=[
                                            _field(
                                                "Distribution Type",
                                                dcc.Dropdown(
                                                    id="mg-edit-gen-distribution-type",
                                                    options=[
                                                        {
                                                            "label": "SingleValue",
                                                            "value": "SingleValue",
                                                        },
                                                        {
                                                            "label": "NormalDistribution",
                                                            "value": "NormalDistribution",
                                                        },
                                                        {
                                                            "label": "AdvancedModel",
                                                            "value": "AdvancedModel",
                                                        },
                                                    ],
                                                    placeholder="None (auto-select)…",
                                                    clearable=True,
                                                    style={**DD_STYLE, "width": "100%"},
                                                ),
                                            ),
                                            _field(
                                                "Outlier Handling",
                                                dcc.Dropdown(
                                                    id="mg-edit-gen-outlier-handling",
                                                    options=[
                                                        {
                                                            "label": "True  (clean outliers)",
                                                            "value": "true",
                                                        },
                                                        {
                                                            "label": "False (keep outliers)",
                                                            "value": "false",
                                                        },
                                                    ],
                                                    placeholder="None (use default)…",
                                                    clearable=True,
                                                    style={**DD_STYLE, "width": "100%"},
                                                ),
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            # Action row
            html.Div(
                style={
                    "marginTop": "10px",
                    "paddingTop": "8px",
                    "borderTop": "1px solid #eee",
                    "display": "flex",
                    "gap": "6px",
                    "alignItems": "center",
                    "flexWrap": "wrap",
                },
                children=[
                    dbc.Button(
                        [html.I(className="fa-solid fa-play me-1"), "Run Step"],
                        id="mg-btn-run-dag-gen-step",
                        n_clicks=0,
                        disabled=True,
                        size="sm",
                    ),
                    dbc.Button(
                        [html.I(className="fa-solid fa-eye me-1"), "View Result"],
                        id="mg-btn-view-result-gen",
                        n_clicks=0,
                        size="sm",
                        color="info",
                    ),
                    html.Div(
                        id="mg-msg-dag-gen",
                        style={"fontSize": "12px", "minHeight": "18px"},
                    ),
                ],
            ),
        ],
    )


def _node_run_panel() -> html.Div:
    return html.Div(
        id="mg-panel-node-run",
        className="mg-panel",
        style={"display": "none"},
        children=[
            html.H4(
                id="mg-hdr-node-run",
                children="Run Node Step",
                style={
                    "margin": "0 0 10px 0",
                    "fontSize": "15px",
                    "color": "#2c3e50",
                    "fontWeight": "600",
                },
            ),
            dbc.Button(
                [html.I(className="fa-solid fa-play me-1"), "Execute"],
                id="mg-btn-run-node-step",
                n_clicks=0,
                disabled=True,
            ),
        ],
    )


def step_result_modal() -> html.Div:
    """
    App-level fullscreen step-result modal.

    Rendered at root so it is reachable from any tab.
    Trigger button (btn-show-step-result) lives in pipeline_panel.
    """
    _CARD = {
        "backgroundColor": "#fff",
        "border": "1px solid #dce1e7",
        "borderRadius": "6px",
        "padding": "8px",
        "marginBottom": "16px",
        "flex": "1",
        "minWidth": "0",
    }
    return html.Div(
        id="mg-step-result-modal",
        style={"display": "none"},
        children=[
            # Clickable backdrop
            html.Div(
                id="mg-step-result-backdrop",
                style={
                    "position": "fixed",
                    "top": "0",
                    "left": "0",
                    "width": "100vw",
                    "height": "100vh",
                    "backgroundColor": "rgba(0,0,0,0.45)",
                    "zIndex": "999",
                    "cursor": "pointer",
                },
            ),
            # Full-screen panel
            html.Div(
                style={
                    "position": "fixed",
                    "top": "0",
                    "left": "0",
                    "width": "100vw",
                    "height": "100vh",
                    "zIndex": "1000",
                    "backgroundColor": "#fff",
                    "display": "flex",
                    "flexDirection": "column",
                    "overflow": "hidden",
                },
                children=[
                    # ── Sticky header ─────────────────────────────────────────
                    html.Div(
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "justifyContent": "space-between",
                            "padding": "10px 24px",
                            "backgroundColor": "#2c3e50",
                            "flexShrink": "0",
                        },
                        children=[
                            html.Div(
                                style={
                                    "display": "flex",
                                    "alignItems": "center",
                                    "gap": "16px",
                                    "flex": "1",
                                },
                                children=[
                                    html.H4(
                                        "📋  Step Results",
                                        style={
                                            "margin": "0",
                                            "color": "#fff",
                                            "fontSize": "15px",
                                            "whiteSpace": "nowrap",
                                        },
                                    ),
                                ],
                            ),
                            dbc.Button(
                                [html.I(className="fa-solid fa-xmark me-1"), "Close"],
                                id="mg-btn-close-step-result",
                                n_clicks=0,
                                color="secondary",
                                outline=True,
                            ),
                        ],
                    ),
                    # ── Step tabs (Adapter / Preprocessing / State Model) ───────
                    # the dropdown in the header lists the results of the
                    # active tab (user, 2026-12-02)
                    html.Div(
                        id="mg-step-result-tab-bar",
                        style={
                            "display": "flex",
                            "gap": "0",
                            "paddingLeft": "8px",
                            "borderBottom": "1px solid #dce1e7",
                            "backgroundColor": "#fafbfc",
                            "flexShrink": "0",
                        },
                        children=[
                            dbc.Button(
                                label,
                                id=f"mg-btn-step-tab-{group}",
                                n_clicks=0,
                                className="mg-subtab-inactive",
                            )
                            for group, label in (
                                ("raw", "🔌  Adapter"),
                                ("prep", "🧹  Preprocessing"),
                                ("sm", "🏭  State Model"),
                            )
                        ],
                    ),
                    # ── Results of the active tab (below the tabs) ─────────────
                    html.Div(
                        id="mg-step-result-source-pick",
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "gap": "12px",
                            "padding": "8px 24px",
                            "borderBottom": "1px solid #dce1e7",
                            "flexShrink": "0",
                        },
                        children=[
                            dcc.Dropdown(
                                id="mg-dd-step-result-source",
                                options=[],
                                placeholder="Select result…",
                                clearable=False,
                                searchable=False,
                                style={
                                    **DD_STYLE,
                                    "width": "420px",
                                    "backgroundColor": "#fff",
                                },
                            ),
                            html.Div(
                                id="mg-step-result-info",
                                style={"fontSize": "12px", "color": "#6c757d"},
                            ),
                        ],
                    ),
                    # ── Shape bar (empty for graph-only sections) ─────────────
                    html.Div(
                        id="mg-step-result-shape",
                        style=STEP_SHAPE_BAR,
                    ),
                    # ── Scrollable content area ───────────────────────────────
                    html.Div(
                        style={"flex": "1", "overflow": "auto"},
                        children=[
                            # ── Section 1: DataTable (Standard) ───────────────
                            html.Div(
                                id="mg-step-result-table-section",
                                style={"padding": "16px 24px"},
                                children=[
                                    dash_table.DataTable(
                                        id="mg-step-result-table",
                                        data=[],
                                        columns=[],
                                        page_size=100,
                                        filter_action="native",
                                        sort_action="native",
                                        style_table={
                                            "overflowX": "auto",
                                            "minHeight": "calc(100vh - 140px)",
                                        },
                                        style_cell={
                                            "textAlign": "left",
                                            "padding": "5px 12px",
                                            "fontSize": "13px",
                                            "maxWidth": "300px",
                                            "overflow": "hidden",
                                            "textOverflow": "ellipsis",
                                            "whiteSpace": "nowrap",
                                        },
                                        style_header={
                                            "backgroundColor": "#2c3e50",
                                            "color": "#fff",
                                            "fontWeight": "bold",
                                            "fontSize": "13px",
                                        },
                                        style_data_conditional=BASE_COND,
                                    ),
                                ],
                            ),
                            # ── Section 2: Process Model Graphs ───────────────
                            # step-result-graph-section — NUR diese 2 Charts:
                            html.Div(
                                id="mg-step-result-graph-section",
                                style={"display": "none", "padding": "16px 24px"},
                                children=[
                                    html.H5(
                                        "Process Model Results",
                                        style={
                                            "margin": "0 0 16px 0",
                                            "color": "#2c3e50",
                                            "fontSize": "15px",
                                        },
                                    ),
                                    html.Div(
                                        dcc.Graph(
                                            id="mg-ma-process-network",
                                            config={"displayModeBar": False},
                                        ),
                                        style=_CARD,
                                    ),
                                    html.Div(
                                        dcc.Graph(
                                            id="mg-ma-process-overview",
                                            config={"displayModeBar": False},
                                        ),
                                        style={**_CARD, "flex": "unset"},
                                    ),
                                ],
                            ),
                            # ── Section 3: Factory Layout (fv plugin embed) ────
                            # moved from the main "factory-layout" view into
                            # the modal (2026-11-27): fv-* ids must stay unique
                            html.Div(
                                id="mg-step-result-layout-section",
                                style={"display": "none", "padding": "16px 24px"},
                                children=[_fv_create_layout()],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )


def store_result_modal() -> html.Div:
    """Compact confirmation dialog shown after the State Model is stored.

    Rendered at root (see layout.py) so it is reachable from any tab. The
    friendly message is written to ``store-result-msg`` by
    ``execution_callbacks.poll_store_status``; closing is handled by
    ``btn-close-store-result`` and the clickable backdrop.
    """
    return html.Div(
        id="mg-store-result-modal",
        style={"display": "none"},
        children=[
            # Clickable backdrop
            html.Div(
                id="mg-store-result-backdrop",
                style={
                    "position": "fixed",
                    "top": "0",
                    "left": "0",
                    "width": "100vw",
                    "height": "100vh",
                    "backgroundColor": "rgba(0,0,0,0.45)",
                    "zIndex": "1001",
                    "cursor": "pointer",
                },
            ),
            # Centered card
            html.Div(
                style={
                    "position": "fixed",
                    "top": "50%",
                    "left": "50%",
                    "transform": "translate(-50%, -50%)",
                    "zIndex": "1002",
                    "backgroundColor": WHITE,
                    "borderRadius": "10px",
                    "boxShadow": "0 12px 48px rgba(0,0,0,0.3)",
                    "maxWidth": "520px",
                    "width": "90vw",
                    "overflow": "hidden",
                    "border": f"1px solid {BORDER}",
                },
                children=[
                    # ── Header band (brand green) ────────────────────────
                    html.Div(
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "gap": "14px",
                            "padding": "20px 24px",
                            "background": (
                                f"linear-gradient(135deg, {FHG_GREEN} 0%, "
                                f"{FHG_GREEN_DARK} 100%)"
                            ),
                        },
                        children=[
                            # Circular checkmark badge
                            html.Div(
                                "✓",
                                style={
                                    "display": "flex",
                                    "alignItems": "center",
                                    "justifyContent": "center",
                                    "width": "40px",
                                    "height": "40px",
                                    "borderRadius": "50%",
                                    "backgroundColor": "rgba(255,255,255,0.2)",
                                    "border": "2px solid rgba(255,255,255,0.85)",
                                    "color": WHITE,
                                    "fontSize": "22px",
                                    "fontWeight": "700",
                                    "lineHeight": "1",
                                    "flexShrink": "0",
                                },
                            ),
                            html.H4(
                                "State Model Saved",
                                style={
                                    "margin": "0",
                                    "fontSize": "17px",
                                    "color": WHITE,
                                    "fontWeight": "600",
                                    "letterSpacing": "0.2px",
                                },
                            ),
                        ],
                    ),
                    # ── Body ────────────────────────────────────────────
                    html.Div(
                        id="mg-store-result-msg",
                        style={
                            "padding": "22px 24px 8px 24px",
                            "fontSize": "14px",
                            "color": ANTHRACITE,
                            "lineHeight": "1.6",
                        },
                    ),
                    # ── Footer ──────────────────────────────────────────
                    html.Div(
                        style={
                            "display": "flex",
                            "justifyContent": "flex-end",
                            "padding": "14px 24px 20px 24px",
                            "backgroundColor": BG_PLOT,
                            "borderTop": f"1px solid {BORDER}",
                        },
                        children=[
                            dbc.Button(
                                "OK",
                                id="mg-btn-close-store-result",
                                n_clicks=0,
                                color="success",
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )
