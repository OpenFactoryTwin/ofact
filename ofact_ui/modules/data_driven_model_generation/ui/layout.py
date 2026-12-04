# This file was developed with AI assistance.
"""
ui/layout.py – Root application layout.

Example: create_layout() -> html.Div(header, tab bars, views, modals)
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
import dash_bootstrap_components as dbc
from dash import dcc, html

from ofact.env.data_integration.config import PIPELINE_CONFIG_PATH
from ofact.paths import expand_root_dir_token
from ..file_io.yaml_io import load_columns, load_general, load_sources
from ..utils.spec_files import spec_options
from modules import factotum
from styles import (
    BTN_DEL,
    BTN_NEW,
    BTN_SAVE,
    DD_STYLE,
    INPUT_STYLE,
    TITLE_COLOR,
)
from ofact_ui.modules.agent_model_adaption import (
    create_layout as _adaption_create_layout,
)
from ofact_ui.modules.shared.state.store import (
    STORE_DIRTY,
    STORE_SAVE_REQUEST,
    STORE_UNSAVED_PENDING,
)
from modules.shared.project_discovery import find_projects_base, scan_project_options
from .panels.col_mapping_panel import col_mapping_panel
from .panels.pipeline_panel import (
    pipeline_spec_panel,
    step_result_modal,
    store_result_modal,
)
from .panels.decisions_review_modal import decisions_review_modal

# ── Dev shortcuts (local dev_config.yaml, env override, empty = start from scratch) ─
_DEV_CONFIG_FILE = Path(__file__).resolve().parent.parent / "dev_config.yaml"


def _load_dev_paths() -> tuple[str, str]:
    """Return (dev_project, dev_config) read from local dev_config.yaml.

    Environment variables OFACT_DEV_PROJECT / OFACT_DEV_CONFIG take precedence
    over the file; an absent or unreadable file yields empty strings so the
    app starts from scratch. A ``${ROOT_DIR}`` token in either path expands
    against the repo root (:func:`ofact.paths.expand_root_dir_token`).
    """
    project = config = ""
    if _DEV_CONFIG_FILE.is_file():
        try:
            with open(_DEV_CONFIG_FILE, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            project = str(data.get("dev_project") or "")
            config = str(data.get("dev_config") or "")
        except (OSError, yaml.YAMLError):
            pass
    project = os.getenv("OFACT_DEV_PROJECT", project)
    config = os.getenv("OFACT_DEV_CONFIG", config)
    project = str(expand_root_dir_token(project)) if project else ""
    config = str(expand_root_dir_token(config)) if config else ""
    return project, config


_DEV_PROJECT, _DEV_CONFIG_RAW = _load_dev_paths()
_DEV_CONFIG = _DEV_CONFIG_RAW or (
    f"{_DEV_PROJECT}/models/generation/pipeline_spec.yaml" if _DEV_PROJECT else ""
)
# Config offered when the user picks the data-driven path (dev shortcut only).
_INITIAL_CONFIG = _DEV_CONFIG or PIPELINE_CONFIG_PATH

# Shared with callbacks/model_choice_callbacks.py — the modal lives in this layout.
MODAL_OVERLAY_SHOW = {
    "position": "fixed",
    "top": 0,
    "left": 0,
    "right": 0,
    "bottom": 0,
    "backgroundColor": "rgba(0,0,0,0.45)",
    # Beat every other fixed overlay (chat window, step-result modal).
    "zIndex": 2147483000,
    "pointerEvents": "auto",
    "display": "flex",
    "alignItems": "center",
    "justifyContent": "center",
}
MODAL_OVERLAY_HIDE = {"display": "none"}

# Inline fallback card — in the normal document flow, so nothing can cover it.
CHOICE_CARD_SHOW = {
    "display": "block",
    "textAlign": "center",
    "backgroundColor": "#f8fbfd",
    "border": "1px solid #dce1e7",
    "borderRadius": "8px",
    "padding": "18px",
    "marginTop": "14px",
}
CHOICE_CARD_HIDE = {"display": "none"}

# Project dropdown options — computed once at startup from the workspace projects/ dir.
_PROJECT_OPTIONS = scan_project_options(find_projects_base())


def _choice_buttons(suffix: str = "") -> html.Div:
    """The two mode buttons; rendered in the modal and in the inline fallback."""
    return html.Div(
        style={
            "display": "flex",
            "gap": "10px",
            "justifyContent": "center",
            "position": "relative",
            "zIndex": 1,
            "pointerEvents": "auto",
        },
        children=[
            html.Button(
                "🛠️  Create Model manually…",
                id=f"mg-btn-model-choice-manual{suffix}",
                type="button",
                n_clicks=0,
                style=BTN_NEW,
            ),
            html.Button(
                "📊  Create Model from data…",
                id=f"mg-btn-model-choice-from-data{suffix}",
                type="button",
                n_clicks=0,
                style=BTN_SAVE,
            ),
        ],
    )


def _init_config_options(project: str) -> list[dict]:
    """List selectable pipeline configs of a project plus the new/delete entries."""
    if not project:
        return []
    return spec_options(Path(project) / "models" / "generation") + [
        {"label": "🆕  New config…", "value": "__new__"},
        {"label": "🗑️  Delete config…", "value": "__delete__"},
    ]


def _header(standalone: bool = True) -> html.Div:
    """App header: logo, title, project picker and config dropdown.

    Delegates to ``shared.header.create_header`` so the logo, title and layout
    match the other apps.  The project and config dropdowns are passed via
    ``extra_children`` because their IDs are wired to Model-Gen-specific
    callbacks.

    When *standalone* is False the project picker starts hidden — the
    sidebar owns project selection in the combined app. The Factotum agent
    widget is NOT part of this header: the header is hidden in manual mode
    (view_callbacks), so the widget floats top-right at page level
    (``create_layout``) and stays visible in both modes.
    """
    from modules.shared.header import create_header

    picker_display = (
        {"display": "flex", "flexDirection": "column", "gap": "4px"}
        if standalone
        else {"display": "none"}
    )
    project_picker = html.Div(
        id="mg-project-picker-group",
        style=picker_display,
        children=[
            dcc.Dropdown(
                id="mg-dd-project-select",
                options=_PROJECT_OPTIONS,
                value=None,
                placeholder="Select project…",
                clearable=False,
                searchable=True,
                style={**DD_STYLE, "width": "240px"},
            ),
            html.Div(
                id="mg-msg-project-path",
                style={
                    "fontSize": "11px",
                    "color": "#888",
                    "minHeight": "16px",
                    "maxWidth": "220px",
                },
            ),
        ],
    )
    config_picker = html.Div(
        id="mg-div-config-picker",
        style={"display": "none"},
        children=[
            dcc.Dropdown(
                id="mg-dd-config-file",
                options=_init_config_options(_DEV_PROJECT),
                value=None,
                placeholder="Select or Create the Pipeline Configuration…",
                clearable=False,
                searchable=True,
                style={**DD_STYLE, "width": "240px"},
            ),
            html.Div(
                id="mg-panel-new",
                style={"display": "none", "alignItems": "center", "gap": "6px"},
                children=[
                    dcc.Input(
                        id="mg-input-new-project-name",
                        type="text",
                        placeholder="config_name",
                        style={**INPUT_STYLE, "width": "130px"},
                    ),
                    html.Button(
                        "✔  Create",
                        id="mg-btn-new-project",
                        n_clicks=0,
                        style=BTN_NEW,
                    ),
                ],
            ),
            html.Div(
                id="mg-panel-delete",
                style={
                    "display": "none",
                    "alignItems": "center",
                    "gap": "6px",
                    "marginTop": "4px",
                },
                children=[
                    dcc.Dropdown(
                        id="mg-dd-delete-config-file",
                        options=[],
                        placeholder="Select config to delete…",
                        clearable=False,
                        searchable=True,
                        style={**DD_STYLE, "width": "220px"},
                    ),
                    html.Button(
                        "🗑  Confirm Delete",
                        id="mg-btn-delete-config",
                        n_clicks=0,
                        style={**BTN_DEL, "fontSize": "12px", "padding": "4px 10px"},
                    ),
                ],
            ),
        ],
    )

    return create_header(
        title="Data Driven Model Generation",
        extra_children=[project_picker, config_picker],
        show_logo=False,
    )


def create_layout(standalone: bool = True) -> html.Div:
    """Assemble the root Div from stores, header, tab bars, views and modals."""
    src = load_sources()
    col = load_columns()
    gen = load_general()

    return html.Div(
        style={
            "fontFamily": "'Segoe UI', Arial, sans-serif",
            "maxWidth": "1920px",
            "margin": "0 auto",
            "padding": "12px 24px",
        },
        children=[
            # ── URL location (for reading ?project= from sidebar) ─────────────
            dcc.Location(id="mg-url-location", refresh=False),
            # ── Unsaved-changes guard stores (ADR 0049) ─────────────────────
            # The combined shell mounts them once for the whole app; without
            # it (standalone, Port 8052) this module provides them itself so
            # the guard-wired save flows keep all their outputs (Dash 4.4.1
            # drops a whole multi-output response when one target is absent)
            *(
                [
                    dcc.Store(id=STORE_DIRTY),
                    dcc.Store(id=STORE_UNSAVED_PENDING),
                    dcc.Store(id=STORE_SAVE_REQUEST),
                ]
                if standalone
                else []
            ),
            # ── App stores ────────────────────────────────────────────────────
            dcc.Store(id="mg-store-filepath", storage_type="session", data=""),
            dcc.Store(
                id="mg-store-model-creation-mode", storage_type="session", data=None
            ),
            # Timestamp signal — fires even when the same folder is picked again.
            dcc.Store(
                id="mg-store-project-selected", storage_type="session", data=None
            ),
            dcc.Store(
                id="mg-store-col-order", storage_type="session", data=list(col.columns)
            ),
            dcc.Store(id="mg-store-view", storage_type="session", data="pipeline"),
            dcc.Store(id="mg-store-project-path", storage_type="session", data=""),
            dcc.Store(id="mg-store-adapter-columns", storage_type="session", data={}),
            dcc.Store(id="mg-store-new-file-path", storage_type="session", data=None),
            dcc.Store(
                id="mg-store-state-model-resources", storage_type="session", data=None
            ),
            dcc.Store(
                id="mg-store-process-executions", storage_type="session", data=None
            ),
            html.Div(id="mg-msg-reload", style={"display": "none"}),
            dcc.Store(
                id="mg-store-model-choice-probe", storage_type="session", data=None
            ),
            dcc.Interval(id="mg-interval-choice-probe", interval=1000, n_intervals=0),
            html.Div(id="mg-model-choice-probe-log", style={"display": "none"}),
            # Agent widget as a bottom-right launcher (factotum.launcher):
            # the top-right corner belongs to the StateModel picker in the
            # Manually header and to the project/config cluster in the
            # pipeline header; the chat window (factotum.chat_window)
            # opens directly above this spot. One widget for both modes.
            factotum.launcher(),
            # The DD-MG header is hidden in manual mode (view_callbacks), where
            # the embedded Manually header of the nav grid takes its place.
            html.Div(
                id="mg-dd-header",
                children=[
                    _header(standalone=standalone),
                    html.Hr(style={"marginBottom": "0"}),
                ],
            ),
            # Fallback for the modal — always reachable, even if an overlay covers it.
            html.Div(
                id="mg-div-model-choice-inline",
                style=CHOICE_CARD_HIDE,
                children=[
                    html.Div(
                        "How should the model be created?",
                        style={
                            "fontSize": "15px",
                            "fontWeight": "600",
                            "color": TITLE_COLOR,
                            "marginBottom": "10px",
                        },
                    ),
                    _choice_buttons("-inline"),
                ],
            ),
            # ── Main tabs ─────────────────────────────────────────────────────
            html.Div(
                id="mg-main-tab-bar",
                style={
                    "display": "none",
                    "gap": "2px",
                    "paddingLeft": "4px",
                    "borderBottom": f"2px solid {TITLE_COLOR}",
                    "marginTop": "10px",
                },
                children=[
                    dbc.Button(
                        "⚙️  State",
                        id="mg-btn-tab-state",
                        n_clicks=0,
                        className="mg-tab-active",
                    ),
                    dbc.Button(
                        "🎛️  Control",
                        id="mg-btn-tab-control",
                        n_clicks=0,
                        className="mg-tab-inactive",
                    ),
                ],
            ),
            # ── Sub-tabs (Generation) ─────────────────────────────────────────
            html.Div(
                id="mg-generation-subtab-bar",
                style={
                    "display": "none",
                    "gap": "0",
                    "paddingLeft": "8px",
                    "borderBottom": "1px solid #dce1e7",
                    "backgroundColor": "#fafbfc",
                },
                children=[
                    dbc.Button(
                        "🏗️  Pipeline View",
                        id="mg-btn-subtab-dag",
                        n_clicks=0,
                        className="mg-subtab-active",
                    ),
                    dbc.Button(
                        "📋  Table View",
                        id="mg-btn-subtab-table",
                        n_clicks=0,
                        className="mg-subtab-inactive",
                    ),
                ],
            ),
            # ── Views ─────────────────────────────────────────────────────────
            html.Div(
                style={"paddingTop": "16px"},
                children=[
                    html.Div(
                        id="mg-view-pipeline", children=[pipeline_spec_panel(src, gen)]
                    ),
                    html.Div(
                        id="mg-view-col-mapping",
                        children=[col_mapping_panel(col, src)],
                        style={"display": "none"},
                    ),
                    html.Div(
                        id="mg-view-control",
                        style={"display": "none"},
                        children=[
                            # The agent model adaption editor (ADR 0039):
                            # every scenario section except "scenario" —
                            # that one lives in models/scenarios/ and is
                            # written by the "Save scenario" button of
                            # the Scenario Analytics Run Simulation card.
                            _adaption_create_layout(
                                standalone=False,
                            ),
                        ],
                    ),
                ],
            ),
            # ── App-level modals ──────────────────────────────────────────────
            # Placed at root so any tab can open them; both use position:fixed,
            # so their DOM position does not affect rendering.
            step_result_modal(),
            store_result_modal(),
            *decisions_review_modal(),
            factotum.chat_window(),
            # Last child + highest z-index: nothing may intercept its clicks.
            _model_choice_modal(),
        ],
    )


# ── Model-creation choice ─────────────────────────────────────────────────────
# Example: pick project folder -> modal -> "manually" (empty screen) | "from data"


def _model_choice_modal() -> html.Div:
    """Ask how the state model should be created, right after project selection."""
    box = {
        "backgroundColor": "#fff",
        "borderRadius": "10px",
        "padding": "26px 32px",
        "minWidth": "420px",
        "textAlign": "center",
        "boxShadow": "0 8px 30px rgba(0,0,0,0.25)",
    }
    return html.Div(
        id="mg-modal-model-choice",
        style=MODAL_OVERLAY_HIDE,
        children=[
            html.Div(
                style=box,
                children=[
                    html.H3(
                        "How should the model be created?",
                        style={
                            "margin": "0 0 4px",
                            "fontSize": "18px",
                            "color": TITLE_COLOR,
                        },
                    ),
                    html.Div(
                        id="mg-modal-model-choice-project",
                        children="",
                        style={
                            "fontSize": "11px",
                            "color": "#888",
                            "marginBottom": "18px",
                            "minHeight": "14px",
                        },
                    ),
                    # Single source of truth for the buttons — never duplicate these ids.
                    _choice_buttons(),
                ],
            )
        ],
    )
