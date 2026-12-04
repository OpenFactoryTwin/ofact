# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026
"""This file is the level 3 process model panel of the Manually page.

It composes the manual_model_generation view: the shared Manually header
(``components/manually_header.py`` — title, status message line, StateModel
picker cluster, save and back buttons, inline agent widget, refresh store);
the predecessor group info area; the process network and process overview
graphs; the hidden right-click context menu with the six editing operations;
and the hidden edit modal with the group/target dropdown matrix. The
mad-local stores (factory semantics, ``stores.py``) are embedded here
together with the right-click poll interval; no shell collects
``get_stores()``.

Usage example:
    from ofact_ui.modules.manual_model_generation.panel import model_adaption_panel

    panel = model_adaption_panel()
"""

from __future__ import annotations

from dash import dcc, html

from modules import factotum
from styles import (
    ANTHRACITE,
    BORDER,
    BTN_BACK,
    BTN_SAVE,
    CARD,
    DD_STYLE,
    FHG_GREEN,
    FHG_GREEN_DARK,
    WHITE,
    BG_PLOT,
)

from .components.manually_header import manually_header
from .process_editing import CONTEXT_MENU_OPERATIONS
from .stores import _create_stores

# Human friendly labels of the six context menu actions, in menu order; the
# action values stay identical to CONTEXT_MENU_OPERATIONS (single source).
_MENU_LABELS: dict[str, str] = {
    "add_successor": "Add successor",
    "delete_successor": "Delete successor",
    "add_predecessor_group": "Add predecessor group",
    "delete_predecessor_group": "Delete predecessor group",
    "add_predecessor_to_group": "Add predecessor to group",
    "remove_predecessor_from_group": "Remove predecessor from group",
}

# Hidden by default; the context menu consumer callback positions it at the
# cursor via left/top (fixed positioning, above the modal layers).
_CTX_MENU_STYLE: dict = {
    "position": "fixed",
    "display": "none",
    "top": "0",
    "left": "0",
    "minWidth": "230px",
    "backgroundColor": WHITE,
    "border": f"1px solid {BORDER}",
    "borderRadius": "8px",
    "boxShadow": "0 6px 24px rgba(0,0,0,0.18)",
    "padding": "4px 0",
    "zIndex": "1100",
}

_CTX_BTN_STYLE: dict = {
    "display": "block",
    "width": "100%",
    "border": "none",
    "background": "none",
    "textAlign": "left",
    "padding": "8px 14px",
    "fontSize": "13px",
    "color": ANTHRACITE,
    "cursor": "pointer",
}

# Modal layers styled after data_driven_model_generation's store_result_modal: fixed
# backdrop under a centered card (MG zIndex schema 1001/1002).
_MODAL_BACKDROP_STYLE: dict = {
    "position": "fixed",
    "top": "0",
    "left": "0",
    "width": "100vw",
    "height": "100vh",
    "backgroundColor": "rgba(0,0,0,0.45)",
    "zIndex": "1001",
    "cursor": "pointer",
}

_MODAL_CARD_STYLE: dict = {
    "position": "fixed",
    "top": "50%",
    "left": "50%",
    "transform": "translate(-50%, -50%)",
    "zIndex": "1002",
    "backgroundColor": WHITE,
    "border": f"1px solid {BORDER}",
    "borderRadius": "10px",
    "boxShadow": "0 12px 48px rgba(0,0,0,0.3)",
    "maxWidth": "480px",
    "width": "90vw",
    # No overflow: hidden — it clipped open dropdown menus at the card edge
}


def _ctx_menu() -> html.Div:
    """Return the hidden right-click context menu with the six operations."""
    buttons = [
        html.Button(
            _MENU_LABELS[action],
            id={"type": "mg-ma-ctx-btn", "action": action},
            n_clicks=0,
            style=_CTX_BTN_STYLE,
        )
        for action in CONTEXT_MENU_OPERATIONS
    ]
    return html.Div(id="mg-ma-ctx-menu", style=_CTX_MENU_STYLE, children=buttons)


def _edit_modal() -> html.Div:
    """Return the hidden edit modal (group/target dropdown matrix).

    The menu callback (step 6) sets title, options, values, visibility and
    the multi/clearable flags of the two pattern dropdowns per action; apply
    and cancel close the modal. Labels live in the placeholders because the
    dropdowns are hidden as a whole per action.
    """
    return html.Div(
        id="mg-ma-modal-edit",
        style={"display": "none"},
        children=[
            html.Div(id="mg-ma-modal-backdrop", style=_MODAL_BACKDROP_STYLE),
            html.Div(
                style=_MODAL_CARD_STYLE,
                children=[
                    html.Div(
                        style={
                            "background": (
                                f"linear-gradient(135deg, {FHG_GREEN}, "
                                f"{FHG_GREEN_DARK})"
                            ),
                            "padding": "16px 20px",
                            "borderRadius": "10px 10px 0 0",
                        },
                        children=[
                            html.H4(
                                "Edit Process",
                                id="mg-ma-modal-title",
                                style={
                                    "margin": "0",
                                    "color": WHITE,
                                    "fontSize": "15px",
                                    "fontWeight": "600",
                                },
                            ),
                        ],
                    ),
                    html.Div(
                        style={
                            "display": "flex",
                            "flexDirection": "column",
                            "gap": "12px",
                            "padding": "18px 20px",
                        },
                        children=[
                            dcc.Dropdown(
                                id={"type": "mg-ma-modal-dd", "key": "group"},
                                options=[],
                                value=None,
                                placeholder="Predecessor group…",
                                clearable=False,
                                style={**DD_STYLE, "width": "100%"},
                            ),
                            dcc.Dropdown(
                                id={"type": "mg-ma-modal-dd", "key": "target"},
                                options=[],
                                value=None,
                                placeholder="Target process…",
                                multi=False,
                                clearable=False,
                                style={**DD_STYLE, "width": "100%"},
                            ),
                        ],
                    ),
                    html.Div(
                        style={
                            "display": "flex",
                            "justifyContent": "flex-end",
                            "gap": "10px",
                            "padding": "12px 20px",
                            "backgroundColor": BG_PLOT,
                            "borderTop": f"1px solid {BORDER}",
                            "borderRadius": "0 0 10px 10px",
                        },
                        children=[
                            html.Button(
                                "Cancel",
                                id="mg-ma-btn-cancel",
                                n_clicks=0,
                                style=BTN_BACK,
                            ),
                            html.Button(
                                "✔  Apply",
                                id="mg-ma-btn-apply",
                                n_clicks=0,
                                style=BTN_SAVE,
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )


def model_adaption_panel() -> html.Div:
    """Return the Manually page panel with the level 3 process model view.

    Shared header (title, StateModel picker, create row, save and back
    buttons, message line); body with predecessor group info area, network
    graph, overview table and the hidden right-click context menu plus
    edit modal.
    """
    return html.Div(
        style={"padding": "0 4px"},
        children=[
            # ── Module stores (factory semantics, see stores.py) ─────────────
            *_create_stores(),
            dcc.Interval(
                id="mg-ma-interval-rc", interval=200, n_intervals=0, disabled=False
            ),
            # ── Right-click menu and edit modal (hidden overlays) ────────────
            _ctx_menu(),
            _edit_modal(),
            # ── Shared header (title, StateModel cluster, msg line, refresh) ──
            manually_header(
                "Manual Model Generation",
                show_actions=True,
            ),
            # ── Node info area (predecessor groups of the selected process) ──
            html.Div(
                id="mg-ma-node-info",
                style={**CARD, "display": "none", "marginBottom": "12px"},
            ),
            # Process Flow Network
            html.Div(
                dcc.Graph(id="mg-ma-process-network", config={"displayModeBar": False}),
                style=CARD,
            ),
            # Process Overview Table (ValueAddedProcesses incl. predecessors
            # and successors)
            html.Div(
                dcc.Graph(
                    id="mg-ma-process-overview", config={"displayModeBar": False}
                ),
                style={**CARD, "flex": "unset"},
            ),
            # ── Factotum: fixed bottom-right launcher + chat window ───────
            factotum.launcher(),
            factotum.chat_window(),
        ],
    )
