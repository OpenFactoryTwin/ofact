# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026
"""This file is the shared header component of the Manually area.

One header for both Manually views: the manual-creation nav grid on
``/model-generation`` (``nav_grid`` mount, ``show_actions=False``) and the
level 3 process model panel on ``/model-generation/manually``
(``model_adaption_panel`` mount, ``show_actions=True``). The routes are
exclusive, so the ``mg-ma-*`` IDs of this component exist at most once per
layout.

The single header row shows the section title on the left, the status
message line ``mg-ma-msg`` in the middle and the StateModel cluster on the
right: label, picker dropdown, the hidden inline create row — plus, with
``show_actions=True``, the save and back buttons of the level 3 view. The
Factotum agent launcher is not part of the header: every route gets it at
the page level (``factotum.launcher()``, fixed bottom-right), because the
``factotum-btn`` ID must stay unique per layout. The refresh store
``mg-ma-store-refresh`` rides with the header, because the store must be
mounted wherever a pick can bump it.

Usage example:
    from ofact_ui.modules.manual_model_generation.components.manually_header import (
        manually_header,
    )

    header = manually_header("Process Model", show_actions=True)
"""

from __future__ import annotations

from typing import Optional

from dash import dcc, html
from dash.development.base_component import Component

from styles import (
    ANTHRACITE,
    BORDER,
    BTN_BACK,
    BTN_NEW,
    BTN_SAVE,
    DD_STYLE,
    GREY_HINT,
    INPUT_STYLE,
)

# Status/hint text inside the header row (panel look is the single source).
# flex: 1 + minWidth: 0 keeps it on the same row: it fills the middle space
# and never pushes the picker cluster onto a second line.
_MSG_STYLE: dict = {
    "fontSize": "12px",
    "color": GREY_HINT,
    "minHeight": "16px",
    "flex": "1",
    "minWidth": "0",
    "textAlign": "center",
    "overflowWrap": "anywhere",
    "paddingLeft": "12px",
    "paddingRight": "12px",
    "whiteSpace": "nowrap",
    "overflow": "hidden",
    "textOverflow": "ellipsis",
}


def manually_header(
    title: str,
    show_actions: bool,
    factotum: Optional[Component] = None,
) -> html.Div:
    """Return the fixed header area shared by both Manually views.

    Args:
        title: Section title rendered as H3 on the left (``"Manually"``
            for the nav-grid mount, ``"Process Model"`` for the level 3
            panel mount).
        show_actions: Mount the save and back buttons of the level 3 view
            next to the picker. The picker and the hidden create row exist
            on both mounts regardless.
        factotum: Deprecated, no mount passes it anymore — the agent
            launcher is page-level (``factotum.launcher()``, fixed
            bottom-right). The parameter stays for the Sentinel test of
            the mount branch; passing it still renders the widget inline.

    Returns:
        The header area: header row (title, message line ``mg-ma-msg``,
        StateModel cluster) and the mad refresh store ``mg-ma-store-refresh``.
    """
    actions = (
        [
            html.Button(
                "💾  Save",
                id="mg-ma-btn-save",
                n_clicks=0,
                style=BTN_SAVE,
            ),
            html.Button(
                "← Pipeline",
                id="btn-back-from-model-adaption",
                n_clicks=0,
                style=BTN_BACK,
            ),
        ]
        if show_actions
        else []
    )
    return html.Div(
        children=[
            # ── Header row ──────────────────────────────────────────────
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "space-between",
                    "marginBottom": "16px",
                    "borderBottom": f"2px solid {BORDER}",
                    "paddingBottom": "10px",
                    "gap": "8px",
                },
                children=[
                    html.H3(
                        title,
                        style={"color": ANTHRACITE, "margin": "0"},
                    ),
                    # Status/hint line, inline between title and cluster.
                    html.Div(id="mg-ma-msg", style=_MSG_STYLE),
                    html.Div(
                        style={
                            "display": "flex",
                            "gap": "8px",
                            "alignItems": "center",
                        },
                        children=[
                            html.Label(
                                "State Model",
                                htmlFor="mg-ma-dd-state-model",
                                style={"color": ANTHRACITE, "fontSize": "13px"},
                            ),
                            dcc.Dropdown(
                                id="mg-ma-dd-state-model",
                                options=[],
                                value=None,
                                placeholder="Select or Create the State Model…",
                                clearable=False,
                                searchable=True,
                                style={**DD_STYLE, "width": "240px"},
                            ),
                            html.Div(
                                id="mg-ma-panel-new",
                                style={
                                    "display": "none",
                                    "alignItems": "center",
                                    "gap": "6px",
                                },
                                children=[
                                    dcc.Input(
                                        id="mg-ma-input-new-name",
                                        type="text",
                                        placeholder="model_name",
                                        style={
                                            **INPUT_STYLE,
                                            "width": "130px",
                                        },
                                    ),
                                    html.Button(
                                        "✔  Create",
                                        id="mg-ma-btn-new-create",
                                        n_clicks=0,
                                        style=BTN_NEW,
                                    ),
                                ],
                            ),
                            *actions,
                            *([factotum] if factotum is not None else []),
                        ],
                    ),
                ],
            ),
            # ── Refresh signal rides with the picker mount ───────────────
            dcc.Store(id="mg-ma-store-refresh", data=0),
            # ADR 0049: the file the loader last loaded — a bounced picker
            # value must not reload (and thereby discard) the model behind
            # a dirty surface
            dcc.Store(id="mg-ma-store-loaded-ref", data=None, storage_type="session"),
        ]
    )
