# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Root application layout — combined shell with URL-routed sidebar.

Example::

    from layout import create_layout
    app.layout = create_layout()
"""

from dash import html, dcc
import dash_bootstrap_components as dbc

from ofact_ui.modules.shared.state.store import (
    STORE_DIRTY,
    STORE_PROJECT,
    STORE_SAVE_REQUEST,
    STORE_STATE_MODEL_REF,
    STORE_UNSAVED_PENDING,
)
from styles import (
    SIDEBAR_DARK as DARK,
    SIDEBAR_BG as SIDEBAR,
    SIDEBAR_ACCENT as ACCENT,
    SIDEBAR_ACTIVE as ACTIVE_BG,
    SIDEBAR_BORDER as BORDER,
    SIDEBAR_TEXT as TEXT,
    SIDEBAR_TEXT_NAV as TEXT_NAV,
    SIDEBAR_TEXT_DIM as TEXT_DIM,
    SIDEBAR_MUTED as MUTED,
    SIDEBAR_EXPANDED,
    BTN_NEW,
)


# Single source of truth for the sidebar navigation targets.
# ``nav-model-gen`` is the collapsible Model Generation *group header*: it
# navigates to the module page (unfolding its sub-items) — its sub-items
# additionally pre-select a creation mode via ?mode=.
# Leaf entries (``_nav_item``) are plain ``dcc.Link`` targets whose ids drive
# the ``active-nav`` highlight.
# ``nav-scenario`` doubles as the Scenario Analytics *group header*.
# The factory_visualization route has no sidebar leaf by design: the view is
# embedded in the MG "Layout" sub-tab and the SA physical-model area, and the
# bare route stays reachable as a deep link for tests and E2E checks.
NAV_ROUTES = {
    # the landing page (user, 2026-12-02)
    "nav-home": "/",
    "nav-scenario": "/scenario-analytics",
}

# Model Generation group — collapsible parent + clickable sub-items.
MG_GROUP_ID = "nav-model-gen"
MG_CHILDREN_ID = "nav-model-gen-children"
MG_CARET_ID = "nav-model-gen-caret"
MG_SUBITEM_IDS = ["nav-mg-manual", "nav-mg-from-data"]
# Scenario Analytics group — collapsible parent whose sub-items are the Use
# Case Templates of the active project config (ADR 0038), filled by a shell
# callback; a click preselects the template in the new-scenario dialog
SA_GROUP_ID = "nav-scenario"
SA_CHILDREN_ID = "nav-scenario-children"
SA_CARET_ID = "nav-scenario-caret"
SA_USE_CASES_ID = "nav-sa-use-cases"
SA_ACTIVE_USE_CASE = "nav-sa-active-use-case"
# Leaf nav ids whose container style is driven by ``active-nav`` (highlight).
NAV_IDS = [MG_GROUP_ID, *NAV_ROUTES]

# Unsaved-changes guard popup (ADR 0049) — app-level, mounted once in the
# combined-app shell; the guard callbacks live in ``index.py``.
UNSAVED_MODAL_ID = "shared-unsaved-modal"
UNSAVED_SAVE_ID = "shared-unsaved-save"
UNSAVED_IGNORE_ID = "shared-unsaved-ignore"
UNSAVED_CANCEL_ID = "shared-unsaved-cancel"


def unsaved_guard_modal() -> dbc.Modal:
    """The app-level unsaved-changes popup (Save / Ignore / Cancel).

    Opens on a blocked switch while at least one surface is dirty; the store
    payload shapes and the resolution callbacks are shared/unsaved.py and
    ``index.py``.

    Returns:
        The modal; closed until the guard opens it.
    """
    return dbc.Modal(
        [
            dbc.ModalHeader("Unsaved changes"),
            dbc.ModalBody(
                "This page has unsaved changes. Save keeps them; "
                "Ignore switches without saving."
            ),
            dbc.ModalFooter(
                [
                    dbc.Button("Save", id=UNSAVED_SAVE_ID, color="success", n_clicks=0),
                    dbc.Button(
                        "Ignore",
                        id=UNSAVED_IGNORE_ID,
                        color="danger",
                        outline=True,
                        n_clicks=0,
                    ),
                    dbc.Button(
                        "Cancel", id=UNSAVED_CANCEL_ID, color="secondary", n_clicks=0
                    ),
                ]
            ),
        ],
        id=UNSAVED_MODAL_ID,
        is_open=False,
        backdrop="static",
        keyboard=False,
        centered=True,
    )


def _sub_nav_item(icon: str, label: str, item_id: str) -> html.Div:
    """An indented, clickable sub-item inside a sidebar group.

    The container id doubles as the click target (n_clicks) and the active-style
    target. Sub-items do not navigate by themselves — a shell callback wires
    their click to a URL change so the mode can be carried in the same action.
    """
    return html.Div(
        children=[
            dbc.Tooltip(
                label, target=item_id, placement="right", id=f"tooltip-{item_id}"
            ),
            html.Span(
                icon,
                id=f"icon-{item_id}",
                style={
                    "fontSize": "14px",
                    "minWidth": "20px",
                    "textAlign": "center",
                },
            ),
            html.Span(
                label,
                id=f"label-{item_id}",
                style={
                    "marginLeft": "10px",
                    "fontSize": "13px",
                    "fontWeight": "400",
                    "whiteSpace": "nowrap",
                    "overflow": "hidden",
                    "transition": "opacity 0.2s",
                },
            ),
        ],
        id=item_id,
        n_clicks=0,
        style={
            "display": "flex",
            "alignItems": "center",
            "padding": "8px 14px 8px 30px",
            "borderRadius": "7px",
            "cursor": "pointer",
            "color": TEXT_NAV,
            "marginBottom": "2px",
            "borderLeft": "3px solid transparent",
            "transition": "background 0.15s, padding 0.2s",
        },
    )


def use_case_nav_item(use_case: dict, active: bool) -> html.Div:
    """A sidebar sub-item for one Use Case Template of Scenario Analytics.

    Shows the label and the Lifecycle Phases; the pattern id
    ``{"type": "nav-sa-use-case", "index": <id>}`` is the click target.

    Args:
        use_case: The Use Case Template as dict (id, label, lifecycle_phases).
        active: Whether it is the chosen Use Case Template.

    Returns:
        The clickable sub-item.
    """
    return html.Div(
        [
            html.Span(use_case["label"], style={"fontSize": "13px"}),
            html.Small(
                ", ".join(use_case.get("lifecycle_phases") or []),
                style={"fontSize": "11px", "color": TEXT_NAV, "opacity": "0.8"},
            ),
        ],
        id={"type": "nav-sa-use-case", "index": use_case["id"]},
        n_clicks=0,
        title=use_case["label"],
        style={
            "display": "flex",
            "flexDirection": "column",
            "padding": "6px 14px 6px 30px",
            "borderRadius": "7px",
            "cursor": "pointer",
            "color": TEXT if active else TEXT_NAV,
            "backgroundColor": ACTIVE_BG if active else "transparent",
            "marginBottom": "2px",
            "borderLeft": f"3px solid {ACCENT}" if active else "3px solid transparent",
            "whiteSpace": "nowrap",
            "overflow": "hidden",
        },
    )


def _nav_group(
    icon: str,
    label: str,
    group_id: str,
    caret_id: str,
    children_id: str,
    children: list,
    initial_collapsed: bool = False,
) -> html.Div:
    """A collapsible sidebar group: a clickable header (navigates + toggles
    children) plus a container holding the sub-items.

    From outside its module the header click navigates to the module page and
    unfolds the children; from inside it only folds/unfolds them.  Active
    highlighting of the header is driven by ``active-nav`` (the group id is the
    route's nav target).  ``initial_collapsed`` sets the start state (and the
    matching caret glyph); the toggle callback keeps it in sync afterwards.
    """
    return html.Div(
        [
            html.Div(
                children=[
                    dbc.Tooltip(
                        label,
                        target=group_id,
                        placement="right",
                        id=f"tooltip-{group_id}",
                    ),
                    html.Span(
                        icon,
                        id=f"icon-{group_id}",
                        style={
                            "fontSize": "16px",
                            "minWidth": "20px",
                            "textAlign": "center",
                        },
                    ),
                    html.Span(
                        label,
                        id=f"label-{group_id}",
                        style={
                            "marginLeft": "10px",
                            "fontSize": "13px",
                            "fontWeight": "600",
                            "whiteSpace": "nowrap",
                            "overflow": "hidden",
                            "transition": "opacity 0.2s",
                        },
                    ),
                    html.Span(
                        "▸" if initial_collapsed else "▾",
                        id=caret_id,
                        style={
                            "marginLeft": "auto",
                            "fontSize": "12px",
                            "color": TEXT_DIM,
                            "transition": "transform 0.2s",
                        },
                    ),
                ],
                id=group_id,
                n_clicks=0,
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "padding": "10px 14px",
                    "borderRadius": "7px",
                    "cursor": "pointer",
                    "color": TEXT_NAV,
                    "marginBottom": "2px",
                    "borderLeft": "3px solid transparent",
                    "transition": "background 0.15s, padding 0.2s",
                },
            ),
            html.Div(
                children=children,
                id=children_id,
                style={"display": "none" if initial_collapsed else "block"},
            ),
        ],
    )


# ── Helpers ────────────────────────────────────────────────────────────────────
def _nav_item(icon: str, label: str, item_id: str, href: str) -> dcc.Link:
    return dcc.Link(
        children=[
            dbc.Tooltip(
                label,
                target=item_id,
                placement="right",
                id=f"tooltip-{item_id}",
            ),
            html.Div(
                children=[
                    html.Span(
                        icon,
                        id=f"icon-{item_id}",
                        style={
                            "fontSize": "16px",
                            "minWidth": "20px",
                            "textAlign": "center",
                        },
                    ),
                    html.Span(
                        label,
                        id=f"label-{item_id}",
                        style={
                            "marginLeft": "10px",
                            "fontSize": "13px",
                            "fontWeight": "500",
                            "whiteSpace": "nowrap",
                            "overflow": "hidden",
                            "transition": "opacity 0.2s",
                        },
                    ),
                ],
                style={
                    "display": "flex",
                    "alignItems": "center",
                },
            ),
        ],
        id=item_id,
        href=href,
        style={
            "display": "flex",
            "alignItems": "center",
            "padding": "10px 14px",
            "borderRadius": "7px",
            "cursor": "pointer",
            "color": TEXT_NAV,
            "marginBottom": "2px",
            "borderLeft": "3px solid transparent",
            "transition": "background 0.15s, padding 0.2s",
            "textDecoration": "none",
        },
    )


def _bottom_item(
    icon: str,
    label: str,
    item_id: str,
    href: str | None = None,
) -> html.Div | html.A:
    item = html.Div(
        children=[
            dbc.Tooltip(label, target=item_id, placement="right"),
            html.Div(
                children=[
                    html.Span(
                        icon,
                        style={
                            "fontSize": "16px",
                            "minWidth": "20px",
                            "textAlign": "center",
                        },
                    ),
                    html.Span(
                        label,
                        id=f"label-{item_id}",
                        style={
                            "marginLeft": "10px",
                            "fontSize": "13px",
                            "whiteSpace": "nowrap",
                            "overflow": "hidden",
                            "transition": "opacity 0.2s",
                        },
                    ),
                ],
                style={"display": "flex", "alignItems": "center"},
            ),
        ],
        id=item_id,
        n_clicks=0,
        style={
            "display": "flex",
            "alignItems": "center",
            "padding": "10px 14px",
            "borderRadius": "7px",
            "cursor": "pointer",
            "color": TEXT_NAV,
            "marginBottom": "2px",
            "borderLeft": "3px solid transparent",
            "transition": "background 0.15s, padding 0.2s",
        },
    )
    if href:
        return html.A(
            item,
            href=href,
            target="_blank",
            style={"textDecoration": "none", "color": "inherit", "display": "block"},
        )
    return item


# ── Layout ─────────────────────────────────────────────────────────────────────
def create_layout() -> html.Div:

    sidebar = html.Div(
        [
            # ── Toggle + Logo row ─────────────────────────────────────────────────
            html.Div(
                [
                    html.Img(
                        src="/assets/ofact-logo.png",
                        id="sidebar-logo-full",
                        style={
                            "height": "32px",
                            "objectFit": "contain",
                            "transition": "opacity 0.2s",
                        },
                    ),
                    html.Img(
                        src="/assets/ofact-mini.ico",
                        id="sidebar-logo-mini",
                        style={
                            "height": "28px",
                            "width": "28px",
                            "objectFit": "contain",
                            "display": "none",
                        },
                    ),
                    html.Div(
                        "〈",
                        id="sidebar-toggle",
                        n_clicks=0,
                        style={
                            "cursor": "pointer",
                            "fontSize": "14px",
                            "color": TEXT_DIM,
                            "padding": "4px 6px",
                            "borderRadius": "5px",
                            "userSelect": "none",
                            "marginLeft": "auto",
                        },
                    ),
                ],
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "padding": "20px 12px 12px",
                    "gap": "8px",
                },
            ),
            # ── Project selector ──────────────────────────────────────────────────
            html.Div(
                [
                    # Expanded: label + dropdown
                    html.Div(
                        [
                            html.Div(
                                "Project",
                                style={
                                    "fontSize": "10px",
                                    "fontWeight": "600",
                                    "color": TEXT_DIM,
                                    "letterSpacing": "0.08em",
                                    "marginBottom": "6px",
                                    "textTransform": "uppercase",
                                    "paddingLeft": "2px",
                                },
                            ),
                            dbc.Select(
                                id="project-select",
                                options=[],
                                placeholder="Select project...",
                                style={
                                    "fontSize": "12px",
                                    "backgroundColor": ACTIVE_BG,
                                    "color": TEXT,
                                    "border": f"1px solid {BORDER}",
                                    "borderRadius": "6px",
                                },
                            ),
                            # "New project…" panel (mirrors the config-file
                            # new pattern of the MG view); hidden until the
                            # sentinel dropdown entry is selected
                            html.Div(
                                id="project-new-panel",
                                style={
                                    "display": "none",
                                    "alignItems": "center",
                                    "gap": "6px",
                                    "marginTop": "8px",
                                },
                                children=[
                                    dcc.Input(
                                        id="project-input-new-name",
                                        type="text",
                                        placeholder="project_name",
                                        style={
                                            "height": "30px",
                                            "padding": "0 8px",
                                            "borderRadius": "4px",
                                            "border": f"1px solid {BORDER}",
                                            "fontSize": "12px",
                                            "backgroundColor": ACTIVE_BG,
                                            "color": TEXT,
                                            "width": "116px",
                                        },
                                    ),
                                    html.Button(
                                        "✔ Create",
                                        id="project-btn-new-project",
                                        n_clicks=0,
                                        style={
                                            **BTN_NEW,
                                            "fontSize": "12px",
                                            "height": "30px",
                                            "padding": "0 10px",
                                            "whiteSpace": "nowrap",
                                        },
                                    ),
                                ],
                            ),
                            html.Div(
                                id="project-new-msg",
                                style={
                                    "fontSize": "11px",
                                    "marginTop": "6px",
                                    "paddingLeft": "2px",
                                },
                            ),
                        ],
                        id="project-dropdown-wrapper",
                        style={"padding": "4px 10px 16px"},
                    ),
                    # Collapsed: folder icon only
                    dbc.Tooltip("Projects", target="project-icon", placement="right"),
                    html.Div(
                        "📁",
                        id="project-icon",
                        n_clicks=0,
                        style={
                            "display": "none",
                            "fontSize": "18px",
                            "textAlign": "center",
                            "padding": "8px 0 16px",
                            "cursor": "pointer",
                        },
                    ),
                ]
            ),
            # ── Nav items ─────────────────────────────────────────────────────────
            html.Div(
                [
                    _nav_item("🏠", "Home", "nav-home", "/"),
                    _nav_group(
                        "📦",
                        "Model Generation",
                        MG_GROUP_ID,
                        MG_CARET_ID,
                        MG_CHILDREN_ID,
                        [
                            _sub_nav_item("🛠️", "Manually", "nav-mg-manual"),
                            _sub_nav_item("🗃️", "Data-Driven", "nav-mg-from-data"),
                        ],
                    ),
                    _nav_group(
                        "📊",
                        "Scenario Analytics",
                        SA_GROUP_ID,
                        SA_CARET_ID,
                        SA_CHILDREN_ID,
                        [html.Div(id=SA_USE_CASES_ID)],
                        initial_collapsed=True,
                    ),
                ],
                style={"padding": "0 8px", "flex": "1"},
            ),
            # ── Current StateModel (ADR 0026 rule 7) ───────────────────────────────
            html.Div(
                "No current model",
                id="current-model-badge",
                style={
                    "padding": "6px 14px",
                    "fontSize": "11px",
                    "color": TEXT_DIM,
                    "whiteSpace": "nowrap",
                    "overflow": "hidden",
                    "textOverflow": "ellipsis",
                },
            ),
            # ── Bottom items ───────────────────────────────────────────────────────
            html.Div(
                [
                    _bottom_item("⚙️", "Settings", "nav-settings"),
                    _bottom_item(
                        "❓",
                        "Help & Docs",
                        "nav-help",
                        href="https://openfactorytwin.github.io/ofact/",
                    ),
                ],
                style={"padding": "0 8px 20px"},
            ),
        ],
        id="sidebar",
        style={
            "width": SIDEBAR_EXPANDED,
            "minWidth": SIDEBAR_EXPANDED,
            "height": "100vh",
            "backgroundColor": SIDEBAR,
            "display": "flex",
            "flexDirection": "column",
            "position": "fixed",
            "left": "0",
            "top": "0",
            "borderRight": f"1px solid {BORDER}",
            "zIndex": "100",
            "transition": "width 0.25s ease, min-width 0.25s ease",
        },
    )

    content = html.Div(
        [
            dcc.Location(id="url", refresh=False),
            dcc.Store(id="active-nav", data="nav-model-gen"),
            dcc.Store(id="sidebar-collapsed", data=False),
            dcc.Store(id="nav-mg-collapsed", data=False),
            dcc.Store(id="nav-mg-mode-request", data=None),
            dcc.Store(id="nav-sa-collapsed", data=True),
            dcc.Store(id=SA_ACTIVE_USE_CASE, data=None),
            dcc.Store(id=STORE_PROJECT, storage_type="session"),
            dcc.Store(id=STORE_STATE_MODEL_REF, storage_type="session"),
            # Unsaved-changes guard (ADR 0049): memory is enough — the stores
            # live in the shell, so they survive page navigations but not a
            # browser reload, which discards the unsaved edits anyway
            dcc.Store(id=STORE_DIRTY),
            dcc.Store(id=STORE_UNSAVED_PENDING),
            dcc.Store(id=STORE_SAVE_REQUEST),
            dcc.Store(id="last-routed-path"),
            unsaved_guard_modal(),
            html.Div(
                id="page-content",
                style={"minHeight": "100vh"},
                children=html.Div(
                    "Loading…",
                    style={
                        "height": "100%",
                        "display": "flex",
                        "alignItems": "center",
                        "justifyContent": "center",
                        "color": MUTED,
                        "fontFamily": "'Segoe UI', -apple-system, Arial, sans-serif",
                    },
                ),
            ),
        ],
        id="main-content",
        style={
            "marginLeft": SIDEBAR_EXPANDED,
            "height": "100vh",
            "width": f"calc(100vw - {SIDEBAR_EXPANDED})",
            "overflowY": "auto",
            "transition": "margin-left 0.25s ease, width 0.25s ease",
        },
    )

    return html.Div(
        [sidebar, content],
        style={
            "display": "flex",
            "height": "100vh",
            "overflow": "hidden",
            "margin": "0",
            "padding": "0",
            "backgroundColor": DARK,
            "fontFamily": "'Segoe UI', -apple-system, Arial, sans-serif",
        },
    )
