# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Combined app shell — URL routing, sidebar and shared state callbacks.

Example::

    import index
    index.register_callbacks(app)
"""

from pathlib import Path
from urllib.parse import quote

import dash
import yaml
from dash import ALL, Input, Output, State, ctx, html, no_update
from dash.exceptions import PreventUpdate

from layout import (
    MG_CARET_ID,
    MG_CHILDREN_ID,
    MG_GROUP_ID,
    MG_SUBITEM_IDS,
    NAV_IDS,
    SA_CARET_ID,
    SA_CHILDREN_ID,
    SA_ACTIVE_USE_CASE,
    SA_GROUP_ID,
    SA_USE_CASES_ID,
    UNSAVED_CANCEL_ID,
    UNSAVED_IGNORE_ID,
    UNSAVED_MODAL_ID,
    UNSAVED_SAVE_ID,
    use_case_nav_item,
)
from pages.factory_visualization import (
    IS_DEFAULT as fv_is_default,
    NAV_ID as fv_nav_id,
    ROUTES as fv_routes,
    create_layout as fv_create_layout,
)
from pages.model_generation import (
    IS_DEFAULT as mg_is_default,
    NAV_ID as mg_nav_id,
    ROUTES as mg_routes,
    create_layout as mg_create_layout,
)
from pages.general import (
    IS_DEFAULT as home_is_default,
    NAV_ID as home_nav_id,
    ROUTES as home_routes,
    create_layout as home_create_layout,
    register_callbacks as home_register_callbacks,
)
from pages.manually import (
    IS_DEFAULT as manually_is_default,
    NAV_ID as manually_nav_id,
    ROUTES as manually_routes,
    create_layout as manually_create_layout,
)
from pages.scenario_analytics import (
    IS_DEFAULT as sa_is_default,
    NAV_ID as sa_nav_id,
    ROUTES as sa_routes,
    create_layout as sa_create_layout,
)
from ofact_ui.modules.shared.state.store import (
    STORE_DIRTY,
    STORE_PROJECT,
    STORE_SAVE_REQUEST,
    STORE_STATE_MODEL_REF,
    STORE_UNSAVED_PENDING,
)
from ofact_ui.modules.shared import unsaved
from ofact_ui.modules.shared.twin_workflow import current_model_badge_text
from ofact_ui.modules.shared.project_discovery import (
    NEW_PROJECT_OPTION,
    NEW_PROJECT_VALUE,
    create_project,
    find_projects_base,
    scan_project_options,
)
from ofact_ui.modules.shared.project_url import get_param
from ofact_ui.modules.scenario_analytics.config.project_config import get_active
from ofact_ui.modules.scenario_analytics.config.use_case_config import (
    load_project_config,
)
from styles import (
    SIDEBAR_BG as SIDEBAR,
    SIDEBAR_ACTIVE as ACTIVE_BG,
    SIDEBAR_BORDER as BORDER,
    SIDEBAR_ACCENT as ACCENT,
    SIDEBAR_TEXT as TEXT,
    SIDEBAR_TEXT_NAV as TEXT_NAV,
    SIDEBAR_TEXT_DIM as TEXT_DIM,
    SIDEBAR_EXPANDED,
    SIDEBAR_COLLAPSED,
)


# All sidebar nav labels whose style must hide when the sidebar collapses —
# group header, Model Generation sub-items and the leaf nav items.
NAV_LABEL_IDS = NAV_IDS + MG_SUBITEM_IDS


def _active_use_cases(project_value: str | None) -> list[dict]:
    """Use Case Templates of the active config of the sidebar project.

    Args:
        project_value: Combined project value of the sidebar picker.

    Returns:
        The Use Case Templates as dicts; empty without a valid v2 config.
    """
    if not project_value:
        return []
    path = get_active(Path(find_projects_base()) / project_value)
    if path is None:
        return []
    try:
        return load_project_config(path).model_dump()["use_cases"]
    except (ValueError, OSError, yaml.YAMLError):
        return []


# ── Route registry ─────────────────────────────────────────────────────────────
# Built from page declarations — each page owns its routes, nav id and
# default flag. Unknown paths fall back to the default page so deep links
# and "/" both work.
ROUTE_TO_LAYOUT = {}
ROUTE_TO_NAV = {}
DEFAULT_LAYOUT = None
DEFAULT_NAV = None

for _routes, _factory, _nav_id, _is_default in (
    (home_routes, home_create_layout, home_nav_id, home_is_default),
    (mg_routes, mg_create_layout, mg_nav_id, mg_is_default),
    (manually_routes, manually_create_layout, manually_nav_id, manually_is_default),
    (sa_routes, sa_create_layout, sa_nav_id, sa_is_default),
    (fv_routes, fv_create_layout, fv_nav_id, fv_is_default),
):
    for _path in _routes:
        ROUTE_TO_LAYOUT[_path] = _factory
        ROUTE_TO_NAV[_path] = _nav_id
    if _is_default:
        DEFAULT_LAYOUT = _factory
        DEFAULT_NAV = _nav_id


# ── Helpers ────────────────────────────────────────────────────────────────────
def _nav_style(is_active: bool, collapsed: bool) -> dict:
    return {
        "display": "flex",
        "alignItems": "center",
        "padding": "10px 14px" if not collapsed else "10px 18px",
        "borderRadius": "7px",
        "cursor": "pointer",
        "color": TEXT if is_active else TEXT_NAV,
        "backgroundColor": ACTIVE_BG if is_active else "transparent",
        "marginBottom": "2px",
        "borderLeft": f"3px solid {ACCENT}" if is_active else "3px solid transparent",
        "transition": "background 0.15s, padding 0.2s",
        "justifyContent": "center" if collapsed else "flex-start",
    }


# ── Register callbacks ─────────────────────────────────────────────────────────
def register_callbacks(app):
    # the landing page: active project and the counts of its models
    home_register_callbacks(app, Path(find_projects_base()))

    @app.callback(
        Output("current-model-badge", "children"),
        Input(STORE_STATE_MODEL_REF, "data"),
    )
    def update_current_model_badge(ref):
        """Show the current StateModel in the sidebar (ADR 0026 rule 7)."""
        return current_model_badge_text(ref)

    # ── 1. Route page on URL pathname change ─────────────────────────────────
    # Only pathname triggers a layout rebuild — NOT STORE_PROJECT.  Each
    # module handles its own "no project" state internally, so the expensive
    # layout build happens once per navigation, not on every project change.
    # The unsaved-changes guard (ADR 0049): this callback never rebuilds the
    # page while a surface is dirty — the guard callback below aborts the
    # navigation — so the dirty surface's client state survives the ask.
    @app.callback(
        Output("page-content", "children"),
        Output("active-nav", "data"),
        Output("last-routed-path", "data"),
        Input("url", "pathname"),
        State(STORE_DIRTY, "data"),
        State("last-routed-path", "data"),
    )
    def route_page(pathname, dirty, last_routed):
        if pathname == last_routed:
            # the guard's abort wrote the previous pathname back — or the
            # click targeted the current page; nothing to route
            return no_update, no_update, no_update
        if unsaved.is_dirty(dirty):
            # the guard callback opens the popup and bounces the URL;
            # this callback must not touch the page content
            return no_update, no_update, no_update
        nav = ROUTE_TO_NAV.get(pathname, DEFAULT_NAV)
        layout_factory = ROUTE_TO_LAYOUT.get(pathname, DEFAULT_LAYOUT)
        return layout_factory(standalone=False), nav, pathname

    # ── 1a. Unsaved-changes guard — abort a dirty navigation (ADR 0049) ──────
    @app.callback(
        Output("url", "pathname", allow_duplicate=True),
        Output(STORE_UNSAVED_PENDING, "data"),
        Output(UNSAVED_MODAL_ID, "is_open", allow_duplicate=True),
        Input("url", "pathname"),
        State(STORE_DIRTY, "data"),
        State("last-routed-path", "data"),
        State(UNSAVED_MODAL_ID, "is_open"),
        prevent_initial_call=True,
    )
    def guard_page(pathname, dirty, last_routed, modal_open):
        """Block a navigation away from a dirty surface.

        Writes the previous pathname back (the accepted bounce), remembers
        the target in the pending store and opens the popup. On a clean
        replay it only closes a popup that is still open.
        """
        if pathname == last_routed:
            raise PreventUpdate
        if unsaved.is_dirty(dirty):
            return last_routed or "/", unsaved.pending_for(pathname), True
        if modal_open:
            return no_update, no_update, False
        raise PreventUpdate

    # ── 1b. Popup resolution (Save / Ignore / Cancel, ADR 0049) ───────────────
    @app.callback(
        Output(STORE_SAVE_REQUEST, "data"),
        Output(STORE_UNSAVED_PENDING, "data", allow_duplicate=True),
        Output(STORE_DIRTY, "data", allow_duplicate=True),
        Output("url", "pathname", allow_duplicate=True),
        Output(UNSAVED_MODAL_ID, "is_open", allow_duplicate=True),
        Input(UNSAVED_SAVE_ID, "n_clicks"),
        Input(UNSAVED_IGNORE_ID, "n_clicks"),
        Input(UNSAVED_CANCEL_ID, "n_clicks"),
        State(STORE_DIRTY, "data"),
        State(STORE_UNSAVED_PENDING, "data"),
        prevent_initial_call=True,
    )
    def resolve_unsaved(saving, ignoring, cancelled, dirty, pending):
        """Run the popup choice: request the saves, or switch, or stay."""
        if pending is None:
            raise PreventUpdate
        target = unsaved.pending_pathname(pending)
        is_nav = unsaved.pending_kind(pending) == "nav"
        if ctx.triggered_id == UNSAVED_SAVE_ID:
            if not unsaved.is_dirty(dirty):
                if is_nav:
                    return no_update, None, no_update, target, False
                # nothing to save — the empty request wakes the owning
                # module's watcher, which replays the pending action
                # (ADR 0049, in-page switches)
                return (
                    unsaved.request_save(dirty),
                    no_update,
                    no_update,
                    no_update,
                    False,
                )
            # the dirty surfaces save through their own flows; the watcher
            # below replays the target once every requested key is clean
            return unsaved.request_save(dirty), no_update, no_update, no_update, True
        if ctx.triggered_id == UNSAVED_IGNORE_ID:
            # the dirty store is cleared wholesale; an in-page action's
            # pending survives until its owning module's watcher consumed
            # it (that watcher fires on the dirty change)
            return (
                no_update,
                None if is_nav else no_update,
                {},
                target if is_nav else no_update,
                False,
            )
        # Cancel: stay on the page, the dashboard keeps its dirty state
        return None, None, no_update, no_update, False

    # ── 1c. Replay the deferred navigation after the saves ────────────────────
    @app.callback(
        Output(UNSAVED_MODAL_ID, "is_open"),
        Output("url", "pathname", allow_duplicate=True),
        Input(STORE_DIRTY, "data"),
        State(STORE_SAVE_REQUEST, "data"),
        State(STORE_UNSAVED_PENDING, "data"),
        prevent_initial_call=True,
    )
    def replay_after_save(dirty, request, pending):
        """Switch to the pending target once every requested save is clean.

        A surface whose save failed stays dirty, so this watcher keeps
        waiting (the popup stays open; the error shows on its surface).
        An in-page action pending replays in its owning module instead —
        only a navigation target is written to the URL here (ADR 0049)."""
        if request is None or pending is None:
            raise PreventUpdate
        if unsaved.pending_kind(pending) != "nav":
            raise PreventUpdate
        if unsaved.keys_missing_save(request, dirty):
            raise PreventUpdate
        return False, unsaved.pending_pathname(pending)

    # ── 2. Toggle sidebar ─────────────────────────────────────────────────────
    @app.callback(
        Output("sidebar", "style"),
        Output("main-content", "style"),
        Output("sidebar-toggle", "children"),
        Output("sidebar-logo-full", "style"),
        Output("sidebar-logo-mini", "style"),
        Output("project-dropdown-wrapper", "style"),
        Output("project-icon", "style"),
        Output("sidebar-collapsed", "data"),
        *[Output(f"label-{nid}", "style") for nid in NAV_LABEL_IDS],
        Output("label-nav-settings", "style"),
        Output("label-nav-help", "style"),
        Input("sidebar-toggle", "n_clicks"),
        State("sidebar-collapsed", "data"),
        prevent_initial_call=True,
    )
    def toggle_sidebar(_, is_collapsed):
        collapsed = not is_collapsed
        width = SIDEBAR_COLLAPSED if collapsed else SIDEBAR_EXPANDED

        sidebar_style = {
            "width": width,
            "minWidth": width,
            "height": "100vh",
            "backgroundColor": SIDEBAR,
            "display": "flex",
            "flexDirection": "column",
            "position": "fixed",
            "left": "0",
            "top": "0",
            "borderRight": f"1px solid {BORDER}",
            "zIndex": "100",
            "overflowX": "hidden",
            "transition": "width 0.25s ease, min-width 0.25s ease",
        }

        content_style = {
            "marginLeft": width,
            "height": "100vh",
            "width": f"calc(100vw - {width})",
            "overflowY": "auto",
            "transition": "margin-left 0.25s ease, width 0.25s ease",
        }

        logo_full_style = {
            "height": "32px",
            "objectFit": "contain",
            "transition": "opacity 0.2s",
            "display": "none" if collapsed else "block",
        }

        logo_mini_style = {
            "height": "28px",
            "width": "28px",
            "objectFit": "contain",
            "display": "block" if collapsed else "none",
        }

        dropdown_style = {
            "padding": "4px 10px 16px",
            "display": "none" if collapsed else "block",
        }

        project_icon_style = {
            "fontSize": "18px",
            "textAlign": "center",
            "padding": "8px 0 16px",
            "cursor": "pointer",
            "display": "block" if collapsed else "none",
        }

        label_style = {
            "marginLeft": "10px",
            "fontSize": "13px",
            "fontWeight": "500",
            "whiteSpace": "nowrap",
            "overflow": "hidden",
            "opacity": "0" if collapsed else "1",
            "width": "0" if collapsed else "auto",
            "transition": "opacity 0.2s",
        }

        label_dim_style = {**label_style, "fontWeight": "400"}

        return (
            sidebar_style,
            content_style,
            "〉" if collapsed else "〈",
            logo_full_style,
            logo_mini_style,
            dropdown_style,
            project_icon_style,
            collapsed,
            *[label_style for _ in NAV_LABEL_IDS],
            label_dim_style,
            label_dim_style,
        )

    # ── 3. Highlight active nav item ──────────────────────────────────────────
    @app.callback(
        [Output(nav_id, "style") for nav_id in NAV_IDS],
        Input("active-nav", "data"),
        State("sidebar-collapsed", "data"),
    )
    def highlight_active(active, collapsed):
        return [_nav_style(nav_id == active, collapsed or False) for nav_id in NAV_IDS]

    # ── 3a. Model Generation group — enter the page or fold the sub-items ─────
    @app.callback(
        Output("nav-mg-collapsed", "data"),
        Output(MG_CARET_ID, "children"),
        Output("url", "pathname", allow_duplicate=True),
        Input(MG_GROUP_ID, "n_clicks"),
        State("url", "pathname"),
        State("nav-mg-collapsed", "data"),
        prevent_initial_call=True,
    )
    def toggle_mg_group(_clicks, pathname, is_collapsed):
        """Header click enters Model Generation with the sub-items unfolded.

        Entering does not pre-select a creation mode — that choice stays with
        the sub-items and the in-view choice card.  Already on the page, the
        same click only folds/unfolds the sub-items.
        """
        if pathname != "/model-generation":
            return False, "▾", "/model-generation"
        collapsed = not is_collapsed
        return collapsed, "▸" if collapsed else "▾", no_update

    # ── 3b. Show/hide the sub-items (group state + sidebar state) ─────────────
    @app.callback(
        Output(MG_CHILDREN_ID, "style"),
        Output(MG_CARET_ID, "style"),
        Input("nav-mg-collapsed", "data"),
        Input("sidebar-collapsed", "data"),
    )
    def toggle_mg_children(group_collapsed, sidebar_collapsed):
        """Sub-items hide when the group is collapsed or the sidebar is mini."""
        hidden = bool(sidebar_collapsed) or bool(group_collapsed)
        children_style = {"display": "none" if hidden else "block"}
        caret_style = {
            "marginLeft": "auto",
            "fontSize": "12px",
            "color": TEXT_DIM,
            "transition": "transform 0.2s",
            "display": "none" if sidebar_collapsed else "block",
        }
        return children_style, caret_style

    # ── 3c. Sub-item click → navigate to Model Generation + request a mode ───
    # Both sub-items render the same page; the chosen mode (manual / from_data)
    # is carried via the URL so the data_driven_model_generation page can apply it and skip
    # its "how should the model be created?" popup.  Setting pathname and the
    # mode-request store in one callback guarantees they update atomically.
    @app.callback(
        Output("url", "pathname"),
        Output("nav-mg-mode-request", "data"),
        Input("nav-mg-manual", "n_clicks"),
        Input("nav-mg-from-data", "n_clicks"),
        prevent_initial_call=True,
    )
    def nav_mg_subitem(_manual_clicks, _from_data_clicks):
        triggered = dash.callback_context.triggered_id
        if triggered == "nav-mg-manual":
            return "/model-generation", "manual"
        if triggered == "nav-mg-from-data":
            return "/model-generation", "from_data"
        raise PreventUpdate

    # ── 3d. Highlight the active Model Generation sub-item from ?mode= ───────
    @app.callback(
        [Output(sid, "style") for sid in MG_SUBITEM_IDS],
        Input("url", "search"),
        State("sidebar-collapsed", "data"),
    )
    def highlight_mg_subitem(search, sidebar_collapsed):
        active_mode = get_param(search, "mode")

        def _style(is_active):
            return {
                "display": "flex",
                "alignItems": "center",
                "padding": "8px 18px" if sidebar_collapsed else "8px 14px 8px 30px",
                "borderRadius": "7px",
                "cursor": "pointer",
                "color": TEXT if is_active else TEXT_NAV,
                "backgroundColor": ACTIVE_BG if is_active else "transparent",
                "marginBottom": "2px",
                "borderLeft": f"3px solid {ACCENT}"
                if is_active
                else "3px solid transparent",
                "transition": "background 0.15s, padding 0.2s",
                "justifyContent": "center" if sidebar_collapsed else "flex-start",
            }

        return [_style(active_mode == "manual"), _style(active_mode == "from_data")]

    # ── 3e. Scenario Analytics group — enter the page or fold the sub-items ──
    @app.callback(
        Output("nav-sa-collapsed", "data"),
        Output(SA_CARET_ID, "children"),
        Output("url", "pathname", allow_duplicate=True),
        Input(SA_GROUP_ID, "n_clicks"),
        State("url", "pathname"),
        State("nav-sa-collapsed", "data"),
        prevent_initial_call=True,
    )
    def toggle_sa_group(_clicks, pathname, is_collapsed):
        """Header click enters Scenario Analytics with the sub-items unfolded.

        Entering does not pre-select a Use Case Template — that choice stays
        with the sub-items and the in-view card.  Already on the page, the
        same click only folds/unfolds the sub-items.
        """
        if pathname != "/scenario-analytics":
            return False, "▾", "/scenario-analytics"
        collapsed = not is_collapsed
        return collapsed, "▸" if collapsed else "▾", no_update

    # ── 3f. Show/hide the SA sub-items (group state + sidebar state) ─────────
    @app.callback(
        Output(SA_CHILDREN_ID, "style"),
        Output(SA_CARET_ID, "style"),
        Input("nav-sa-collapsed", "data"),
        Input("sidebar-collapsed", "data"),
    )
    def toggle_sa_children(group_collapsed, sidebar_collapsed):
        """Sub-items hide when the group is collapsed or the sidebar is mini."""
        hidden = bool(sidebar_collapsed) or bool(group_collapsed)
        children_style = {"display": "none" if hidden else "block"}
        caret_style = {
            "marginLeft": "auto",
            "fontSize": "12px",
            "color": TEXT_DIM,
            "transition": "transform 0.2s",
            "display": "none" if sidebar_collapsed else "block",
        }
        return children_style, caret_style

    # ── 3g. SA sub-items: the Use Case Templates of the project config ──────
    # ADR 0038: the sidebar lists the Use Case Templates of the active config
    # of the sidebar project (read from disk; refreshed by the module store
    # after an editor change while on the page).  Lifecycle Phases are labels.
    @app.callback(
        Output(SA_USE_CASES_ID, "children"),
        Input("project-select", "value"),
        Input(SA_ACTIVE_USE_CASE, "data"),
        Input("sa-use-case-config-store", "data", allow_optional=True),
    )
    def list_sa_use_cases(project_value, active_use_case, use_case_store):
        if use_case_store:
            use_cases = use_case_store.get("use_cases") or []
        else:
            use_cases = _active_use_cases(project_value)
        if not use_cases:
            return html.Small(
                "No Use Case Templates",
                style={"padding": "4px 14px 4px 30px", "color": TEXT_DIM},
            )
        return [use_case_nav_item(u, u["id"] == active_use_case) for u in use_cases]

    # ── 3h. Use Case Template click → Scenario Analytics + preselect it ─────
    # The module reads the store and preselects the template in its
    # new-scenario dialog; nothing goes into the URL (ADR 0038 §7).
    @app.callback(
        Output("url", "pathname", allow_duplicate=True),
        Output(SA_ACTIVE_USE_CASE, "data", allow_duplicate=True),
        Input({"type": "nav-sa-use-case", "index": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def nav_sa_use_case(clicks):
        triggered = dash.callback_context.triggered_id
        # Re-rendered items dispatch with n_clicks 0: not a click
        if not triggered or not any(clicks or []):
            raise PreventUpdate
        if not dash.callback_context.triggered[0]["value"]:
            raise PreventUpdate
        return "/scenario-analytics", triggered["index"]

    # ── 4. Populate project dropdown from disk ────────────────────────────────
    @app.callback(
        Output("project-select", "options"),
        Input("sidebar-collapsed", "data"),
    )
    def populate_projects(_):
        options = scan_project_options(find_projects_base())
        options.append(NEW_PROJECT_OPTION)
        return options

    # ── 4b. Toggle the "New project…" panel of the sidebar ─────────────────────
    # Also clears a stale message whenever the panel hides; the success case
    # needs no message — the freshly created project becomes the selection.
    @app.callback(
        Output("project-new-panel", "style"),
        Output("project-new-msg", "children", allow_duplicate=True),
        Input("project-select", "value"),
        prevent_initial_call=True,
    )
    def toggle_new_project_panel(value):
        """Show the name input + Create button when "New project…" is chosen."""
        show = {
            "display": "flex",
            "alignItems": "center",
            "gap": "6px",
            "marginTop": "8px",
        }
        if value == NEW_PROJECT_VALUE:
            return show, no_update
        return {"display": "none"}, ""

    # ── 4c. Create the project folder, rescan and select the new project ──────
    @app.callback(
        Output("project-select", "options", allow_duplicate=True),
        Output("project-select", "value", allow_duplicate=True),
        Output("project-input-new-name", "value"),
        Output("project-new-msg", "children", allow_duplicate=True),
        Input("project-btn-new-project", "n_clicks"),
        State("project-input-new-name", "value"),
        prevent_initial_call=True,
    )
    def create_new_project(_, raw_name):
        """Create the project with its mandatory folders and select it."""
        if not (raw_name or "").strip():
            return (
                no_update,
                no_update,
                no_update,
                html.Span("Enter a project name first.", style={"color": "#e74c3c"}),
            )
        try:
            project_dir = create_project(find_projects_base(), raw_name)
        except ValueError as exc:
            return (
                no_update,
                no_update,
                no_update,
                html.Span(f"❌ {exc}", style={"color": "#e74c3c"}),
            )
        options = scan_project_options(find_projects_base())
        options.append(NEW_PROJECT_OPTION)
        # selecting the project hides the panel (toggle 4b) and syncs it into
        # the shared project store like a manual selection
        return options, project_dir.name, "", ""

    # ── 5. Sync project selection into the shared store ───────────────────────
    @app.callback(
        Output(STORE_PROJECT, "data"),
        Input("project-select", "value"),
    )
    def project_sync(value):
        if value == NEW_PROJECT_VALUE:
            # sentinel never becomes the active project
            return no_update
        return value or ""

    # ── 6. Sync sidebar project selection into the shell URL ────────────────
    # The shell url carries ?project= so deep links and browser refresh keep
    # the selection.  When a Model Generation sub-item was clicked, the
    # requested creation mode (manual / from_data) is appended as ?mode= so
    # the data_driven_model_generation page can apply it and skip its "how should the
    # model be created?" popup.  Module dcc.Locations are updated separately
    # by ``propagate_project_to_module`` (see below) which fires *after* the
    # module layout is rendered, avoiding a race where the module location
    # does not exist yet.
    #
    # The mode request is consumed (cleared) once it sits in the URL together
    # with a project, so a sub-item clicked before a project stays pending;
    # leaving Model Generation drops any pending request to avoid leaks.
    # Leaving Scenario Analytics additionally clears the chosen Use Case
    # Template so the sidebar highlight starts fresh; Scenario Analytics
    # carries nothing in the URL (ADR 0038 §7).
    @app.callback(
        Output("url", "search"),
        Output("nav-mg-mode-request", "data", allow_duplicate=True),
        Output(SA_ACTIVE_USE_CASE, "data", allow_duplicate=True),
        Input("url", "pathname"),
        Input("project-select", "value"),
        State("nav-mg-mode-request", "data"),
        prevent_initial_call="initial_duplicate",
    )
    def sync_project_to_url(pathname, project_value, mg_mode_request):
        parts = []
        if project_value and project_value != NEW_PROJECT_VALUE:
            parts.append(f"project={quote(project_value, safe='')}")
        carry_mg = pathname == "/model-generation" and bool(mg_mode_request)
        if carry_mg:
            parts.append(f"mode={mg_mode_request}")
        search = ("?" + "&".join(parts)) if parts else ""

        if pathname != "/model-generation":
            consume_mg = None  # leaving Model Generation → drop pending request
        elif carry_mg and project_value:
            consume_mg = None  # mode + project in URL → consumed
        else:
            consume_mg = no_update  # keep pending (no project yet, or no mode)

        consume_use_case = None if pathname != "/scenario-analytics" else no_update
        return search, consume_mg, consume_use_case

    # ── 6b. Seed project-select from ?project= on deep-link / refresh ───────
    # Fires on initial load (prevent_initial_call=False) so deep links with
    # ?project=bicycle_world populate the dropdown.  On subsequent navigation
    # (dcc.Link clears search to "") returns no_update so the dropdown keeps
    # its value — the project lives in STORE_PROJECT, not the URL.
    @app.callback(
        Output("project-select", "value"),
        Input("url", "search"),
        prevent_initial_call=False,
    )
    def init_project_from_url(search):
        project = get_param(search, "project")
        return project if project else no_update

    # ── 7. Propagate ?project= into the active module's dcc.Location ──────
    # MG and SA each have their own dcc.Location (mg-url-location /
    # sa-url-location) and read ?project= from it to hide their in-module
    # picker and pre-load the project.  Two separate single-output callbacks
    # (instead of one multi-output) ensure that a missing target component
    # is silently dropped via ``suppress_callback_exceptions`` without
    # affecting the other output — a Dash 4.4.1 renderer quirk drops ALL
    # outputs of a multi-output callback when one target is absent.
    # ``active-nav.data`` is an output of ``route_page`` so these fire
    # *after* the new layout is in the DOM.
    @app.callback(
        Output("mg-url-location", "search"),
        Input("active-nav", "data"),
        Input("url", "search"),
        prevent_initial_call=False,
    )
    def propagate_project_to_mg(_nav, search):
        return search

    @app.callback(
        Output("sa-url-location", "search"),
        Input("active-nav", "data"),
        Input("url", "search"),
        prevent_initial_call=False,
    )
    def propagate_project_to_sa(_nav, search):
        return search
