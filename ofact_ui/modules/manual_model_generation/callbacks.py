# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# manual_model_generation/callbacks.py
from __future__ import annotations
import time
import traceback
from pathlib import Path

import dash
import plotly.graph_objects as go
from dash import ALL, Input, Output, State
from dash import html
from dash.exceptions import PreventUpdate

from ofact_ui.modules.data_driven_model_generation.dash_app import app
from ofact_ui.modules.shared import current_state_model, unsaved
from ofact_ui.modules.shared.project_discovery import find_projects_base
from ofact_ui.modules.shared.state.store import (
    STORE_DIRTY,
    STORE_PROJECT,
    STORE_SAVE_REQUEST,
    STORE_STATE_MODEL_REF,
    STORE_UNSAVED_PENDING,
)
from layout import UNSAVED_MODAL_ID
from . import process_editing
from .components.nav_grid import (
    nav_selection_text,
    subpanel_visibility,
    tile_route,
)
from .control_adaption import control_adaption
from .panel import _CTX_MENU_STYLE, _MENU_LABELS
from styles import BG_ERROR, BG_PLOT, CARD, COL_DANGER, DD_STYLE, GREY_HINT, WHITE

_SHOW = {"display": "block"}
_HIDE = {"display": "none"}


def _error_fig(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=f"⚠ {msg[:120]}",
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=11, color=COL_DANGER),
    )
    fig.update_layout(
        height=220,
        plot_bgcolor=BG_ERROR,
        paper_bgcolor=WHITE,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def _placeholder_fig(title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=f"<i>{title} — not yet implemented</i>",
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=12, color=GREY_HINT),
    )
    fig.update_layout(
        height=220,
        plot_bgcolor=BG_PLOT,
        paper_bgcolor=WHITE,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


# ── Graph figures (ProcessModelUpdate + Manually-page refresh trigger) ───────


def _render_graphs() -> tuple[go.Figure, go.Figure]:
    """Render network and overview figure from the active state model.

    Returns one ``_error_fig`` per output when no state model is loaded or a
    renderer raises, so the graph callbacks never crash the page.
    """
    state_model = control_adaption.get_state_model()
    if state_model is None:
        return _error_fig("State model not loaded"), _error_fig(
            "State model not loaded"
        )

    from .visualizers import (
        get_process_network_figure,
        get_process_overview_table,
    )

    def _safe(fn):
        try:
            return fn(state_model)
        except Exception as exc:
            return _error_fig(f"{type(exc).__name__}: {exc}")

    return (
        _safe(get_process_network_figure),
        _safe(get_process_overview_table),
    )


@app.callback(
    Output("mg-ma-process-network", "figure"),
    Output("mg-ma-process-overview", "figure"),
    Input("mg-store-exec-state", "data"),
    prevent_initial_call=True,
)
def update_model_adaption_graphs(exec_state: dict):
    """Populate both figures when ProcessModelUpdate completes.

    Embedded mode only: the MG-owned ``mg-store-exec-state`` never exists on
    the Manually page, where ``refresh_model_adaption_graphs`` is the graph
    trigger instead.
    """
    if not exec_state or exec_state.get("ProcessModelUpdate") != "done":
        raise PreventUpdate

    return _render_graphs()


@app.callback(
    Output("mg-ma-process-network", "figure", allow_duplicate=True),
    Output("mg-ma-process-overview", "figure", allow_duplicate=True),
    Input("mg-ma-store-refresh", "data"),
    prevent_initial_call=True,
)
def refresh_model_adaption_graphs(refresh_ts: int | float):
    """Re-render both figures after the refresh signal was bumped.

    The Manually page never mounts ``mg-store-exec-state``, so the local
    refresh signal store is the only way to redraw the graphs there (after a
    picker load or an applied edit). ``allow_duplicate`` lets both callbacks
    target the same figures (MG precedent: ``execution_callbacks.py``).
    """
    return _render_graphs()


# ── Render parameter form when a class name is entered ────────────────────────


@app.callback(
    Output("mg-dag-gen-parameter-form", "children"),
    Input("mg-edit-gen-class", "value"),
    prevent_initial_call=True,
)
def render_parameter_form(class_name: str | None):
    """Render a ``ParameterForm`` for the given class name.

    Triggered when the user types a class name in the General editor.
    Returns an empty div if the class is unknown or has no editable params.
    """
    if not class_name or not class_name.strip():
        return []

    from .components.form import ParameterForm

    state_model = control_adaption.get_state_model()

    try:
        form = ParameterForm(
            class_name.strip(),
            id_prefix="mg-edit-gen",
            state_model=state_model,
        )
        return [form.render()]
    except Exception as exc:
        print(f"[model_adaption] render_parameter_form: {traceback.format_exc()}")
        return [
            html.Div(
                f"⚠ {type(exc).__name__}: {exc}",
                style={"fontSize": "12px", "color": COL_DANGER, "padding": "4px 0"},
            )
        ]


# ── Collect form values into a Store on Update button click ───────────────────


@app.callback(
    Output("mg-store-dag-gen-params", "data"),
    Input("mg-btn-update-dag-gen", "n_clicks"),
    State({"type": "mg-edit-gen-param", "param": dash.ALL}, "id"),
    State({"type": "mg-edit-gen-param", "param": dash.ALL}, "value"),
    State("mg-edit-gen-class", "value"),
    prevent_initial_call=True,
)
def collect_gen_form_params(
    n_clicks: int,
    field_ids: list[dict],
    field_values: list,
    class_name: str | None,
) -> dict:
    """Collect ParameterForm field values into a dcc.Store.

    Triggered when the user clicks the Update button in the General editor.
    Builds a ``{"class": str, "parameters": dict}`` payload from all
    pattern-matching form fields.
    """
    if not class_name or not class_name.strip():
        raise PreventUpdate

    params = {}
    for fid, val in zip(field_ids, field_values):
        param_name = fid["param"]
        params[param_name] = val

    payload = {"class": class_name.strip(), "parameters": params}
    control_adaption.set_params(payload)
    return payload


# ── Manual-mode nav grid: accordion, selection text, process-model redirect ───


@app.callback(
    Output({"type": "mg-nav-subpanel", "index": ALL}, "hidden"),
    Output("mg-nav-grid-selection", "children"),
    Input({"type": "mg-nav-button", "index": ALL}, "n_clicks"),
    Input({"type": "mg-nav-sub-button", "index": ALL}, "n_clicks"),
    State({"type": "mg-nav-subpanel", "index": ALL}, "hidden"),
    prevent_initial_call=True,
)
def show_nav_selection(_, __, sub_hidden):
    """Toggle second-level lists exclusively and display the last selection.

    Domain-area buttons open their own second-level list and close all
    others (exclusive accordion) — clicking the open card closes it again.
    Second-level buttons keep their area's list open and only refresh the
    selection text. Parts has no second level, so it only refreshes the text.
    """
    triggered = dash.ctx.triggered_id
    if not isinstance(triggered, dict) or "index" not in triggered:
        return dash.no_update

    if triggered["type"] == "mg-nav-sub-button":
        return [dash.no_update] * len(
            sub_hidden
        ), f"Selected: {nav_selection_text(triggered)}"

    return (
        subpanel_visibility(triggered, sub_hidden),
        f"Selected: {triggered['index']}",
    )


@app.callback(
    Output("url", "pathname", allow_duplicate=True),
    Input({"type": "mg-nav-sub-button", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def goto_process_model(_clicks):
    """Route the Process Model tile to the level 3 process model view.

    Writes the shell's ``url`` Location (combined app only) so the router
    renders the Manually page; ``?project=`` stays in the URL and the
    shared project store keeps the panel working. In standalone runs the
    callback never fires (no ``url`` component, suppressed anyway).
    """
    route = tile_route(dash.ctx.triggered_id)
    if route is None:
        raise PreventUpdate
    return route


# ── Level 3 interaction: picker, right-click menu, edit modal (plan step 6) ──

# Sentinel option of the StateModel picker ("create new" inline panel).
_NEW_VALUE = "__new__"
_NEW_OPTION = {"label": "🆕  New state model…", "value": _NEW_VALUE}

# Dropdown visibility (style prop replaces, so both carry the full look).
_DD_SHOW = {**DD_STYLE, "width": "100%"}
_DD_HIDE = {"display": "none"}
_NODE_INFO_SHOW = {**CARD, "display": "block", "marginBottom": "12px"}

# Actions that show the group dropdown / require a target selection in the
# edit modal (dropdown matrix of the plan; add_predecessor_group keeps the
# target optional so an empty group can be created, plan decision 1).
_GROUP_ACTIONS = (
    "delete_predecessor_group",
    "add_predecessor_to_group",
    "remove_predecessor_from_group",
)
_TARGET_REQUIRED_ACTIONS = (
    "add_successor",
    "delete_successor",
    "add_predecessor_to_group",
    "remove_predecessor_from_group",
)

_MSG_ERROR_STYLE = {"color": COL_DANGER}


def _msg_error(text: str) -> html.Span:
    """Return an error message span for ``mg-ma-msg``."""
    return html.Span(text, style=_MSG_ERROR_STYLE)


def _process_name(customdata) -> str | None:
    """Normalize a node customdata payload (scalar or 1-element list)."""
    if isinstance(customdata, (list, tuple)):
        customdata = customdata[0] if customdata else None
    if customdata is None:
        return None
    return str(customdata)


def _click_name(click_data: dict | None) -> str | None:
    """Return the clicked node's process name from a graph ``clickData``."""
    if not click_data:
        return None
    points = click_data.get("points") or []
    if not points:
        return None
    return _process_name(points[0].get("customdata"))


def _project_dir(project_value) -> Path | None:
    """Resolve the shared project selection into a project directory."""
    if not project_value:
        return None
    return find_projects_base() / project_value


def _state_model_options(project_dir: Path) -> list[dict]:
    """Return the picker options: state model files plus the *__new__* row."""
    files = process_editing.list_state_model_files(str(project_dir))
    return [{"label": f, "value": f} for f in files] + [_NEW_OPTION]


def target_options_for(action: str, process, group_index: int | None) -> list[str]:
    """Return the process names selectable as target for *action*.

    Implements the edit-modal dropdown matrix: successors exclude existing
    ones, add-successor candidates exclude self and successors, group
    member/alternative candidates depend on the picked *group_index*.
    """
    state_model = control_adaption.get_state_model()
    if state_model is None:
        return []
    from ofact.twin.state_model.processes import ValueAddedProcess

    all_names = [
        p.name
        for p in state_model.get_all_processes()
        if isinstance(p, ValueAddedProcess)
    ]
    if action == "add_successor":
        successors = {s.name for s in process.successors}
        return [n for n in all_names if n != process.name and n not in successors]
    if action == "delete_successor":
        return [s.name for s in process.successors]
    if action == "add_predecessor_group":
        return [n for n in all_names if n != process.name]
    if action in ("add_predecessor_to_group", "remove_predecessor_from_group"):
        if group_index is None or not 0 <= group_index < len(process.predecessors):
            return []
        member_names = {m.name for m in process.predecessors[group_index]}
        if action == "remove_predecessor_from_group":
            return sorted(member_names)
        return [n for n in all_names if n != process.name and n not in member_names]
    return []


def build_edit_modal(action: str, rc) -> dict:
    """Build the edit-modal payload for a context-menu action.

    Args:
        action: One of ``CONTEXT_MENU_OPERATIONS``.
        rc: Right-click payload (``{"cd": name, ...}``) or ``None``.

    Returns:
        A dict with ``error`` when the state model or the right-clicked
        process is missing; otherwise title, group/target dropdown
        options, values, styles, multi/clearable flags, the pending-edit
        payload and the default group index.
    """
    state_model = control_adaption.get_state_model()
    name = _process_name(rc.get("cd")) if isinstance(rc, dict) else None
    process = (
        process_editing.find_process(state_model, name)
        if name and state_model is not None
        else None
    )
    if process is None:
        return {
            "error": f"Process not found: {name}"
            if name
            else "No process under the cursor"
        }

    if action in _GROUP_ACTIONS:
        summary = process_editing.predecessor_group_summary(process)
        group_options = [
            {"label": f"Group {i}: {line}", "value": i}
            for i, line in enumerate(summary)
        ]
        group_style = _DD_SHOW
        group_value = 0 if group_options else None
    else:
        group_options, group_style, group_value = [], _DD_HIDE, None

    target_names = target_options_for(action, process, group_value)
    return {
        "title": f"{_MENU_LABELS[action]} — {process.name}",
        "group_options": group_options,
        "group_value": group_value,
        "group_style": group_style,
        "target_options": [{"label": n, "value": n} for n in target_names],
        "target_value": None,
        "target_style": _DD_HIDE if action == "delete_predecessor_group" else _DD_SHOW,
        "target_multi": action == "add_predecessor_group",
        "target_clearable": action == "add_predecessor_group",
        "pending": {"action": action, "process": process.name},
    }


def apply_pending_edit(pending, group_index, target) -> tuple[str, bool]:
    """Execute the pending modal edit against the active state model.

    Args:
        pending: ``{"action": str, "process": str}`` of the open modal.
        group_index: Picked predecessor group index (or ``None``).
        target: Picked target process name (single or multi list).

    Returns:
        ``(message, changed)`` like the ``process_editing`` operations —
        the message always goes to ``mg-ma-msg``; *changed* bumps the
        refresh signal and closes the modal, so any unapplied attempt
        (missing selection, no-op, failure) keeps it open for a retry.
    """
    if not pending:
        return "No pending edit.", False
    action = pending.get("action")
    state_model = control_adaption.get_state_model()
    if state_model is None:
        return "State model not loaded.", False
    process_name = pending.get("process")

    if action in _GROUP_ACTIONS and group_index is None:
        return "Select a predecessor group first.", False
    if action in _TARGET_REQUIRED_ACTIONS and not target:
        return "Select a target process first.", False
    if action in _GROUP_ACTIONS:
        group_index = int(group_index)

    if action == "add_successor":
        message, changed = process_editing.add_successor(
            state_model, process_name, target
        )
    elif action == "delete_successor":
        message, changed = process_editing.delete_successor(
            state_model, process_name, target
        )
    elif action == "add_predecessor_group":
        members = [target] if isinstance(target, str) else list(target or [])
        message, changed = process_editing.add_predecessor_group(
            state_model, process_name, members
        )
    elif action == "delete_predecessor_group":
        message, changed = process_editing.delete_predecessor_group(
            state_model, process_name, group_index
        )
    elif action == "add_predecessor_to_group":
        message, changed = process_editing.add_predecessor_to_group(
            state_model, process_name, group_index, target
        )
    elif action == "remove_predecessor_from_group":
        message, changed = process_editing.remove_predecessor_from_group(
            state_model, process_name, group_index, target
        )
    else:
        return f"Unknown action: {action}", False
    return message, changed


# ── StateModel picker (shared project store → file list → load/create) ───────


@app.callback(
    Output("mg-ma-dd-state-model", "options"),
    Output("mg-ma-dd-state-model", "value"),
    Output("mg-ma-msg", "children"),
    Input(STORE_PROJECT, "data"),
    State(STORE_STATE_MODEL_REF, "data"),
)
def update_state_model_options(project_value: str | None, state_model_ref: str | None):
    """Populate the StateModel picker from the shared project selection.

    Serves both header mounts: the nav grid of manual creation mode and
    the level 3 panel share the ``mg-ma-dd-state-model`` dropdown
    (exclusive routes, one id per layout).

    No implicit first-file select (plan decision 2): the value stays
    empty unless the shared state-model reference names one of the
    project's files. That reference only ever holds a deliberately
    picked file (header mount on either view), so the view starts with
    the file picked last.
    """
    project_dir = _project_dir(project_value)
    if project_dir is None:
        return [], None, "Select a project first (sidebar project picker)."
    if not project_dir.is_dir():
        return (
            [_NEW_OPTION],
            None,
            f"Project directory not found: {project_value}",
        )
    options = _state_model_options(project_dir)
    files = [option["value"] for option in options if option["value"] != _NEW_VALUE]
    value = state_model_ref if state_model_ref in files else None
    return options, value, ""


@app.callback(
    Output("mg-ma-panel-new", "style"),
    Input("mg-ma-dd-state-model", "value"),
)
def toggle_new_panel(value):
    """Show the inline create row only while the *__new__* sentinel is set.

    Serves both header mounts (nav grid and level 3 panel).
    """
    if value == _NEW_VALUE:
        return {"display": "flex", "alignItems": "center", "gap": "6px"}
    return _HIDE


@app.callback(
    Output("mg-ma-store-refresh", "data"),
    Output("mg-ma-msg", "children", allow_duplicate=True),
    Output(STORE_STATE_MODEL_REF, "data"),
    # ADR 0049: bounce the picker and defer the pick while a surface is dirty
    Output("mg-ma-dd-state-model", "value", allow_duplicate=True),
    Output(STORE_UNSAVED_PENDING, "data", allow_duplicate=True),
    Output("mg-ma-store-loaded-ref", "data"),
    Input("mg-ma-dd-state-model", "value"),
    State(STORE_PROJECT, "data"),
    State(STORE_DIRTY, "data"),
    State(STORE_STATE_MODEL_REF, "data"),
    State("mg-ma-dd-state-model", "options"),
    State("mg-ma-store-loaded-ref", "data"),
    prevent_initial_call=True,
)
def on_state_model_selected(
    file_name, project_value, dirty, state_model_ref, options, loaded_ref
):
    """Load the picked state model file and bump the graph refresh signal.

    Serves both header mounts (nav grid and level 3 panel).

    A successful load also becomes the shared state-model reference, so
    later visits of either view start with the file picked last;
    failures keep the previous reference.

    Unsaved-changes guard (ADR 0049): while any surface is dirty, the pick
    is deferred — the dropdown bounces back to the current reference, the
    target waits in the pending store and the app-level popup asks
    (``open_unsaved_popup``); the replay watcher below applies the pick
    once it resolved. A pick of an already-loaded file is a no-op, so the
    bounce never reloads (and thereby discards) the model it protects.
    """
    if not file_name or file_name == _NEW_VALUE:
        raise PreventUpdate
    if file_name == loaded_ref:
        raise PreventUpdate
    if unsaved.is_dirty(dirty):
        option_values = [o.get("value") for o in (options or [])]
        bounce = state_model_ref if state_model_ref in option_values else None
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            bounce,
            unsaved.pending_action({"action": "mg-ma-load", "file": file_name}),
            dash.no_update,
        )
    project_dir = _project_dir(project_value)
    if project_dir is None:
        return (
            dash.no_update,
            _msg_error("Select a project first."),
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )
    file_path = project_dir / "models" / "state" / file_name
    try:
        result = control_adaption.load_state_model(str(file_path))
    except FileNotFoundError:
        return (
            dash.no_update,
            _msg_error(f"File not found: {file_name}"),
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )
    except Exception as exc:
        return (
            dash.no_update,
            _msg_error(f"{type(exc).__name__}: {exc}"),
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )
    if result != "ok":
        return (
            dash.no_update,
            _msg_error(result.removeprefix("error:")),
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )
    # the loaded model is the current StateModel (ADR 0026 rule 7); ref == file_name
    current_state_model.set_current(
        control_adaption.get_state_model(), Path(file_name).stem, file_path
    )
    return (
        time.time(),
        f"Loaded {file_name}",
        file_name,
        dash.no_update,
        dash.no_update,
        file_name,
    )


@app.callback(
    Output("mg-ma-dd-state-model", "options", allow_duplicate=True),
    Output("mg-ma-dd-state-model", "value", allow_duplicate=True),
    Output("mg-ma-msg", "children", allow_duplicate=True),
    Output("mg-ma-input-new-name", "value"),
    # ADR 0049: defer the create while a surface is dirty
    Output(STORE_UNSAVED_PENDING, "data", allow_duplicate=True),
    Input("mg-ma-btn-new-create", "n_clicks"),
    State("mg-ma-input-new-name", "value"),
    State(STORE_PROJECT, "data"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def on_create_state_model(_, name, project_value, dirty):
    """Create the project's new empty state model and select it.

    Serves both header mounts (nav grid and level 3 panel).

    Selecting the new file cascades: the toggle callback hides the create
    row and ``on_state_model_selected`` re-loads the model and bumps the
    refresh signal, so this callback never writes them itself.

    Unsaved-changes guard (ADR 0049): creating replaces the in-memory
    state model, so while a surface is dirty the create is deferred
    through the pending store and the app-level popup asks first.
    """
    if not name or not str(name).strip():
        return (
            dash.no_update,
            dash.no_update,
            _msg_error("Enter a state model name first."),
            dash.no_update,
            dash.no_update,
        )
    project_dir = _project_dir(project_value)
    if project_dir is None:
        return (
            dash.no_update,
            dash.no_update,
            _msg_error("Select a project first."),
            dash.no_update,
            dash.no_update,
        )
    clean_name = str(name).strip()
    if unsaved.is_dirty(dirty):
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            unsaved.pending_action({"action": "mg-ma-create", "name": clean_name}),
        )
    result = control_adaption.new_state_model(clean_name, str(project_dir))
    if result != "ok":
        return (
            dash.no_update,
            dash.no_update,
            _msg_error(result.removeprefix("error:")),
            dash.no_update,
            dash.no_update,
        )
    file_name = clean_name if clean_name.endswith(".pkl") else f"{clean_name}.pkl"
    return (
        _state_model_options(project_dir),
        file_name,
        f"Created {file_name}",
        "",
        dash.no_update,
    )


# ── Unsaved-changes guard, Manully surfaces (ADR 0049) ────────────────────────


@app.callback(
    Output(UNSAVED_MODAL_ID, "is_open", allow_duplicate=True),
    Input(STORE_UNSAVED_PENDING, "data"),
    State(UNSAVED_MODAL_ID, "is_open"),
    prevent_initial_call=True,
)
def open_unsaved_popup(pending, modal_open):
    """Open the app-level popup for a deferred in-page switch (ADR 0049).

    A pure single-output callback: when the modal is not part of the
    layout (standalone runs, no shell), only this write is dropped
    instead of the whole multi-output response (Dash 4.4.1 quirk).
    Navigation pendings never get here — ``guard_page`` opens theirs.
    """
    if pending is None or unsaved.pending_kind(pending) != "action":
        raise PreventUpdate
    if modal_open:
        raise PreventUpdate
    return True


@app.callback(
    Output("mg-ma-dd-state-model", "options", allow_duplicate=True),
    Output(STORE_UNSAVED_PENDING, "data", allow_duplicate=True),
    Output(UNSAVED_MODAL_ID, "is_open", allow_duplicate=True),
    Output("mg-ma-dd-state-model", "value", allow_duplicate=True),
    Output("mg-ma-msg", "children", allow_duplicate=True),
    Input(STORE_DIRTY, "data"),
    Input(STORE_SAVE_REQUEST, "data"),
    State(STORE_UNSAVED_PENDING, "data"),
    State(STORE_PROJECT, "data"),
    prevent_initial_call=True,
)
def replay_pending_state_model_action(dirty, request, pending, project_value):
    """Apply the deferred Manully switch once the popup resolved (ADR 0049).

    Fires on every dirty / save-request change: while requested keys are
    still dirty it keeps waiting (a failed save keeps the popup open, the
    error shows on its surface). Firing with no request left — "Ignore"
    clears the dirty store wholesale, a cancelled pending is already
    gone — applies the deferred pick or create immediately.
    """
    if pending is None or unsaved.pending_kind(pending) != "action":
        raise PreventUpdate
    action = pending.get("action")
    if action not in ("mg-ma-load", "mg-ma-create"):
        raise PreventUpdate
    if request is not None and unsaved.keys_missing_save(request, dirty):
        raise PreventUpdate
    file_name = pending.get("file")
    options = dash.no_update
    if action == "mg-ma-create":
        name = pending.get("name") or ""
        project_dir = _project_dir(project_value)
        if project_dir is None:
            return (
                dash.no_update,
                None,
                False,
                dash.no_update,
                _msg_error("Select a project first."),
            )
        result = control_adaption.new_state_model(str(name), str(project_dir))
        if result != "ok":
            return (
                dash.no_update,
                None,
                False,
                dash.no_update,
                _msg_error(result.removeprefix("error:")),
            )
        file_name = name if str(name).endswith(".pkl") else f"{name}.pkl"
        options = _state_model_options(project_dir)
    if not file_name:
        return (
            dash.no_update,
            None,
            False,
            dash.no_update,
            _msg_error("Deferred switch lost its file."),
        )
    # clearing the pending re-arms open_unsaved_popup; the dropdown write
    # cascades through on_state_model_selected, which loads the file clean
    return options, None, False, file_name, dash.no_update


# ── Right-click: clientside capture + poll (MG execution_callbacks pattern) ──
# Dash 4 wraps the real Plotly div in a wrapper div carrying the component id,
# so the setup resolves the inner .js-plotly-plot div for hover events and
# keeps the contextmenu listener on the wrapper


app.clientside_callback(
    """
    function(figure) {
        var host = document.getElementById('mg-ma-process-network');
        if (!host) return window.dash_clientside.no_update;
        if (host._rcContextHandler) {
            host.removeEventListener('contextmenu', host._rcContextHandler);
            host._rcContextHandler = null;
        }
        function doSetup() {
            var gd = host.querySelector('.js-plotly-plot');
            if (!gd || !gd.on) { setTimeout(doSetup, 300); return; }
            if (!gd._rcHoverBound) {
                gd._rcHoverBound = true;
                gd.on('plotly_hover', function(data) {
                    if (data && data.points && data.points[0])
                        window._ma_last_hover = data.points[0].customdata;
                });
            }
            if (!host._rcContextHandler) {
                host._rcContextHandler = function(e) {
                    e.preventDefault();
                    if (window._ma_last_hover)
                        window._ma_rc = {
                            cd: window._ma_last_hover,
                            x: e.clientX,
                            y: e.clientY,
                            ts: Date.now(),
                            _used: false,
                        };
                };
                host.addEventListener('contextmenu', host._rcContextHandler);
            }
        }
        doSetup();
        return window.dash_clientside.no_update;
    }
    """,
    Output("mg-ma-store-rc", "data"),
    Input("mg-ma-process-network", "figure"),
)

app.clientside_callback(
    """
    function(n) {
        if (window._ma_rc && !window._ma_rc._used) {
            window._ma_rc._used = true;
            return {
                cd: window._ma_rc.cd,
                x: window._ma_rc.x,
                y: window._ma_rc.y,
                ts: window._ma_rc.ts,
            };
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output("mg-ma-store-rc", "data", allow_duplicate=True),
    Input("mg-ma-interval-rc", "n_intervals"),
    prevent_initial_call=True,
)


@app.callback(
    Output("mg-ma-ctx-menu", "style"),
    Input("mg-ma-store-rc", "data"),
    prevent_initial_call=True,
)
def open_context_menu(rc) -> dict:
    """Open the context menu at the right-clicked node's cursor position.

    Unknown node names keep the menu closed — a stale payload from a
    re-rendered or switched model never opens a dead menu.
    """
    name = _process_name(rc.get("cd")) if isinstance(rc, dict) else None
    state_model = control_adaption.get_state_model()
    if not name or state_model is None:
        raise PreventUpdate
    if process_editing.find_process(state_model, name) is None:
        raise PreventUpdate
    return {
        **_CTX_MENU_STYLE,
        "display": "block",
        "top": f"{int(rc.get('y', 0))}px",
        "left": f"{int(rc.get('x', 0))}px",
    }


# ── Context menu buttons → edit modal (dropdown matrix) ──────────────────────


@app.callback(
    Output("mg-ma-modal-edit", "style"),
    Output("mg-ma-modal-title", "children"),
    Output({"type": "mg-ma-modal-dd", "key": "group"}, "options"),
    Output({"type": "mg-ma-modal-dd", "key": "group"}, "value"),
    Output({"type": "mg-ma-modal-dd", "key": "group"}, "style"),
    Output({"type": "mg-ma-modal-dd", "key": "target"}, "options"),
    Output({"type": "mg-ma-modal-dd", "key": "target"}, "value"),
    Output({"type": "mg-ma-modal-dd", "key": "target"}, "style"),
    Output({"type": "mg-ma-modal-dd", "key": "target"}, "multi"),
    Output({"type": "mg-ma-modal-dd", "key": "target"}, "clearable"),
    Output("mg-ma-store-pending-edit", "data"),
    Output("mg-ma-ctx-menu", "style", allow_duplicate=True),
    Output("mg-ma-msg", "children", allow_duplicate=True),
    Input({"type": "mg-ma-ctx-btn", "action": ALL}, "n_clicks"),
    State("mg-ma-store-rc", "data"),
    prevent_initial_call=True,
)
def open_edit_modal(_, rc):
    """Open the edit modal for the clicked menu action (dropdown matrix).

    The action comes from the pattern id (only callback using
    ``dash.ctx`` here); the payload dict is built by
    ``build_edit_modal`` so the body stays testable without a Dash context.
    """
    payload = build_edit_modal(dash.ctx.triggered_id["action"], rc)
    if "error" in payload:
        return (
            *(dash.no_update for _ in range(11)),
            dict(_CTX_MENU_STYLE),
            _msg_error(payload["error"]),
        )
    return (
        _SHOW,
        payload["title"],
        payload["group_options"],
        payload["group_value"],
        payload["group_style"],
        payload["target_options"],
        payload["target_value"],
        payload["target_style"],
        payload["target_multi"],
        payload["target_clearable"],
        payload["pending"],
        dict(_CTX_MENU_STYLE),
        dash.no_update,
    )


@app.callback(
    Output(
        {"type": "mg-ma-modal-dd", "key": "target"}, "options", allow_duplicate=True
    ),
    Output({"type": "mg-ma-modal-dd", "key": "target"}, "value", allow_duplicate=True),
    Input({"type": "mg-ma-modal-dd", "key": "group"}, "value"),
    State("mg-ma-store-pending-edit", "data"),
    prevent_initial_call=True,
)
def cascade_target_options(group_index, pending):
    """Restrict the target options to the picked predecessor group."""
    if not pending or pending.get("action") not in (
        "add_predecessor_to_group",
        "remove_predecessor_from_group",
    ):
        raise PreventUpdate
    state_model = control_adaption.get_state_model()
    if state_model is None:
        raise PreventUpdate
    process = process_editing.find_process(state_model, pending.get("process"))
    if process is None:
        raise PreventUpdate
    names = target_options_for(pending["action"], process, group_index)
    return [{"label": n, "value": n} for n in names], None


@app.callback(
    Output("mg-ma-msg", "children", allow_duplicate=True),
    Output("mg-ma-modal-edit", "style", allow_duplicate=True),
    Output("mg-ma-store-refresh", "data", allow_duplicate=True),
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Input("mg-ma-btn-apply", "n_clicks"),
    State("mg-ma-store-pending-edit", "data"),
    State({"type": "mg-ma-modal-dd", "key": "group"}, "value"),
    State({"type": "mg-ma-modal-dd", "key": "target"}, "value"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def apply_edit(_, pending, group_index, target, dirty):
    """Apply the pending edit and close the modal only on success.

    An unapplied attempt (missing selection, no-op edit, failure) keeps
    the modal open so the user can correct the selection and retry; the
    message always updates and is error-coloured when nothing changed.
    """
    if _ is None:
        # renderer page-mount: value-less fire of the apply button
        raise PreventUpdate
    message, changed = apply_pending_edit(pending, group_index, target)
    refresh = time.time() if changed else dash.no_update
    style = _HIDE if changed else dash.no_update
    msg = message if changed else _msg_error(message)
    # ADR 0049: an actually applied edit is unsaved until "Save" persists
    dirty_out = (
        unsaved.mark_dirty(dirty, "mg-ma-btn-save") if changed else dash.no_update
    )
    return msg, style, refresh, dirty_out


@app.callback(
    Output("mg-ma-modal-edit", "style", allow_duplicate=True),
    Input("mg-ma-btn-cancel", "n_clicks"),
    Input("mg-ma-modal-backdrop", "n_clicks"),
    prevent_initial_call=True,
)
def close_edit_modal(_, __):
    """Close the edit modal (Cancel button or backdrop click)."""
    return _HIDE


# ── Node click: selected-process store + predecessor group info ───────────────


@app.callback(
    Output("mg-ma-store-selected-process", "data"),
    Output("mg-ma-node-info", "children"),
    Output("mg-ma-node-info", "style"),
    Output("mg-ma-ctx-menu", "style", allow_duplicate=True),
    Input("mg-ma-process-network", "clickData"),
    prevent_initial_call=True,
)
def show_node_info(click_data):
    """Show the clicked node's predecessor groups and close the menu."""
    name = _click_name(click_data)
    if not name:
        raise PreventUpdate
    state_model = control_adaption.get_state_model()
    if state_model is None:
        raise PreventUpdate
    process = process_editing.find_process(state_model, name)
    if process is None:
        raise PreventUpdate
    lines = process_editing.predecessor_group_summary(process)
    if lines:
        groups = html.Ul(
            [html.Li(f"Group {i}: {line}") for i, line in enumerate(lines)],
            style={"fontSize": "12px", "margin": "4px 0 0", "paddingLeft": "18px"},
        )
    else:
        groups = html.Div(
            "No predecessor groups",
            style={"fontSize": "12px", "margin": "4px 0 0"},
        )
    children = [html.B(f"Predecessor groups — {process.name}"), groups]
    return name, children, _NODE_INFO_SHOW, dict(_CTX_MENU_STYLE)


# ── Save button: persist the MAD state model ─────────────────────────────────


@app.callback(
    Output("mg-ma-msg", "children", allow_duplicate=True),
    Output(STORE_DIRTY, "data", allow_duplicate=True),
    Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
    Input("mg-ma-btn-save", "n_clicks"),
    # ADR 0049: the popup's "Save" requests this flow
    Input(STORE_SAVE_REQUEST, "data"),
    State(STORE_DIRTY, "data"),
    prevent_initial_call=True,
)
def save_state_model(_, request, dirty):
    """Persist the MAD state model back to the file it was loaded from."""
    dirty_key = "mg-ma-btn-save"
    # ADR 0049: idle on a renderer page-mount (no click, no popup request)
    if unsaved.is_mount_fire(_, request):
        raise PreventUpdate
    # ADR 0049: idle when the popup requested another surface's save, not ours
    if unsaved.requested_keys(request) and dirty_key not in unsaved.requested_keys(
        request
    ):
        raise PreventUpdate
    result = control_adaption.store_results()
    if result.get("status") == "done":
        # ADR 0049: saved — the surface is clean, the request is acknowledged
        return (
            result.get("msg", "Saved."),
            unsaved.mark_clean(dirty, dirty_key),
            unsaved.request_done(request, dirty_key),
        )
    return (
        _msg_error(str(result.get("msg", "Saving failed."))),
        dash.no_update,
        dash.no_update,
    )
