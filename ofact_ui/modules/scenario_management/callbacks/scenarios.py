# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""scenarios — scenario lifecycle, slot assignment, UI state and mode layout."""

from datetime import datetime
from pathlib import Path

import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, html, no_update
from dash.exceptions import PreventUpdate
from ofact_ui.modules.shared.replay_instance import drop_replay
from ofact_ui.modules.analytics.callbacks.runtime import (
    PHYSICAL_RESOURCES,
    STATE_MODELS,
)
from ofact_ui.modules.scenario_analytics.utils.colors import (
    MAX_SCENARIOS,
    hex_to_rgba,
    pick_color,
)
from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
    prefill_from_scenario_yaml,
)
from ofact_ui.modules.shared.context import Ctx
from ofact_ui.modules.shared.helpers import get_scenario_path


def register(ctx: Ctx):
    _register_scenario_type_modal(ctx)
    _register_use_case_card(ctx)
    _register_use_case_choice(ctx)
    _register_use_case_select(ctx)
    _register_mode_filter(ctx)
    _register_scenario_state_callback(ctx)
    _register_slot_change_callback(ctx)
    _register_scenario_ui_callback(ctx)
    _register_pill_status_callbacks(ctx)
    _register_delete_cleanup(ctx)
    _register_scenario_mode_layout(ctx)
    _register_open_file(ctx)
    _register_summary(ctx)
    _register_changes_info(ctx)
    _register_reset_orders(ctx)
    _register_duplicate_dialog(ctx)
    _register_duplicate(ctx)
    _register_panel_follows_agents_file(ctx)


# ── Type modal ────────────────────────────────────────────────────────────────


def _register_scenario_type_modal(ctx: Ctx):
    @ctx.app.callback(
        Output("sa-scenario-type-modal", "is_open"),
        Input("sa-add-scenario-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def open_modal(n_clicks):
        """The '+' button opens the new-scenario dialog."""
        return True


# ── Use Case Template choice — sidebar sub-item or in-view card (ADR 0038 §7) ─

# Shell store of the combined app (absent in the standalone app)
_NAV_ACTIVE_USE_CASE = "nav-sa-active-use-case"


def _register_use_case_card(ctx: Ctx):
    from ofact_ui.modules.scenario_analytics.config_picker import USE_CASE_STORE
    from ofact_ui.modules.scenario_analytics.layouts.builder import (
        SA_USE_CASE_CARD_STYLE,
        use_case_button,
    )

    @ctx.app.callback(
        Output("sa-use-case-buttons", "children"),
        Output("sa-sub-area-card", "style"),
        Input(USE_CASE_STORE, "data"),
        Input("sa-scenarios-state-store", "data"),
        prevent_initial_call=False,
    )
    def fill_use_case_card(use_case_store, scenarios_state):
        """One button per Use Case Template; shown while no scenario exists."""
        use_cases = (use_case_store or {}).get("use_cases") or []
        hidden = not use_cases or bool((scenarios_state or {}).get("created"))
        style = (
            {**SA_USE_CASE_CARD_STYLE, "display": "none"}
            if hidden
            else (SA_USE_CASE_CARD_STYLE)
        )
        return [use_case_button(u) for u in use_cases], style


def _register_use_case_choice(ctx: Ctx):
    from dash import ALL

    @ctx.app.callback(
        Output("sa-use-case-select", "value", allow_duplicate=True),
        Output("sa-scenario-type-modal", "is_open", allow_duplicate=True),
        Input({"type": "sa-use-case-btn", "index": ALL}, "n_clicks"),
        Input(_NAV_ACTIVE_USE_CASE, "data", allow_optional=True),
        prevent_initial_call="initial_duplicate",
    )
    def choose_use_case(_clicks, nav_use_case):
        """Preselect the chosen Use Case Template and open the dialog.

        A card button click (``n_clicks`` ≥ 1) or the sidebar store wins;
        re-rendered buttons dispatch with 0 and are ignored.
        """
        from dash import ctx as dash_ctx

        triggered = dash_ctx.triggered_id
        if isinstance(triggered, dict):
            if not dash_ctx.triggered[0]["value"]:
                raise PreventUpdate
            return triggered["index"], True
        if nav_use_case:
            return nav_use_case, True
        raise PreventUpdate


# ── Use Case Template of a new scenario (ADR 0038 §5) ─────────────────────────

_NO_USE_CASE_CONFIG = (
    "No Use Case Templates: select a version-2 project config (top right)."
)


def find_use_case(use_case_store: dict | None, use_case_id: str | None) -> dict | None:
    """Return the Use Case Template *use_case_id* of the active config.

    Args:
        use_case_store: Data of ``sa-use-case-config-store`` (None without v2).
        use_case_id: Selected Use Case Template id.

    Returns:
        The Use Case Template as dict, or None if it is not in the config.
    """
    use_cases = (use_case_store or {}).get("use_cases") or []
    return next((u for u in use_cases if u["id"] == use_case_id), None)


def allowed_scenario_types(use_case: dict | None) -> set:
    """Scenario Types the dialog offers for the chosen Use Case Template.

    Args:
        use_case: The chosen Use Case Template, or None.

    Returns:
        The offered Scenario Types; empty without a Use Case Template.
    """
    if use_case is None:
        return set()
    return set(use_case["scenario_types"])


def _register_use_case_select(ctx: Ctx):
    from ofact_ui.modules.scenario_analytics.config_picker import USE_CASE_STORE

    @ctx.app.callback(
        Output("sa-use-case-select", "options"),
        Output("sa-use-case-select", "value"),
        Output("sa-use-case-hint", "children"),
        Input(USE_CASE_STORE, "data"),
        State("sa-use-case-select", "value"),
        prevent_initial_call=False,
    )
    def fill_use_cases(use_case_store, current):
        """List the Use Case Templates of the active config in the dialog."""
        use_cases = (use_case_store or {}).get("use_cases") or []
        if not use_cases:
            return [], None, _NO_USE_CASE_CONFIG
        options = [{"label": u["label"], "value": u["id"]} for u in use_cases]
        ids = [u["id"] for u in use_cases]
        return options, current if current in ids else ids[0], ""


# ── Mode filter — offer only the Scenario Types of the Use Case Template ──────


def _register_mode_filter(ctx: Ctx):
    from ofact_ui.modules.scenario_analytics.config_picker import USE_CASE_STORE

    @ctx.app.callback(
        Output("sa-mode-replay-btn", "style"),
        Output("sa-mode-simulation-btn", "style"),
        Output("sa-mode-plan-validation-btn", "style"),
        Input("sa-use-case-select", "value"),
        Input(USE_CASE_STORE, "data"),
        prevent_initial_call=False,
    )
    def filter_mode_buttons(use_case_id, use_case_store):
        """Show only the Scenario Types of the chosen Use Case Template.

        Without a Use Case Template no type is offered.
        """
        allowed = allowed_scenario_types(find_use_case(use_case_store, use_case_id))
        base = {"cursor": "pointer", "height": "100%"}
        return tuple(
            {**base, "display": "block" if t in allowed else "none"}
            for t in ("replay", "simulation", "plan_validation")
        )


# ── State (create / delete) ───────────────────────────────────────────────────


def _register_scenario_state_callback(ctx: Ctx):
    from ofact_ui.modules.scenario_analytics.config_picker import USE_CASE_STORE

    @ctx.app.callback(
        Output("sa-scenarios-state-store", "data"),
        Output("sa-scenario-type-modal", "is_open", allow_duplicate=True),
        Output(NEW_REQUEST_STORE, "data", allow_duplicate=True),
        Input("sa-mode-simulation-btn", "n_clicks"),
        Input("sa-mode-replay-btn", "n_clicks"),
        Input("sa-mode-plan-validation-btn", "n_clicks"),
        Input("sa-scenario-type-modal-cancel", "n_clicks"),
        # "Delete" of the slot headers, after its confirm dialog (ADR 0052)
        Input("sa-slot1-remove-confirm", "submit_n_clicks"),
        Input("sa-slot2-remove-confirm", "submit_n_clicks"),
        State("sa-scenarios-state-store", "data"),
        State("sa-use-case-select", "value"),
        State(USE_CASE_STORE, "data"),
        # "+ New scenario" of a slot header: its slot and name (ADR 0052)
        State(NEW_REQUEST_STORE, "data"),
        prevent_initial_call=True,
    )
    def update_state(
        sim_n,
        replay_n,
        plan_val_n,
        cancel_n,
        del1_n,
        del2_n,
        state,
        use_case_id,
        use_case_store,
        new_request=None,
        _ctx=ctx,
    ):
        from dash import ctx as dash_ctx

        triggered = dash_ctx.triggered_id
        color_pool = (_ctx.config.get("scenarios") or {}).get("color_pool", ["#0d6efd"])

        s = dict(state or {"created": {}, "slot1": None, "slot2": None, "next_id": 1})
        created = dict(s.get("created", {}))

        _MODE_MAP = {
            "sa-mode-replay-btn": "replay",
            "sa-mode-plan-validation-btn": "plan_validation",
            "sa-mode-simulation-btn": "simulation",
        }

        if triggered in _MODE_MAP:
            mode = _MODE_MAP[triggered]
            # A column is bound to a Use Case Template offering this type
            use_case = find_use_case(use_case_store, use_case_id)
            if use_case is None or mode not in use_case["scenario_types"]:
                raise PreventUpdate
            next_id = s.get("next_id", len(created) + 1)
            if next_id > MAX_SCENARIOS:
                _ctx.logger.warning(f"⚠️ Scenario limit ({MAX_SCENARIOS}) reached")
                return no_update, False, None

            request = new_request or {}
            s, new_prefix = add_column(
                s,
                mode,
                use_case,
                color_pool,
                label=request.get("label") if mode == "simulation" else None,
                slot=request.get("slot"),
            )
            _ctx.logger.info(
                f"➕ Created {new_prefix} ({mode}) — {len(s['created'])}/{MAX_SCENARIOS}"
            )
            return s, False, None

        if triggered == "sa-scenario-type-modal-cancel":
            return no_update, False, None

        if triggered in ("sa-slot1-remove-confirm", "sa-slot2-remove-confirm"):
            slot = "slot1" if triggered == "sa-slot1-remove-confirm" else "slot2"
            to_del = s.get(slot)
            if not to_del or to_del not in created:
                return no_update, no_update, no_update
            del created[to_del]
            s["created"] = created
            remaining = list(created.keys())
            if s.get("slot1") == to_del:
                s["slot1"] = remaining[0] if remaining else None
            if s.get("slot2") == to_del:
                s["slot2"] = None
            if s.get("slot2") and s["slot2"] == s.get("slot1"):
                s["slot2"] = None
            _ctx.logger.info(f"🗑️ Deleted {to_del} — {len(created)} remaining")
            return s, no_update, no_update

        return no_update, no_update, no_update


# ── Slot header (ADR 0052) ────────────────────────────────────────────────────

# value of the slot-2 dropdown entry that empties slot 2
HIDE_SLOT2 = "__hide__"


def _register_slot_change_callback(ctx: Ctx):
    for number in (1, 2):
        _register_slot_header(ctx, number)


def column_of_file(created: dict, mode: str, name: str) -> str | None:
    """The open column that stands for a saved scenario file or model, if any."""
    from ofact_ui.modules.scenario_management.slot_header import column_file

    return next(
        (
            prefix
            for prefix, info in created.items()
            if info.get("mode", "simulation") == mode and column_file(info) == name
        ),
        None,
    )


def use_case_for(
    state: dict, slot: str, mode: str, use_case_store: dict | None, use_case_id
) -> dict | None:
    """The Use Case Template a column opened in *slot* is bound to.

    The template of the column shown in the slot if it offers *mode*, else the
    chosen template of the dialog, else the first template offering *mode*.
    """
    candidates = [
        ((state.get("created") or {}).get(state.get(slot) or "") or {}).get("use_case"),
        use_case_id,
    ]
    for candidate in candidates:
        use_case = find_use_case(use_case_store, candidate)
        if use_case is not None and mode in use_case.get("scenario_types", ()):
            return use_case
    return next(
        (
            u
            for u in (use_case_store or {}).get("use_cases") or []
            if mode in u.get("scenario_types", ())
        ),
        None,
    )


def show_in_slot(state: dict, slot: str, prefix: str | None) -> dict:
    """Return the state with *prefix* in *slot*; a column shown twice swaps slots."""
    new_state = dict(state)
    other = "slot2" if slot == "slot1" else "slot1"
    if prefix is not None and new_state.get(other) == prefix:
        new_state[other] = new_state.get(slot)
    new_state[slot] = prefix
    if new_state.get("slot2") and new_state["slot2"] == new_state.get("slot1"):
        new_state["slot2"] = None
    return new_state


def _register_slot_header(ctx: Ctx, number: int):
    from ofact_ui.modules.scenario_analytics.config_picker import USE_CASE_STORE
    from ofact_ui.modules.scenario_management.slot_header import (
        FILE,
        NEW,
        OPEN,
        parse_value,
    )

    sid, slot = f"sa-slot{number}", f"slot{number}"

    def _invalid(name: str) -> str | None:
        """Message for a name that is no file name, else None."""
        if name and Path(name).name != name:  # no path parts, no ".."
            return f"Choose a valid scenario name — {name!r} is no file name."
        return None

    @ctx.app.callback(
        Output("sa-scenarios-state-store", "data", allow_duplicate=True),
        Output(f"{sid}-new-panel", "style", allow_duplicate=True),
        Output(f"{sid}-new-name", "value", allow_duplicate=True),
        Output(f"{sid}-duplicate-panel", "style", allow_duplicate=True),
        Output(f"{sid}-slot-msg", "children", allow_duplicate=True),
        Input(f"{sid}-scenario", "value"),
        State("sa-scenarios-state-store", "data"),
        State(USE_CASE_STORE, "data"),
        State("sa-use-case-select", "value"),
        prevent_initial_call=True,
    )
    def choose(value, state, use_case_store, use_case_id, _ctx=ctx):
        """Show an open column, open a saved scenario / model, or start a new one."""
        if not state:
            raise PreventUpdate
        created = state.get("created") or {}
        closed = (_PANEL_HIDDEN, no_update, _PANEL_HIDDEN, "")
        if value == HIDE_SLOT2 and slot == "slot2":
            if state.get("slot2") is None:
                raise PreventUpdate
            return (show_in_slot(state, slot, None), *closed)
        kind, mode, name = parse_value(value)
        if kind == OPEN:
            if name not in created or state.get(slot) == name:
                raise PreventUpdate
            return (show_in_slot(state, slot, name), *closed)
        if kind == NEW:
            # its own name field; "Create" starts the type choice for this slot
            return (
                no_update,
                _PANEL_SHOWN,
                free_scenario_label(created),
                _PANEL_HIDDEN,
                "",
            )
        if kind != FILE:
            raise PreventUpdate
        opened = column_of_file(created, mode, name)
        if opened is not None:
            return (show_in_slot(state, slot, opened), *closed)
        if state.get("next_id", 1) > MAX_SCENARIOS:
            return (
                no_update,
                no_update,
                no_update,
                no_update,
                f"The page holds at most {MAX_SCENARIOS} scenarios — delete one.",
            )
        use_case = use_case_for(state, slot, mode, use_case_store, use_case_id)
        if use_case is None:
            return (
                no_update,
                no_update,
                no_update,
                no_update,
                "No Use Case Template of this project offers this Scenario Type.",
            )
        color_pool = (_ctx.config.get("scenarios") or {}).get("color_pool", ["#0d6efd"])
        new_state, prefix = add_column(
            state,
            mode,
            use_case,
            color_pool,
            label=Path(name).stem,
            slot=slot,
            file=name,
        )
        # the column fills itself once its dropdown options are loaded
        if mode == "simulation":
            _PENDING_PICKS[prefix] = name
        else:
            _PENDING_MODELS[prefix] = name
        _ctx.logger.info(f"📂 [{prefix}] Opening {name} ({mode}) in {slot}")
        return (new_state, *closed)

    @ctx.app.callback(
        Output(f"{sid}-duplicate-panel", "style", allow_duplicate=True),
        Output(f"{sid}-duplicate-name", "value", allow_duplicate=True),
        Output(f"{sid}-new-panel", "style", allow_duplicate=True),
        Output(f"{sid}-slot-msg", "children", allow_duplicate=True),
        Input(f"{sid}-duplicate-btn", "n_clicks"),
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def open_duplicate(n_clicks, state):
        """Open the name field of the copy with its proposed name."""
        if not n_clicks:
            raise PreventUpdate
        shown = (state or {}).get(slot)
        info = ((state or {}).get("created") or {}).get(shown or "") or {}
        if not shown or info.get("mode", "simulation") != "simulation":
            return (
                _PANEL_HIDDEN,
                no_update,
                _PANEL_HIDDEN,
                "Only simulation scenarios are copied.",
            )
        if (state or {}).get("next_id", 1) > MAX_SCENARIOS:
            return (
                _PANEL_HIDDEN,
                no_update,
                _PANEL_HIDDEN,
                f"The page holds at most {MAX_SCENARIOS} scenarios — delete one.",
            )
        return _PANEL_SHOWN, copy_label(info.get("label", shown)), _PANEL_HIDDEN, ""

    @ctx.app.callback(
        Output({"type": DUP_REQUEST, "index": ALL}, "data", allow_duplicate=True),
        Output(f"{sid}-duplicate-panel", "style", allow_duplicate=True),
        Output(f"{sid}-slot-msg", "children", allow_duplicate=True),
        Input(f"{sid}-duplicate-create", "n_clicks"),
        State(f"{sid}-duplicate-name", "value"),
        State("sa-scenarios-state-store", "data"),
        State({"type": DUP_REQUEST, "index": ALL}, "id"),
        prevent_initial_call=True,
    )
    def create_copy(n_clicks, name, state, request_ids):
        """ "Create copy": the shown column is copied under the name."""
        shown = (state or {}).get(slot)
        if not n_clicks or not shown:
            raise PreventUpdate
        name = (name or "").strip()
        message = _invalid(name)
        if message:
            return [no_update] * len(request_ids or []), no_update, message
        request = {"prefix": shown, "name": name, "slot": slot, "n": n_clicks}
        return copy_request_outputs(request_ids, request), _PANEL_HIDDEN, ""

    @ctx.app.callback(
        Output(f"{sid}-rename-panel", "style", allow_duplicate=True),
        Output(f"{sid}-rename-name", "value", allow_duplicate=True),
        Output(f"{sid}-duplicate-panel", "style", allow_duplicate=True),
        Output(f"{sid}-new-panel", "style", allow_duplicate=True),
        Output(f"{sid}-slot-msg", "children", allow_duplicate=True),
        Input(f"{sid}-rename-btn", "n_clicks"),
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def open_rename(n_clicks, state):
        """Open the name field of the shown scenario with its current name."""
        shown = (state or {}).get(slot)
        if not n_clicks or not shown:
            raise PreventUpdate
        info = ((state or {}).get("created") or {}).get(shown) or {}
        return _PANEL_SHOWN, info.get("label", ""), _PANEL_HIDDEN, _PANEL_HIDDEN, ""

    @ctx.app.callback(
        Output(f"{sid}-rename-panel", "style", allow_duplicate=True),
        Input(f"{sid}-scenario", "value"),
        Input(f"{sid}-duplicate-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def close_rename(_value, _n_clicks):
        """Another scenario or "Duplicate" closes the rename field."""
        return _PANEL_HIDDEN

    @ctx.app.callback(
        Output("sa-scenarios-state-store", "data", allow_duplicate=True),
        Output(f"{sid}-rename-panel", "style", allow_duplicate=True),
        Output(f"{sid}-slot-msg", "children", allow_duplicate=True),
        Input(f"{sid}-rename-create", "n_clicks"),
        State(f"{sid}-rename-name", "value"),
        State("sa-scenarios-state-store", "data"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=True,
    )
    def rename(n_clicks, name, state, settings_state, _ctx=ctx):
        """ "Rename": the shown scenario and its saved file get the new name."""
        from ofact_ui.modules.scenario_management.slot_header import rename_column

        shown = (state or {}).get(slot)
        if not n_clicks or not shown:
            raise PreventUpdate
        scenario_path = get_scenario_path(_ctx.projects_base, settings_state)
        scenarios_dir = (
            scenario_path / "models" / "scenarios" if scenario_path else None
        )
        try:
            new_state, message = rename_column(state, shown, name, scenarios_dir)
        except OSError as error:
            return no_update, no_update, f"The scenario file was not renamed: {error}"
        if new_state is None:
            return no_update, (no_update if message else _PANEL_HIDDEN), message
        _ctx.logger.info(f"✏️ [{shown}] Renamed to {name!r}")
        return new_state, _PANEL_HIDDEN, ""

    @ctx.app.callback(
        Output(NEW_REQUEST_STORE, "data", allow_duplicate=True),
        Output("sa-scenario-type-modal", "is_open", allow_duplicate=True),
        Output(f"{sid}-new-panel", "style", allow_duplicate=True),
        Output(f"{sid}-slot-msg", "children", allow_duplicate=True),
        Input(f"{sid}-new-create", "n_clicks"),
        State(f"{sid}-new-name", "value"),
        prevent_initial_call=True,
    )
    def create_new(n_clicks, name):
        """ "Create" of a new scenario: the type choice creates it in this slot."""
        if not n_clicks:
            raise PreventUpdate
        name = (name or "").strip()
        message = _invalid(name)
        if message:
            return no_update, no_update, no_update, message
        return {"slot": slot, "label": name}, True, _PANEL_HIDDEN, ""


# ── UI callback ───────────────────────────────────────────────────────────────


def _build_slot_header(
    scenario: str,
    col_width: str,
    created: dict,
    show: bool = True,
) -> tuple:
    """Pure helper — extracted from the callback to keep update_ui flat."""
    if not show or not scenario:
        return col_width, {"display": "none"}
    info = created.get(scenario, {})
    color = info.get("color", "#6c757d")
    bg = info.get("color_bg", hex_to_rgba(color, 0.08))
    border = info.get("color_border", hex_to_rgba(color, 0.18))
    return col_width, {
        "backgroundColor": bg,
        "borderTop": f"1px solid {border}",
        "borderRight": f"1px solid {border}",
        "borderBottom": f"1px solid {border}",
        "borderLeft": f"4px solid {color}",
        "borderRadius": "6px",
        "padding": "10px 14px",
        "boxShadow": "0 1px 4px rgba(0,0,0,0.06)",
    }


def _register_scenario_ui_callback(ctx: Ctx):
    from ofact_ui.modules.scenario_analytics.layouts.builder import (
        scenario_pills_row_style,
    )
    from ofact_ui.modules.shared.state.store import STORE_DIRTY

    prefixes = ctx.prefixes

    @ctx.app.callback(
        [Output(f"{p}-col", "className") for p in prefixes]
        + [Output(f"{p}-col", "style") for p in prefixes]
        + [Output(f"{p}-scenario-pill", "style") for p in prefixes]
        + [Output(f"{p}-pill-badge", "style") for p in prefixes]
        + [Output(f"{p}-pill-label", "children") for p in prefixes]
        + [
            Output("sa-slot1-header", "className"),
            Output("sa-slot1-header", "style"),
            Output("sa-slot2-header", "className"),
            Output("sa-slot2-header", "style"),
            Output("sa-slot1-remove-btn", "style"),
            Output("sa-slot2-remove-btn", "style"),
            Output("sa-slot1-scenario", "options"),
            Output("sa-slot1-scenario", "value"),
            Output("sa-slot2-scenario", "options"),
            Output("sa-slot2-scenario", "value"),
            Output("sa-add-scenario-btn", "disabled"),
            Output("sa-scenario-empty-hint", "children"),
            Output("sa-scenario-pills-row", "style"),
        ],
        Input("sa-scenarios-state-store", "data"),
        Input("sa-settings-state-store", "data"),
        # "●" of unsaved columns; a save also lists its new file (ADR 0052)
        Input(STORE_DIRTY, "data"),
        prevent_initial_call=True,
    )
    def update_ui(state, settings_state, dirty=None):
        if not state:
            raise PreventUpdate

        created = state.get("created", {})
        slot1 = state.get("slot1")
        slot2 = state.get("slot2")
        both = bool(slot1 and slot2 and slot1 != slot2)
        next_id = state.get("next_id", 1)
        can_del = len(created) >= 1
        has_project = bool((settings_state or {}).get("path_segments"))

        from ofact_ui.modules.scenario_management.slot_header import (
            open_value,
            saved_files,
            slot_options,
        )

        slot_opts = slot_options(
            created,
            dirty,
            saved_files(get_scenario_path(ctx.projects_base, settings_state)),
        )
        slot1_val = open_value(slot1) if slot1 else None
        slot2_opts = [{"label": "— Hide slot 2 —", "value": HIDE_SLOT2}] + slot_opts
        slot2_val = open_value(slot2) if slot2 else HIDE_SLOT2

        classnames, col_styles = [], []
        pill_styles, pill_badge_stys, pill_labels = [], [], []

        for p in prefixes:
            info = created.get(p, {})
            in_cr = p in created
            in_slot1 = p == slot1
            in_slot2 = p == slot2 and slot2 is not None
            visible = in_slot1 or in_slot2
            is_replay = info.get("mode") == "replay"
            is_plan_val = info.get("mode") == "plan_validation"

            if in_cr:
                pill_styles.append({"display": "inline-flex", "alignItems": "center"})
                badge = {
                    "display": "inline-flex",
                    "alignItems": "center",
                    "backgroundColor": info.get("color", "#6c757d"),
                    "color": "white",
                    "borderRadius": "6px",
                    "padding": "5px 10px",
                    "fontSize": "12px",
                    "fontWeight": "500",
                }
                if is_replay:
                    badge["outline"] = "2px solid #6f42c1"
                    badge["outlineOffset"] = "-2px"
                elif is_plan_val:
                    badge["outline"] = "2px solid #198754"
                    badge["outlineOffset"] = "-2px"
                pill_badge_stys.append(badge)
                pill_labels.append(
                    [
                        html.I(
                            className=(
                                "fas fa-history me-1"
                                if is_replay
                                else "fas fa-clipboard-check me-1"
                                if is_plan_val
                                else "fas fa-clock me-1"
                            ),
                            style={"fontSize": "9px"},
                        ),
                        html.Span(f" {info.get('label', p)}"),
                    ]
                )
            else:
                pill_styles.append({"display": "none"})
                pill_badge_stys.append({})
                pill_labels.append("")

            if not visible:
                classnames.append("col-12 px-2")
                col_styles.append({"display": "none"})
            elif both:
                classnames.append("col-6 px-2")
                col_styles.append({"order": 1 if in_slot1 else 2})
            else:
                classnames.append("col-12 px-2")
                col_styles.append({})

        s1_cls, s1_sty = _build_slot_header(
            slot1, "col-6 px-2" if both else "col-12 px-2", created, show=True
        )
        s2_cls, s2_sty = _build_slot_header(
            slot2, "col-6 px-2", created, show=both and bool(slot2)
        )

        del_vis = {"flexShrink": "0"}
        del_hide = {"display": "none"}

        if created or has_project:
            hint = ""
        else:
            hint = dbc.Alert(
                [
                    html.I(className="fas fa-folder-open me-2"),
                    html.Strong("Select a project first. "),
                    html.Span(
                        "The scenario setup appears once a project is active.",
                        className="small",
                    ),
                ],
                color="light",
                className="py-2 border text-center",
            )

        return (
            *classnames,
            *col_styles,
            *pill_styles,
            *pill_badge_stys,
            *pill_labels,
            s1_cls,
            s1_sty,
            s2_cls,
            s2_sty,
            del_vis if can_del else del_hide,
            del_vis if (can_del and both) else del_hide,
            slot_opts,
            slot1_val,
            slot2_opts,
            slot2_val,
            (next_id > MAX_SCENARIOS) or not has_project,
            hint,
            scenario_pills_row_style(
                any(style.get("display") != "none" for style in pill_styles)
            ),
        )


# ── "Duplicate Scenario" dialog of the page header (T-0286) ───────────────────


def copy_target(state: dict, source_prefix: str | None) -> str:
    """The slot a copy opens in: the other slot than its original."""
    if source_prefix is not None and state.get("slot2") == source_prefix:
        return "slot1"
    return "slot2"


def _register_duplicate_dialog(ctx: Ctx):
    from ofact_ui.modules.scenario_analytics.config_picker import USE_CASE_STORE
    from ofact_ui.modules.scenario_management.slot_header import (
        FILE,
        OPEN,
        copy_name,
        copy_source_options,
        open_value,
        parse_value,
        saved_files,
    )
    from ofact_ui.modules.shared.state.store import STORE_DIRTY

    @ctx.app.callback(
        Output("sa-duplicate-scenario-modal", "is_open"),
        Output("sa-duplicate-source", "options"),
        Output("sa-duplicate-source", "value"),
        Output("sa-duplicate-modal-msg", "children"),
        Input("sa-duplicate-scenario-btn", "n_clicks"),
        Input("sa-duplicate-modal-cancel", "n_clicks"),
        State("sa-scenarios-state-store", "data"),
        State("sa-settings-state-store", "data"),
        State(STORE_DIRTY, "data"),
        prevent_initial_call=True,
    )
    def open_dialog(open_n, cancel_n, state, settings_state, dirty):
        """Open with every simulation scenario; the shown one is preselected."""
        from dash import ctx as dash_ctx

        if dash_ctx.triggered_id == "sa-duplicate-modal-cancel":
            return False, no_update, no_update, ""
        if not open_n:
            raise PreventUpdate
        created = (state or {}).get("created") or {}
        options = copy_source_options(
            created,
            dirty,
            saved_files(get_scenario_path(ctx.projects_base, settings_state)),
        )
        choosable = [o["value"] for o in options if not o.get("disabled")]
        shown = (state or {}).get("slot1")
        preferred = open_value(shown) if shown else None
        value = preferred if preferred in choosable else (choosable or [None])[0]
        return True, options, value, ""

    @ctx.app.callback(
        Output("sa-duplicate-modal-name", "value"),
        Input("sa-duplicate-source", "value"),
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def propose_name(value, state):
        """The proposed name of the copy follows the chosen scenario."""
        name = copy_name(value, (state or {}).get("created") or {})
        if name is None:
            raise PreventUpdate
        return copy_label(name)

    @ctx.app.callback(
        Output("sa-scenarios-state-store", "data", allow_duplicate=True),
        Output({"type": DUP_REQUEST, "index": ALL}, "data", allow_duplicate=True),
        Output("sa-duplicate-scenario-modal", "is_open", allow_duplicate=True),
        Output("sa-duplicate-modal-msg", "children", allow_duplicate=True),
        Input("sa-duplicate-modal-create", "n_clicks"),
        State("sa-duplicate-source", "value"),
        State("sa-duplicate-modal-name", "value"),
        State("sa-scenarios-state-store", "data"),
        State(USE_CASE_STORE, "data"),
        State("sa-use-case-select", "value"),
        State({"type": DUP_REQUEST, "index": ALL}, "id"),
        prevent_initial_call=True,
    )
    def create(
        n_clicks, value, name, state, use_case_store, use_case_id, request_ids, _ctx=ctx
    ):
        """Copy the chosen scenario under the name, next to its original."""
        if not n_clicks or not state:
            raise PreventUpdate
        untouched = [no_update] * len(request_ids or [])

        def refuse(message):
            return no_update, untouched, no_update, message

        kind, _, source = parse_value(value)
        if kind not in (OPEN, FILE):
            return refuse("Select a scenario to copy.")
        name = (name or "").strip()
        if not name or Path(name).name != name:  # no path parts, no ".."
            return refuse(f"Choose a valid scenario name — {name!r} is no file name.")
        if state.get("next_id", 1) > MAX_SCENARIOS:
            return refuse(
                f"The page holds at most {MAX_SCENARIOS} scenarios — delete one."
            )
        if kind == OPEN:
            target = copy_target(state, source)
            request = {"prefix": source, "name": name, "target": target, "n": n_clicks}
            return no_update, copy_request_outputs(request_ids, request), False, ""
        # a saved file: a new, unsaved column filled from it under the new name
        target = copy_target(state, None)
        use_case = use_case_for(
            state, target, "simulation", use_case_store, use_case_id
        )
        if use_case is None:
            return refuse("No Use Case Template of this project offers simulation.")
        color_pool = (_ctx.config.get("scenarios") or {}).get("color_pool", ["#0d6efd"])
        new_state, prefix = add_column(
            state, "simulation", use_case, color_pool, label=name, slot=target
        )
        _PENDING_PICKS[prefix] = source
        _ctx.logger.info(f"📑 [{prefix}] Copy of {source} as {name!r} in {target}")
        return new_state, untouched, False, ""


# ── Model changes at the info icon before "Save scenario" (T-0287) ────────────


def changes_tooltip(lines: list[str]) -> object:
    """The tooltip content: the number of changes, then one line per change."""
    if not lines:
        return "No model changes"
    title = f"{len(lines)} model change{'s' if len(lines) != 1 else ''}"
    return [
        html.Strong(title),
        html.Ul([html.Li(line) for line in lines], className="mb-0 ps-3 text-start"),
    ]


def _register_changes_info(ctx: Ctx):
    for prefix in ctx.prefixes:

        @ctx.app.callback(
            Output(f"{prefix}-changes-list", "children"),
            # only inputs inside the column: the callbacks of other columns
            # stay untouched (T-0286); the card messages follow each applied edit
            Input(f"{prefix}-col", "children"),
            Input(f"{prefix}-fail-enabled", "value"),
            Input(f"{prefix}-fail-seed", "value"),
            Input(f"{prefix}-dup-msg", "children"),
            Input(f"{prefix}-fail-msg", "children"),
            Input(f"{prefix}-proc-msg", "children"),
            Input(f"{prefix}-reset-orders-msg", "children"),
            Input({"type": "sc-field", "path": ALL, "pfx": f"{prefix}-ctl"}, "value"),
            Input(f"{prefix}-ctl-sc-store-baseline", "data"),
            Input(f"{prefix}-schedule-dropdown", "value"),
            State({"type": "sc-field", "path": ALL, "pfx": f"{prefix}-ctl"}, "id"),
            prevent_initial_call=True,
        )
        def update_changes(
            col_children,
            fail_enabled,
            fail_seed,
            _dup_msg,
            _fail_msg,
            _proc_msg,
            _reset_msg,
            field_values,
            baseline,
            availability_plan,
            field_ids,
            _pfx=prefix,
        ):
            """The column's model changes, as a run would record them (ADR 0050)."""
            if not col_children:
                raise PreventUpdate
            from ofact_ui.modules.scenario_analytics import column_changes

            failures = {
                "enabled": "on" in (fail_enabled or []),
                "seed": int(fail_seed or 0),
            }
            return changes_tooltip(
                column_changes.change_lines(
                    _pfx,
                    failures,
                    baseline,
                    field_ids or [],
                    field_values or [],
                    availability_plan,
                )
            )


# ── Reset orders as a State Model adaption (T-0289) ───────────────────────────

RESET_ORDERS_CHANGE = "Orders reset for a fresh start"


def reset_column_orders(prefix: str) -> tuple[str, bool]:
    """Reset the Orders of the column model once and record it (T-0289).

    Resetting the Orders changes the State Model (their executed past is
    removed), so it is a model change of the column like a failure model: it
    shows in the change list and is saved in the model variant.

    Args:
        prefix: Column prefix.

    Returns:
        ``(message, changed)``; ``changed`` is False when no model is loaded or
        the Orders are reset already.
    """
    from ofact.twin.agent_control_v2.utils.order_reset import (
        reset_orders_for_release,
    )
    from ofact_ui.modules.scenario_analytics import column_changes
    from ofact_ui.modules.scenario_analytics.layouts.resource_duplication import (
        column_model,
        mark_adapted,
    )

    state_model = column_model(prefix)
    if state_model is None:
        return "Select a State Model first.", False
    if RESET_ORDERS_CHANGE in column_changes.entries(prefix):
        return "The Orders of this column start fresh.", False
    count = reset_orders_for_release(state_model)
    mark_adapted(prefix)
    column_changes.add(prefix, RESET_ORDERS_CHANGE)
    return f"{count} Orders start fresh.", True


def _register_reset_orders(ctx: Ctx):
    from ofact_ui.modules.shared import unsaved
    from ofact_ui.modules.shared.state.store import STORE_DIRTY

    for prefix in ctx.prefixes:

        @ctx.app.callback(
            Output(f"{prefix}-reset-orders-msg", "children"),
            Output(STORE_DIRTY, "data", allow_duplicate=True),
            Input(f"{prefix}-reset-orders", "value"),
            State(STORE_DIRTY, "data"),
            prevent_initial_call=True,
        )
        def apply_reset(value, dirty, _pfx=prefix):
            """Checking "Reset orders" resets the Orders of the column model."""
            from ofact_ui.modules.scenario_analytics import column_changes

            if "reset" not in (value or []):
                if RESET_ORDERS_CHANGE in column_changes.entries(_pfx):
                    # the reset changed the model; reopening the scenario undoes it
                    return "The reset stays until the scenario is reopened.", no_update
                raise PreventUpdate
            message, changed = reset_column_orders(_pfx)
            if not changed:
                return message, no_update
            return message, unsaved.mark_dirty(dirty, f"{_pfx}-sc-save")


# ── Summary line (ADR 0052 §6, T-0285) ────────────────────────────────────────


def _register_summary(ctx: Ctx):
    from ofact_ui.modules.shared.state.store import STORE_DIRTY

    for prefix in ctx.prefixes:

        @ctx.app.callback(
            Output(f"{prefix}-summary", "children"),
            Input("sa-scenarios-state-store", "data"),
            # a save, a field edit or a model card edit changes the dirty store
            Input(STORE_DIRTY, "data"),
            # the freshly rendered column shows its line at once
            Input(f"{prefix}-col", "children"),
            State("sa-settings-state-store", "data"),
            prevent_initial_call=True,
        )
        def update_summary(state, dirty, col_children, settings_state, _pfx=prefix):
            """Mode, name, saved state and model changes of the column."""
            info = ((state or {}).get("created") or {}).get(_pfx)
            if not info or not col_children:
                raise PreventUpdate
            from ofact_ui.modules.scenario_analytics import column_changes
            from ofact_ui.modules.scenario_management.slot_header import (
                saved_files,
                summary_children,
            )

            files = saved_files(get_scenario_path(ctx.projects_base, settings_state))
            mode = info.get("mode", "simulation")
            return summary_children(
                _pfx,
                info,
                dirty,
                files.get(mode, ()),
                column_changes.entries(_pfx),
            )


# ── Pill status ───────────────────────────────────────────────────────────────


def _register_pill_status_callbacks(ctx: Ctx):
    for p in ctx.prefixes:

        @ctx.app.callback(
            Output(f"{p}-pill-status", "children"),
            Input(f"{p}-simulation-results-store", "data"),
            Input(f"{p}-simulation-running-store", "data"),
            prevent_initial_call=True,
        )
        def update_status(results, running):
            if running:
                return " 🔄"
            if results:
                return " ✅"
            return ""


# ── Delete cleanup ────────────────────────────────────────────────────────────


def _register_delete_cleanup(ctx: Ctx):
    for p in ctx.prefixes:

        @ctx.app.callback(
            Output(f"{p}-simulation-results-store", "data", allow_duplicate=True),
            Output(f"{p}-schedule-data-store", "data", allow_duplicate=True),
            Output(f"{p}-simulation-running-store", "data", allow_duplicate=True),
            Input("sa-scenarios-state-store", "data"),
            prevent_initial_call=True,
        )
        def cleanup(state, _p=p, _ctx=ctx):
            if not state:
                raise PreventUpdate
            if _p in state.get("created", {}):
                raise PreventUpdate
            drop_replay(_p)  # free the scenario's Replay
            PHYSICAL_RESOURCES.pop(_p, None)
            STATE_MODELS.pop(_p, None)
            _ctx.logger.debug(f"🗑️ Cleared stores for deleted scenario: {_p}")
            return None, None, False


# ── Mode layout (per prefix) ──────────────────────────────────────────────────


def _register_scenario_mode_layout(ctx: Ctx):
    per_scenario = sorted(
        [s for s in ctx.config.get("sections", []) if s.get("per_scenario", False)],
        key=lambda x: x.get("order", 999),
    )

    for prefix in ctx.prefixes:

        @ctx.app.callback(
            Output(f"{prefix}-col", "children"),
            Input("sa-scenarios-state-store", "data"),
            State(f"{prefix}-col", "children"),
            prevent_initial_call=True,
        )
        def update_mode_layout(state, col_children, _pfx=prefix):
            info = (state or {}).get("created", {}).get(_pfx)
            if not info or col_children:
                raise PreventUpdate

            from ofact_ui.modules.scenario_analytics.layouts.builder import (
                LayoutBuilder,
            )

            mode = info.get("mode", "simulation")
            return LayoutBuilder(
                ctx.config, None, standalone=ctx.standalone
            )._build_scenario_column(_pfx, per_scenario, mode, info.get("layout"))


# ── Scenario pre-fill (per prefix, T-0249; user, 2026-11-28: in-column) ──────


_PREFILL_FIELDS = (
    ("factory-file", "factory_file"),
    ("agents-file", "agents_file"),
    ("order-source", "order_source"),
    ("start-datetime", "start_datetime"),
    ("stop-criterion", "stop_criterion"),
    ("time-limit", "time_limit"),
    ("time-limit-unit", "time_limit_unit"),
    ("order-amount", "order_count"),
)

# Fields an opened scenario sets: the pre-fill fields and the failures
# switch, which decides engine.failures of run and save (T-0290)
_OPEN_FIELDS = tuple(field for field, _ in _PREFILL_FIELDS) + (
    "fail-enabled",
    "fail-seed",
    # the Availability Plan reference of the scenario (ADR 0053)
    "schedule-dropdown",
)

_PANEL_SHOWN = {"display": "flex", "alignItems": "center", "gap": "6px"}
_PANEL_HIDDEN = {"display": "none"}


# ── Duplicate a column (T-0271) ─────────────────────────────────────────────


# Suffix of the proposed name of a duplicated column
COPY_SUFFIX = " (copy)"

# Column fields a duplicate takes over: the pre-fill fields, the order
# options and the failures switch (the agent panel and the column model are
# copied server-side)
COPY_FIELDS = tuple(field for field, _ in _PREFILL_FIELDS) + (
    "schedule-dropdown",
    "reset-orders",
    "avisierungen-dropdown",
    "fail-enabled",
    "fail-seed",
)

# column prefix → order source whose next selection keeps the Order Count:
# filling a column (scenario pick, copy) is no source switch of the user
_KEEP_ORDER_AMOUNT: dict[str, str] = {}


def copy_in_progress(source: str) -> bool:
    """Whether a copy of *source* is created but not yet filled (T-0282).

    A second click meanwhile would make a second copy from the same, not
    yet updated column state.

    Args:
        source: Prefix of the original column.

    Returns:
        True while a pending copy names *source* as its original.
    """
    return any(
        (pending or {}).get("source") == source for pending in _PENDING_COPIES.values()
    )


def keep_order_amount(prefix: str, source: object) -> None:
    """Let the next selection of *source* keep the column's Order Count (T-0280).

    Args:
        prefix: Column prefix.
        source: The order source the column is filled with.
    """
    if source:
        _KEEP_ORDER_AMOUNT[prefix] = str(source)


def order_amount_kept(prefix: str, source: object) -> bool:
    """Whether this selection of *source* fills the column (keep the count).

    Args:
        prefix: Column prefix.
        source: The order source just selected.

    Returns:
        True once after ``keep_order_amount`` with the same source.
    """
    return bool(source) and _KEEP_ORDER_AMOUNT.pop(prefix, None) == str(source)


def copy_label(label: str) -> str:
    """Return the proposed name of a duplicated column.

    Args:
        label: Name of the original column.

    Returns:
        ``"<label> (copy)"``.
    """
    return f"{label}{COPY_SUFFIX}"


# "+ New scenario" of a slot header: {"slot": "slot1" | "slot2", "label": name}
NEW_REQUEST_STORE = "sa-slot-new-request"
# "Create copy" request, one store per column: {"type": DUP_REQUEST, "index": prefix}
# with data {"prefix", "name", "target", "n"} (ADR 0052, T-0286). A store per
# column fires only that column's copy callback; one shared store fired all 15,
# whose absent column components made the renderer drop the dispatch.
DUP_REQUEST = "sa-dup-request"


def copy_request_outputs(ids: list, request: dict) -> list:
    """The values of all column copy stores: *request* for its column only."""
    return [
        request if (i or {}).get("index") == request["prefix"] else no_update
        for i in ids or []
    ]


# message line of the slot bar (copy refused, file not found, ...)
SLOT_MESSAGE = "sa-slot-msg"


def add_column(
    state: dict,
    mode: str,
    use_case: dict,
    color_pool: list[str],
    *,
    label: str | None = None,
    slot: str | None = None,
    file: str | None = None,
) -> tuple[dict, str]:
    """Return the scenario state with one new column (ADR 0038, ADR 0052).

    Args:
        state: Content of ``sa-scenarios-state-store``.
        mode: Scenario Type of the column.
        use_case: The Use Case Template the column is bound to.
        color_pool: Colours of the project config.
        label: Name of the column; default: a free ``new_scenario`` name for a
            simulation column (its file name), a time stamp otherwise.
        slot: ``"slot1"`` / ``"slot2"``: show the column there; default: the
            first free slot (else it stays hidden).
        file: The saved scenario file or model the column stands for.

    Returns:
        ``(new_state, new_prefix)``; ``state`` itself is not changed.
    """
    new_state = dict(state or {"created": {}, "slot1": None, "slot2": None})
    created = dict(new_state.get("created", {}))
    next_id = new_state.get("next_id", len(created) + 1)
    new_prefix = f"sa-s{next_id}"
    color = pick_color(color_pool, [i["color"] for i in created.values()])
    if not label:
        # a simulation column's label is the file name "Save scenario"
        # writes (no ":" of a time stamp, T-0280)
        label = (
            free_scenario_label(created)
            if mode == "simulation"
            else datetime.now().strftime("%H:%M:%S")
        )
    created[new_prefix] = {
        "label": label,
        "color": color,
        "color_bg": hex_to_rgba(color, 0.08),
        "color_border": hex_to_rgba(color, 0.18),
        "mode": mode,
        "use_case": use_case["id"],
        # Structure at creation; later template changes only show / hide
        "layout": use_case.get("scenario_creation") or {},
    }
    if file:
        created[new_prefix]["file"] = file
    new_state["created"] = created
    new_state["next_id"] = next_id + 1
    if slot in ("slot1", "slot2"):
        new_state[slot] = new_prefix
    elif not new_state.get("slot1"):
        new_state["slot1"] = new_prefix
    elif not new_state.get("slot2"):
        new_state["slot2"] = new_prefix
    return new_state, new_prefix


def free_scenario_label(created: dict, base: str = "new_scenario") -> str:
    """A column label not used yet: ``new_scenario``, ``new_scenario_2``, ...

    Args:
        created: The created columns (prefix → info with ``label``).
        base: The name to start from.

    Returns:
        The first free label.
    """
    used = {str((info or {}).get("label")) for info in (created or {}).values()}
    if base not in used:
        return base
    number = 2
    while f"{base}_{number}" in used:
        number += 1
    return f"{base}_{number}"


def duplicate_column_state(
    state: dict,
    source: str,
    label: str,
    color_pool: list[str],
    max_scenarios: int = MAX_SCENARIOS,
    target: str | None = None,
) -> tuple[dict, str]:
    """Return the scenario state with a duplicate of a simulation column.

    The copy takes mode, Use Case Template and layout of the original,
    gets the next prefix and a free colour. It replaces the original
    where "Duplicate" was pressed (T-0280/T-0282, user 2026-12-01:
    "Duplicate/copy soll bestehenden Slot ersetzen"): the copy takes its
    slot and the original leaves ``created`` — the copy carries its
    values, panel, model changes and change list. An original shown in
    no slot stays and gives the copy a free slot, else the copy stays
    hidden.

    Args:
        state: Content of ``sa-scenarios-state-store``.
        source: Prefix of the original column (e.g. ``"sa-s1"``).
        label: Name of the copy.
        color_pool: Colours of the project config.
        max_scenarios: Most columns a page holds.
        target: ``"slot1"`` / ``"slot2"``: show the copy there and keep the
            original ("Duplicate Scenario" of the page header, T-0286).

    Returns:
        ``(new_state, new_prefix)``; ``state`` itself is not changed.

    Raises:
        ValueError: the original is unknown or no simulation column, or the
            page holds ``max_scenarios`` columns already.
    """
    created = dict((state or {}).get("created", {}))
    original = created.get(source)
    if original is None:
        raise ValueError(f"Unknown scenario column {source!r}.")
    if original.get("mode", "simulation") != "simulation":
        raise ValueError("Only simulation columns can be duplicated.")
    next_id = (state or {}).get("next_id", len(created) + 1)
    if next_id > max_scenarios:
        raise ValueError(f"The page holds at most {max_scenarios} scenarios.")

    new_prefix = f"sa-s{next_id}"
    color = pick_color(color_pool, [info["color"] for info in created.values()])
    created[new_prefix] = {
        "label": label,
        "color": color,
        "color_bg": hex_to_rgba(color, 0.08),
        "color_border": hex_to_rgba(color, 0.18),
        "mode": original.get("mode", "simulation"),
        "use_case": original.get("use_case"),
        "layout": original.get("layout") or {},
        "copy_of": source,
        "copy_token": f"{source}>{new_prefix}",
    }
    new_state = dict(state or {})
    new_state["created"] = created
    new_state["next_id"] = next_id + 1
    if target in ("slot1", "slot2"):
        new_state[target] = new_prefix
        if new_state.get("slot2") and new_state["slot2"] == new_state.get("slot1"):
            new_state["slot2"] = None
        return new_state, new_prefix
    for slot in ("slot1", "slot2"):
        if new_state.get(slot) == source:
            new_state[slot] = new_prefix
            del created[source]
            return new_state, new_prefix
    if not new_state.get("slot1"):
        new_state["slot1"] = new_prefix
    elif not new_state.get("slot2"):
        new_state["slot2"] = new_prefix
    return new_state, new_prefix


def copied_field_values(values: dict) -> dict:
    """Return the field values a duplicate takes over, keyed by field id.

    Args:
        values: Field id -> current value of the original column.

    Returns:
        The :data:`COPY_FIELDS` the original has a value for.
    """
    return {
        field: values[field]
        for field in COPY_FIELDS
        if field in values and values[field] is not None
    }


def _prefill_values(inp, placed: set | None) -> dict:
    """Column values of a picked Scenario, keyed by the field ids.

    The two Base Models always apply (validation requires them whatever
    the Use Case Template places); a simulation parameter the template
    does not place keeps the column default (ADR 0038: the template
    decides, and ``scenario_yaml_from_creation`` saves the default of an
    unplaced field instead of the column's value). An absent or empty
    value (a reference that did not resolve) keeps the default too —
    fields the user already changed are overwritten only by a value.

    Args:
        inp: The pre-filled :class:`ScenarioCreationInput` of the picked
            Scenario (:func:`prefill_from_scenario_yaml`).
        placed: Element ids the column's Use Case Template places, or
            None for a legacy column without a template.

    Returns:
        Field id -> value, without the fields that keep their defaults.
    """
    values: dict = {}
    for field, key in _PREFILL_FIELDS:
        if (
            field in ("factory-file", "agents-file")
            or placed is None
            or field in placed
        ):
            value = getattr(inp, key)
            if value is not None and value != "":
                values[field] = value
    if inp.availability_plan and (placed is None or "availability-plan" in placed):
        values["schedule-dropdown"] = inp.availability_plan
    if inp.failures_enabled is not None:
        # the failures switch always applies: it decides engine.failures
        values["fail-enabled"] = ["on"] if inp.failures_enabled else []
        values["fail-seed"] = int(inp.failures_seed or 0)
    return values


# column prefix → saved scenario file / stored model to open (ADR 0052)
_PENDING_PICKS: dict[str, str] = {}
_PENDING_MODELS: dict[str, str] = {}


def _register_open_file(ctx: Ctx):
    for prefix in ctx.prefixes:
        _register_single_open_file(ctx, prefix)


def _register_single_open_file(ctx: Ctx, prefix: str):

    @ctx.app.callback(
        # allow_duplicate: the order-amount field has a second writer — the
        # order-source toggle resets it per source (files.py, 2026-11-29)
        *[
            Output(f"{prefix}-{field}", "value", allow_duplicate=True)
            for field in _OPEN_FIELDS
        ],
        Output(f"{prefix}-creation-errors", "children", allow_duplicate=True),
        # the Base Models dropdowns drop a value their options do not hold
        # yet: the scenario is filled once its options are loaded
        Input(f"{prefix}-agents-file", "options"),
        State("sa-settings-state-store", "data"),
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def open_scenario(agent_options, settings_state, state, _pfx=prefix, _ctx=ctx):
        """Fill a column opened from a saved scenario of a slot header (ADR 0052).

        The saved scenario sets the column's base models and simulation
        parameters (the agent panel follows its agents file, T-0278).
        References that did not resolve name themselves in a warning and
        leave their field untouched.
        """
        if not agent_options or _pfx not in _PENDING_PICKS:
            raise PreventUpdate
        scenario_path = get_scenario_path(_ctx.projects_base, settings_state)
        if scenario_path is None:
            raise PreventUpdate
        scenario_file = _PENDING_PICKS.pop(_pfx)

        from ofact_ui.modules.scenario_analytics.utils.templates import (
            placed_elements,
        )

        info = (state or {}).get("created", {}).get(_pfx) or {}
        layout = info.get("layout")
        placed = placed_elements(layout) if layout else None
        inp, missing = prefill_from_scenario_yaml(
            scenario_path / "models" / "scenarios" / scenario_file,
            scenario_path / "models" / "state",
        )
        values = _prefill_values(inp, placed)
        # the panel shows the opened scenario, not the bare agent model
        _PANEL_FROM_SCENARIO[_pfx] = (inp.agents_file, scenario_file)
        # the filled order source must not reset the filled Order Count
        keep_order_amount(_pfx, values.get("order-source"))
        outs = tuple(values.get(field, no_update) for field in _OPEN_FIELDS)
        if not missing:
            _ctx.logger.info(f"📋 [{_pfx}] Opened the scenario {scenario_file}")
            return (*outs, no_update)
        _ctx.logger.warning(
            f"[{_pfx}] Scenario opened incomplete: {'; '.join(missing)}"
        )
        warning = dbc.Alert(
            [html.Strong("Open the scenario — "), " ".join(missing)],
            color="warning",
            className="small mt-2",
        )
        return (*outs, warning)

    @ctx.app.callback(
        Output(f"{prefix}-factory-file", "value", allow_duplicate=True),
        Input(f"{prefix}-factory-file", "options"),
        prevent_initial_call=True,
    )
    def open_model(model_options, _pfx=prefix, _ctx=ctx):
        """Select the stored model a replay / plan validation column opened with."""
        if not model_options or _pfx not in _PENDING_MODELS:
            raise PreventUpdate
        model = _PENDING_MODELS.pop(_pfx)
        _ctx.logger.info(f"📂 [{_pfx}] Opened the model {model}")
        return model


# ── Duplicate a column: UI (T-0271 step 2) ───────────────────────────────────

# Copies waiting for their column to render: new prefix -> field values and
# the original's collected agent panel (filled on "Create copy")
_PENDING_COPIES: dict[str, dict] = {}

# column prefix → agents file whose next selection keeps the panel (a copy)
_KEEP_PANEL: dict[str, str] = {}

# column prefix → (agents file, scenario file): the next selection of that
# agents file loads the panel from the opened scenario (T-0290)
_PANEL_FROM_SCENARIO: dict[str, tuple[str, str]] = {}


def with_agents_of(panel: dict, agent_panel: dict | None) -> dict:
    """The panel with the agents of another agent model, the rest kept.

    Choosing another Agents Model changes only the agents of the column;
    release, Order and Resource Agents and engine stay (T-0290).

    Args:
        panel: The column's current panel data.
        agent_panel: Panel data of the chosen agent model file.

    Returns:
        A copy of *panel* with the ``agents`` of *agent_panel*.
    """
    result = dict(panel)
    agents = (agent_panel or {}).get("agents")
    if agents is None:
        result.pop("agents", None)
    else:
        result["agents"] = agents
    return result


def _referenced_agents(agent_model: Path) -> dict | None:
    """The agents mapping of an agent model file (bare or monolith), or None."""
    from ofact_ui.modules.scenario_configurator import logic

    try:
        content = logic.load_yaml(agent_model.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(content, dict):
        return None
    if "resource_agents" in content:
        return content
    agents = content.get("agents")
    return agents if isinstance(agents, dict) else None


def agent_panel_data(scenario_path: Path, agents_file: str) -> dict | None:
    """The agent panel data of the selected agents file (T-0278).

    The panel of a column shows what its run uses: the scenario YAML or
    bare agent model the Agents Model dropdown names, limited to the
    panel sections (all form sections except ``scenario``).

    Args:
        scenario_path: Folder of the selected project (holds ``models/``).
        agents_file: File name or stem from the Agents Model dropdown.

    Returns:
        The normalized panel data, or ``None`` when no file is named, the
        current Agent Model is selected (no file) or the file cannot be
        read.
    """
    from ofact_ui.modules.agent_model_adaption.view import CONTROL_SECTIONS
    from ofact_ui.modules.analytics.callbacks.simulation import (
        bare_agent_model_scenario_data,
        is_current_agent_model,
        resolve_scenario_file,
    )
    from ofact_ui.modules.scenario_configurator import logic

    if not agents_file or is_current_agent_model(agents_file):
        return None
    try:
        path = resolve_scenario_file(scenario_path, agents_file)
        data = logic.load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if set(data) <= {"order_pool", "resource_agents"} and "resource_agents" in data:
        # a bare agent model file (ADR 0035 split form): the defaults the run
        # completes it with
        data = bare_agent_model_scenario_data(data, path.stem, "state_model")
    reference = (data.get("scenario") or {}).get("agent_model")
    if reference and not data.get("agents"):
        # a scenario references its agent model: the Resource Agent table shows
        # the agents the run uses (user, 2026-12-02)
        agents = _referenced_agents(path.parent / reference)
        if agents is not None:
            data = dict(data, agents=agents)
    data = logic.normalize(data)
    for section in logic.FORM_SECTIONS:
        if section not in CONTROL_SECTIONS:
            data.pop(section, None)
    return data


def _register_panel_follows_agents_file(ctx: Ctx):
    for prefix in ctx.prefixes:
        _register_single_panel_follows_agents_file(ctx, prefix)


def _register_single_panel_follows_agents_file(ctx: Ctx, prefix: str):

    @ctx.app.callback(
        Output(f"{prefix}-ctl-sc-store-loaded", "data", allow_duplicate=True),
        Output(f"{prefix}-ctl-sc-store-baseline", "data", allow_duplicate=True),
        Input(f"{prefix}-agents-file", "value"),
        State("sa-settings-state-store", "data"),
        State(f"{prefix}-ctl-sc-store-loaded", "data"),
        State(f"{prefix}-ctl-sc-store-baseline", "data"),
        prevent_initial_call=True,
    )
    def load_panel(
        agents_file, settings_state, loaded=None, baseline=None, _pfx=prefix, _ctx=ctx
    ):
        """Load the column's agent panel for the selected agents file.

        An opened scenario fills the panel from the scenario file; choosing
        another agent model later replaces only the agents (T-0290); a
        column without panel loads the file's panel. The loaded data also
        becomes the panel's baseline (ADR 0050). A duplicated column keeps
        its copied panel.
        """
        if _KEEP_PANEL.pop(_pfx, None) == agents_file and agents_file:
            raise PreventUpdate
        scenario_path = get_scenario_path(_ctx.projects_base, settings_state)
        if scenario_path is None:
            raise PreventUpdate
        opened = _PANEL_FROM_SCENARIO.pop(_pfx, None)
        if opened is not None and opened[0] == agents_file:
            data = agent_panel_data(scenario_path, opened[1])
            if data is None:
                raise PreventUpdate
            return data, data
        data = agent_panel_data(scenario_path, agents_file)
        if data is None:
            raise PreventUpdate
        if loaded:
            return with_agents_of(loaded, data), with_agents_of(
                baseline or loaded, data
            )
        return data, data


def _register_duplicate(ctx: Ctx):
    for prefix in ctx.prefixes:
        _register_single_duplicate(ctx, prefix)


def _register_single_duplicate(ctx: Ctx, prefix: str):
    from ofact_ui.modules.shared import unsaved
    from ofact_ui.modules.shared.state.store import STORE_DIRTY

    @ctx.app.callback(
        Output("sa-scenarios-state-store", "data", allow_duplicate=True),
        Output(SLOT_MESSAGE, "children", allow_duplicate=True),
        # "Create copy" of a slot header names the column and the copy (ADR 0052)
        Input({"type": DUP_REQUEST, "index": prefix}, "data"),
        State("sa-scenarios-state-store", "data"),
        *[State(f"{prefix}-{field}", "value") for field in COPY_FIELDS],
        State(f"{prefix}-ctl-sc-store-loaded", "data"),
        State({"type": "sc-field", "path": ALL, "pfx": f"{prefix}-ctl"}, "value"),
        State({"type": "sc-field", "path": ALL, "pfx": f"{prefix}-ctl"}, "id"),
        State(f"{prefix}-ctl-sc-order-pool", "value"),
        State(f"{prefix}-ctl-sc-agents", "data"),
        State(f"{prefix}-ctl-sc-store-baseline", "data"),
        prevent_initial_call=True,
    )
    def create_duplicate(request, state, *rest, _pfx=prefix, _ctx=ctx):
        """Create the copy: column entry, model, change list and pending values."""
        if (request or {}).get("prefix") != _pfx or copy_in_progress(_pfx):
            # another column's copy, or a second click during this copy (T-0282)
            raise PreventUpdate
        name = request.get("name")
        field_values = dict(zip(COPY_FIELDS, rest[: len(COPY_FIELDS)]))
        loaded, panel_values, panel_ids, pool, rows, baseline = rest[len(COPY_FIELDS) :]

        source_label = ((state or {}).get("created", {}).get(_pfx) or {}).get(
            "label", _pfx
        )
        name = (name or "").strip() or copy_label(source_label)
        if Path(name).name != name:  # no path parts, no ".."
            return (
                no_update,
                dbc.Alert(
                    f"Choose a valid scenario name — {name!r} is no file name.",
                    color="warning",
                    className="small mt-2",
                ),
            )
        color_pool = (_ctx.config.get("scenarios") or {}).get("color_pool", ["#0d6efd"])
        target = request.get("target")
        try:
            new_state, new_prefix = duplicate_column_state(
                state, _pfx, name, color_pool, target=target
            )
        except ValueError as error:
            return (
                no_update,
                dbc.Alert(str(error), color="warning", className="small mt-2"),
            )

        from ofact_ui.modules.scenario_analytics import column_changes
        from ofact_ui.modules.scenario_analytics.layouts.resource_duplication import (
            copy_column_model,
        )
        from ofact_ui.modules.scenario_configurator import view as editor_view

        copy_column_model(_pfx, new_prefix)
        column_changes.copy_changes(_pfx, new_prefix, source_label)
        panel = editor_view.collect(
            f"{_pfx}-ctl", loaded, panel_ids or [], panel_values or [], pool, rows
        )
        _PENDING_COPIES[new_prefix] = {
            "values": copied_field_values(field_values),
            "panel": panel,
            # the copy compares its panel against the original's baseline
            "baseline": baseline,
            # a replaced original leaves no unsaved mark behind (T-0282)
            "source": _pfx,
            "replaced": _pfx not in new_state["created"],
        }
        _ctx.logger.info(f"📑 [{_pfx}] Duplicated as {new_prefix} ({name!r})")
        return new_state, ""

    @ctx.app.callback(
        *[
            Output(f"{prefix}-{field}", "value", allow_duplicate=True)
            for field in COPY_FIELDS
        ],
        Output(f"{prefix}-ctl-sc-store-loaded", "data", allow_duplicate=True),
        Output(f"{prefix}-ctl-sc-store-baseline", "data", allow_duplicate=True),
        Output(STORE_DIRTY, "data", allow_duplicate=True),
        # the Base Models dropdowns drop a value their options do not hold
        # yet: the copy is filled once its options are loaded (T-0280)
        Input(f"{prefix}-agents-file", "options"),
        State(f"{prefix}-col", "children"),
        State(STORE_DIRTY, "data"),
        prevent_initial_call=True,
    )
    def apply_duplicate(agent_options, col_children, dirty, _pfx=prefix):
        """Fill a rendered copy with the original's values (once, after its options)."""
        if not agent_options or not col_children:
            raise PreventUpdate
        pending = _PENDING_COPIES.pop(_pfx, None)
        if pending is None:
            raise PreventUpdate
        values = pending["values"]
        keep_order_amount(_pfx, values.get("order-source"))
        outs = tuple(values.get(field, no_update) for field in COPY_FIELDS)
        panel = pending["panel"] if pending["panel"] else no_update
        baseline = pending.get("baseline") or no_update
        if values.get("agents-file") and pending["panel"]:
            # the copied agents file must not reload the copied panel (T-0278)
            _KEEP_PANEL[_pfx] = values["agents-file"]
        # the copy is unsaved until "Save scenario" writes it (ADR 0049)
        dirty = unsaved.mark_dirty(dirty, f"{_pfx}-sc-save")
        source = pending.get("source")
        if source and pending.get("replaced", True):
            dirty = unsaved.mark_clean(dirty, f"{source}-sc-save")
        return (*outs, panel, baseline, dirty)
