# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""files — file dropdown population, schedule upload and green-border style.

Per-prefix callbacks: each callback targets a single scenario column so
Dash 4.4.1 does not drop outputs when other columns' components are absent
from the DOM (lazy-loaded columns). Input on ``{prefix}-col.children`` fires
only after the column has been rendered by ``update_mode_layout``.
"""

import functools
from pathlib import Path

import pandas as pd
from dash import Input, Output, State, html, no_update
from dash.exceptions import PreventUpdate

from ofact_ui.modules.shared import current_state_model
from ofact_ui.modules.shared.context import Ctx
from ofact_ui.modules.shared.helpers import (
    get_scenario_path,
    make_df_serializable,
    scan_xlsx_files,
    scan_pkl_files,
)
from ofact_ui.modules.shared.state.store import STORE_STATE_MODEL_REF

_GREEN = {"border": "2px solid #198754", "borderRadius": "6px"}
_GREEN4 = {"border": "2px solid #198754", "borderRadius": "4px"}
_DEFAULT = {}
_HIDDEN = {"display": "none"}


def state_model_options_with_current(file_options: list) -> list:
    """Put the current StateModel (ADR 0026 rule 7) in front of the model files.

    Led the list in the load modes that pick a Dynamic State Model by name
    (replay and plan validation). The simulation mode of the Creation
    card's State Model dropdown lists the files only — the user saves the
    current model and picks the file (user, 2026-11-28).

    Args:
        file_options: Dropdown options of the saved model files.

    Returns:
        The options, led by "Current model" if a StateModel is current.
    """
    info = current_state_model.describe(current_state_model.get_current_ref())
    if info is None:
        return file_options
    suffix = "" if info.saved else " (unsaved)"
    option = {
        "label": f"● Current model: {info.label}{suffix}",
        "value": current_state_model.CURRENT_MODEL_OPTION,
    }
    return [option, *file_options]


def agent_model_options(agents_dir, xlsx_options: list) -> list:
    """List the v2 files of the Agents Model dropdown.

    The dropdown offers the agent models of ``models/agents/`` only — a
    scenario is opened in the slot header and brings the agent model it
    references (user, 2026-12-01, T-0290). A v2 option keeps its ``.yaml``
    suffix as value, so the run knows to start a v2 simulation (ADR 0026
    rule 3). The Control tab's Agent Model is saved and picked as a file
    (user, 2026-11-28).

    Args:
        agents_dir: The project's ``models/agents`` folder.
        xlsx_options: Options of the v1 agents files (Excel, stem as value).

    Returns:
        The v1 options, then the agents-folder YAMLs.
    """
    yaml_files = sorted(agents_dir.glob("*_v2.yaml")) if agents_dir.exists() else []
    v2_options = [
        {"label": f"{path.stem} (v2)", "value": path.name} for path in yaml_files
    ]
    return [*xlsx_options, *v2_options]


def register(ctx: Ctx):
    _register_file_dropdowns(ctx)
    _register_model_file_green_style(ctx)
    _register_schedule_upload(ctx)
    _register_scenario_creation_interaction(ctx)


# ── 1. Dropdown population — one 4-output callback per prefix ─────────────────


def _register_file_dropdowns(ctx: Ctx):
    for prefix in ctx.prefixes:
        _register_single_prefix_dropdowns(ctx, prefix)


def _register_single_prefix_dropdowns(ctx: Ctx, prefix: str):

    @ctx.app.callback(
        Output(f"{prefix}-schedule-dropdown", "options"),
        Output(f"{prefix}-avisierungen-dropdown", "options"),
        Output(f"{prefix}-factory-file", "options"),
        Output(f"{prefix}-agents-file", "options"),
        Input(f"{prefix}-col", "children"),
        Input("sa-settings-state-store", "data"),
        Input("sa-scenarios-state-store", "data"),
        # Re-scan when the current StateModel changes (pipeline published /
        # marked saved) so a fresh "● Current model" entry and newly stored
        # models appear without re-rendering the column; absent in the
        # standalone apps (suppressed callback input, no-op there).
        Input(STORE_STATE_MODEL_REF, "data"),
        # Re-scan after this column's "Save scenario" (T-0249 feedback,
        # 2026-11-29): the save writes its files but touches no store the
        # inputs above watch — its message area is the outcome signal that
        # leads this scan to the new scenario. Only the column's OWN area:
        # the Dash 4.4.1 renderer silently drops a callback when one of its
        # referenced components is absent (index.py §7), so the message ids
        # of not-yet-built columns here would empty every dropdown. Other
        # columns pick the new scenario up on the next store change. The
        # run flow shows its validation errors in the same area, so a
        # failed start re-scans too — harmless, the folder did not change.
        Input(f"{prefix}-sc-messages", "children"),
        prevent_initial_call=True,
    )
    def populate_dropdowns(
        col_children,
        settings_state,
        scenarios_state,
        _current_ref,
        _save_message,
        _ctx=ctx,
        _prefix=prefix,
    ):
        if not col_children:
            raise PreventUpdate

        scenario_path = get_scenario_path(_ctx.projects_base, settings_state)
        if scenario_path is None:
            return [], [], [], []

        mode = (
            (scenarios_state or {})
            .get("created", {})
            .get(_prefix, {})
            .get("mode", "simulation")
        )
        if mode == "replay":
            model_files = scan_pkl_files(scenario_path / "data", logger=_ctx.logger)
            model_files = state_model_options_with_current(model_files)
            return [], [], model_files, []
        if mode == "plan_validation":
            model_files = scan_pkl_files(scenario_path / "data", logger=_ctx.logger)
            return [], [], model_files, []

        return (
            scan_xlsx_files(
                scenario_path / "models" / "state" / "resource",
                strip_extension=False,
                logger=_ctx.logger,
            ),
            scan_xlsx_files(
                scenario_path / "models" / "state" / "order",
                strip_extension=False,
                logger=_ctx.logger,
            ),
            # The Base Models dropdowns list the files only: the current
            # models of the pipeline are saved first and picked as files
            # (user, 2026-11-28) — a column always starts from saved models
            scan_xlsx_files(
                scenario_path / "models" / "state",
                strip_extension=True,
                logger=_ctx.logger,
            ),
            # v2 scenarios only: v1 Excel agents models run via main.py (T-0186)
            agent_model_options(scenario_path / "models" / "agents", []),
        )


# ── 2. Schedule upload — one 4-output callback per prefix ─────────────────────
# The availability plan dropdown lives in the Scenario Creation config card
# (Resource Area); the upload-schedule section no longer exists.


@functools.lru_cache(maxsize=16)
def _plan_general(path: str, mtime: float) -> tuple:
    """The plan's General sheet as records, read once per file version."""
    df = make_df_serializable(pd.read_excel(path, sheet_name="General"))
    return tuple(df.to_dict("records"))


@functools.lru_cache(maxsize=16)
def _plan_days(path: str, mtime: float) -> list:
    """The plan's working times per day, read once per file version."""
    from ofact.planning_services.model_generation.resource_settings import (
        get_schedules_resource,
    )

    return get_schedules_resource(path)


def _version(path: Path) -> tuple[str, float]:
    """Cache key of a file: its path and its modification time."""
    return str(path), path.stat().st_mtime


def plan_match_note(prefix: str, plan_path: Path) -> "str | html.Span":
    """Name the plan entries without a resource in the column's model (ADR 0053).

    Args:
        prefix: Column prefix.
        plan_path: The selected Availability Plan file.

    Returns:
        A short note, or ``""`` when every entry matches or no model is loaded.
    """
    from ofact.twin.agent_control_v2.utils.availability_plan import (
        unmatched_plan_resources,
    )
    from ofact_ui.modules.scenario_analytics.layouts.resource_duplication import (
        column_model,
    )

    state_model = column_model(prefix)
    if state_model is None:
        return ""
    try:
        day_plans = _plan_days(*_version(plan_path))
    except Exception:  # noqa: BLE001 — a plan the run cannot read reports there
        return ""
    unmatched = unmatched_plan_resources(
        day_plans, [r.name for r in state_model.get_all_resources()]
    )
    if not unmatched:
        return ""
    return html.Span(
        f"{len(unmatched)} entries match no resource of the State Model",
        title=", ".join(unmatched),
        className="text-warning",
    )


def _register_schedule_upload(ctx: Ctx):
    for prefix in ctx.prefixes:
        _register_single_prefix_schedule_upload(ctx, prefix)


def _register_single_prefix_schedule_upload(ctx: Ctx, prefix: str):

    @ctx.app.callback(
        Output(f"upload-{prefix}-schedule-status", "children"),
        Output(f"{prefix}-schedule-data-store", "data"),
        Output(f"{prefix}-schedule-name", "value"),
        Output(f"{prefix}-schedule-wrapper", "style"),
        Input(f"{prefix}-schedule-dropdown", "value"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=True,
    )
    def on_schedule_select(filename, settings_state, _ctx=ctx, _prefix=prefix):
        if not filename:
            raise PreventUpdate

        scenario_path = get_scenario_path(_ctx.projects_base, settings_state)
        if scenario_path is None:
            _ctx.logger.warning(
                f"[{_prefix}] No project selected — cannot load schedule"
            )
            return no_update, no_update, filename, no_update

        file_path = scenario_path / "models" / "state" / "resource" / filename
        if not file_path.exists():
            return no_update, no_update, filename, no_update

        try:
            # read once per file version: copies and reopenings reuse it
            records = list(_plan_general(*_version(file_path)))
            _ctx.logger.info(f"[{_prefix}] ✅ Schedule loaded: {filename}")
            return (
                plan_match_note(_prefix, file_path),
                records,
                filename,
                _GREEN,
            )
        except Exception:
            _ctx.logger.exception(f"Schedule read error [{_prefix}]")
            return no_update, no_update, filename, no_update


# ── 3. Green-border style on model file pick — one callback per prefix ────────


def _register_model_file_green_style(ctx: Ctx):
    for prefix in ctx.prefixes:
        _register_single_prefix_green_style(ctx, prefix)


def _register_single_prefix_green_style(ctx: Ctx, prefix: str):

    @ctx.app.callback(
        Output(f"{prefix}-factory-wrapper", "style"),
        Input(f"{prefix}-factory-file", "value"),
        prevent_initial_call=True,
    )
    def factory_green(value):
        return _GREEN4 if value else _DEFAULT

    @ctx.app.callback(
        Output(f"{prefix}-agents-wrapper", "style"),
        Input(f"{prefix}-agents-file", "value"),
        prevent_initial_call=True,
    )
    def agents_green(value):
        return _GREEN4 if value else _DEFAULT


# ── 4. Scenario Creation interaction — conditional follow-up controls ────────


def _register_scenario_creation_interaction(ctx: Ctx):
    """Show an option's follow-up control only when it is chosen.

    Sales Area: the order notifications file area renders only for the
    'order from existing data' source, the Order Generator button only
    for the generator; the Order Amount resets with the source — empty
    for the state model (every Order runs, user, 2026-11-29).
    Simulation Configuration: time limit and order count swap with the
    active stopping criterion.
    """
    for prefix in ctx.prefixes:
        _register_single_prefix_creation_interaction(ctx, prefix)


def _order_amount_default(ctx: Ctx) -> object:
    """The Creation card's Order Amount default (its config component).

    Args:
        ctx: The module context holding the Creation card config.

    Returns:
        The ``order-amount`` component default, or None when the config
        carries none (the caller keeps the field untouched then).
    """
    for section in (ctx.config or {}).get("sections", []):
        if section.get("id") == "config":
            for comp in section.get("components", []):
                if comp.get("id") == "order-amount":
                    return comp.get("default")
    return None


def _register_single_prefix_creation_interaction(ctx: Ctx, prefix: str):

    @ctx.app.callback(
        Output(f"{prefix}-order-notifications-area", "style"),
        Output(f"{prefix}-order-generator-btn-wrapper", "style"),
        Output(f"{prefix}-order-source-msg", "children"),
        Output(f"{prefix}-reset-orders-area", "style"),
        Output(f"{prefix}-order-amount", "value", allow_duplicate=True),
        Input(f"{prefix}-order-source", "value"),
        State(f"{prefix}-order-amount", "value"),
        prevent_initial_call=True,
    )
    def toggle_order_source(source, amount, _ctx=ctx, _prefix=prefix):
        """Build an order source's follow-up control only when chosen.

        The Order Amount resets with the source (user, 2026-11-29): the
        state model starts with an empty amount — one empty field runs
        every Order of the State Model (no release cap), a number keeps
        capping the release. The generator keeps a set amount and
        refills the card default when the field came back empty; the
        'order from existing data' source leaves the field as it is.
        Filling the column (a picked scenario, a copy) is no switch of
        the user: its Order Count stays (T-0280).
        """
        from .scenarios import order_amount_kept

        keep = order_amount_kept(_prefix, source)
        if source == "existing":
            return (
                _DEFAULT,
                _HIDDEN,
                "",  # explained in the info icon of the parameter (T-0288)
                _DEFAULT,
                no_update,
            )
        if source == "generator":
            # a set amount stays; an empty one refills the card default
            refill = (
                no_update
                if amount or keep
                else (_order_amount_default(_ctx) or no_update)
            )
            return (
                _HIDDEN,
                _DEFAULT,
                "",  # explained in the info icon of the parameter (T-0288)
                _HIDDEN,
                refill,
            )
        return (
            _HIDDEN,
            _HIDDEN,
            "",  # explained in the info icon of the parameter (T-0288)
            _DEFAULT,
            # default null: release every existing Order (user, 2026-11-29)
            no_update if keep else None,
        )

    @ctx.app.callback(
        # the whole parameter box incl. its info icon (T-0290)
        Output(f"{prefix}-cfg-time-limit", "className"),
        Output(f"{prefix}-cfg-time-limit-unit", "className"),
        Output(f"{prefix}-cfg-order-amount", "className"),
        Output(f"{prefix}-stop-criterion-msg", "children"),
        Input(f"{prefix}-stop-criterion", "value"),
        prevent_initial_call=True,
    )
    def toggle_stop_criterion(criterion, _prefix=prefix):
        """Show the parameters of the active stopping criterion only."""
        from ofact_ui.modules.scenario_analytics.layouts.builder import (
            CRITERION_FIELDS,
            criterion_field_class,
        )

        # explained in the info icon of the parameter (T-0288)
        return (*(criterion_field_class(f, criterion) for f in CRITERION_FIELDS), "")
