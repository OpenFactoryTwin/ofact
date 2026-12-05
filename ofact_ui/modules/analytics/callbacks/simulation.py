# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""simulation — button state, run trigger, background thread and poll loop."""

import dataclasses
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import dash_bootstrap_components as dbc
import pandas as pd
from dash import ALL, Input, Output, State, ctx as dash_ctx, html, no_update
from dash.exceptions import PreventUpdate

from ofact.planning_services.scenario_analytics import scenario_kpis
from ofact.twin.agent_control_v2.config.default_scenario import (
    DEFAULT_RELEASE_CRITERION,
)
from ofact.twin.agent_control_v2.config.scenario_config import AgentModel
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

from . import progress
from .physical_model import prepare_scenario, replay_event_type
from ofact_ui.modules.shared import current_agent_model, current_state_model, unsaved
from ofact_ui.modules.shared.state.store import STORE_DIRTY, STORE_SAVE_REQUEST
from modules.scenario_analytics.utils.scenario_creation import (
    ScenarioCreationInput,
    build_run_params,
    compact_creation_errors,
    scenario_yaml_from_creation,
    use_case_placed,
    validate_scenario_creation,
)
from modules.shared.context import Ctx
from modules.shared.helpers import (
    find_component,
    get_scenario_path,
    validate_project_structure,
    serialize_schedule,
)
from .runtime import (
    COLUMN_INFO,
    QUEUE_LOCK,
    SIMULATION_ERRORS,
    SIMULATION_QUEUE,
    SIMULATION_RESULTS,
    SIMULATION_RUNNING,
    STATE_MODELS,
)

_LOAD_MODES = ("replay", "plan_validation")

# mode -> (button icon, button label)
_RUN_BUTTON = {
    "replay": ("fas fa-eye", "Show Output"),
    "plan_validation": ("fas fa-eye", "Show Output"),
}


def _build_intro(results: dict):
    """The result figures of the last run, right in the column's summary line.

    One compact row (ADR 0052 §6, T-0285): delivery reliability, finished
    Orders, start and duration; a Replay of a planned model names that in
    its tooltip.
    """
    color_hex = results.get("color_hex", "#6c757d")
    # results of runs before T-0326 have the mixed value only
    delivery = float(
        results.get(
            "delivery_reliability_relevant", results.get("delivery_reliability", 0)
        )
    )
    orders_done = results.get("orders_finished", 0)
    total_ord = results.get("total_orders", 0)
    parts = [
        html.Span(
            [html.I(className="fas fa-truck me-1"), f"{delivery * 100:.0f}%"],
            style={"color": color_hex, "fontWeight": "600"},
            title="Delivery reliability (relevant Orders)",
        ),
        html.Span(
            [html.I(className="fas fa-box me-1"), f"{orders_done}/{total_ord}"],
            title="Orders finished",
        ),
        html.Span(
            [html.I(className="fas fa-clock me-1"), str(results.get("start_datetime"))],
            className="text-muted",
            title="Start",
        ),
        html.Span(
            [
                html.I(className="fas fa-hourglass-half me-1"),
                f"{results.get('hours')}h",
            ],
            className="text-muted",
            title="Duration",
        ),
    ]
    if results.get("replay_note"):
        # Replay of a model without executed ProcessExecutions (T-0178)
        parts.append(
            html.Span(
                html.I(className="fas fa-circle-info text-muted"),
                title=results["replay_note"],
            )
        )
    return html.Div(parts, className="d-flex align-items-center gap-3")


def register(ctx: Ctx):
    _register_running_banner(ctx)
    _register_poll_callback(ctx)
    _register_button_state(ctx)
    for prefix in ctx.prefixes:
        _register_run_simulation(ctx, prefix)
        _register_save_scenario(ctx, prefix)
        _register_column_dirty_watchdog(ctx, prefix)
        _register_poll_ui(ctx, prefix)
        _register_run_button_color(ctx, prefix)


# ── Button state ───────────────────────────────────────────────────────────────


def _register_button_state(ctx: Ctx):
    sim_cfg = find_component(ctx.config, "run_button", "run-simulation") or {}

    for prefix in ctx.prefixes:

        @ctx.app.callback(
            Output(f"{prefix}-run-simulation-btn", "disabled"),
            Output(f"{prefix}-run-simulation-btn", "children"),
            Input(f"{prefix}-col", "children"),
            Input(f"{prefix}-simulation-running-store", "data"),
            Input("sa-settings-state-store", "data"),
            Input("sa-scenarios-state-store", "data"),
            # a simulation column runs only saved (T-0280, user 2026-12-01)
            Input(STORE_DIRTY, "data"),
            prevent_initial_call=True,
        )
        def update_btn(
            col_children,
            is_running,
            settings_state,
            scenarios_state,
            dirty=None,
            _pfx=prefix,
            _cfg=sim_cfg,
            _ctx=ctx,
        ):
            if not col_children:
                raise PreventUpdate
            try:
                mode = (
                    (scenarios_state or {})
                    .get("created", {})
                    .get(_pfx, {})
                    .get("mode", "simulation")
                )
                icon, label = _RUN_BUTTON.get(
                    mode,
                    (
                        _cfg.get("icon", "fas fa-rocket"),
                        _cfg.get("label", "Start Simulation"),
                    ),
                )

                if is_running:
                    return True, [
                        dbc.Spinner(size="sm", color="light", spinnerClassName="me-2"),
                        "Processing..." if mode in _LOAD_MODES else "Running...",
                    ]

                state = settings_state or {}
                if not state.get("path_segments"):
                    return True, [
                        html.I(className="fas fa-folder-open me-2"),
                        "Select a project first",
                    ]
                if not state.get("simulation_enabled"):
                    return True, [
                        html.I(className="fas fa-exclamation-triangle me-2"),
                        "Project not ready",
                    ]
                if mode not in _LOAD_MODES and f"{_pfx}-sc-save" in (
                    unsaved.dirty_keys(dirty)
                ):
                    return True, [
                        html.I(className="fas fa-floppy-disk me-2"),
                        "Save scenario first",
                    ]

                return False, [html.I(className=f"{icon} me-2"), label]

            except Exception as e:
                _ctx.logger.exception(f"[{_pfx}] button_state error: {e}")
                raise PreventUpdate


# ── Run simulation ─────────────────────────────────────────────────────────────


def _creation_error_alert(messages: list) -> dbc.Alert:
    """Validation messages as one compact danger alert.

    The alert lives directly under the Scenario picker of the Scenario
    Creation card header (user, 2026-11-30), so it stays small: one
    line per message, no stacked boxes pushing the card apart
    (:func:`compact_creation_errors` bundles the required fields).
    """
    body = (
        messages[0]
        if len(messages) == 1
        else html.Ul(
            [html.Li(message) for message in messages],
            className="mb-0 ps-3",
        )
    )
    return dbc.Alert(body, color="danger", className="mb-0 py-1 px-2")


def _register_save_scenario(ctx: Ctx, prefix: str):
    """Wire the "Save scenario" button of one Scenario Creation card.

    The button writes the scenario column (ADR 0035 §4): the base models
    and simulation parameters selected in that column become a scenario
    YAML in ``models/scenarios/``. It also absorbs the persistence of the
    former per-panel "Save as variant" buttons (E-021 Step 2): unsaved
    column edits — duplications, failure models, process edits — are
    persisted as a thin variant of the State Model, and the scenario
    references the adapted artifacts instead of the baseline models.
    Output id is the message line directly under the Scenario picker of
    the card header (``<prefix>-sc-messages``).
    """

    @ctx.app.callback(
        Output(f"{prefix}-sc-messages", "children"),
        Output(STORE_DIRTY, "data", allow_duplicate=True),
        Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
        Input(f"{prefix}-sc-save", "n_clicks"),
        # Unsaved-changes guard (ADR 0049): the popup's "Save" requests the
        # save through this store; every mounted column's save flow runs and
        # each one decides whether its own key was requested
        Input(STORE_SAVE_REQUEST, "data"),
        State(f"{prefix}-col", "children"),
        State(f"{prefix}-factory-file", "value"),
        State(f"{prefix}-agents-file", "value"),
        State(f"{prefix}-start-datetime", "value"),
        State(f"{prefix}-stop-criterion", "value"),
        State(f"{prefix}-time-limit", "value"),
        State(f"{prefix}-time-limit-unit", "value"),
        State(f"{prefix}-order-source", "value"),
        State(f"{prefix}-order-amount", "value"),
        State(f"{prefix}-fail-enabled", "value"),
        State(f"{prefix}-fail-seed", "value"),
        # the Availability Plan reference of the scenario (ADR 0053)
        State(f"{prefix}-schedule-dropdown", "value"),
        # Agents Model Adaption panel of this column (ADR 0039): store,
        # field values and agents table merge into the scenario file (5a)
        State(f"{prefix}-ctl-sc-store-loaded", "data"),
        State({"type": "sc-field", "path": ALL, "pfx": f"{prefix}-ctl"}, "value"),
        State({"type": "sc-field", "path": ALL, "pfx": f"{prefix}-ctl"}, "id"),
        State(f"{prefix}-ctl-sc-order-pool", "value"),
        State(f"{prefix}-ctl-sc-agents", "data"),
        State("sa-scenarios-state-store", "data"),
        State("sa-settings-state-store", "data"),
        # Active Use Case Templates (ADR 0038): the column's template
        # decides which fields the save validation requires
        State("sa-use-case-config-store", "data"),
        State(STORE_DIRTY, "data"),
        # the panel's baseline: the saved change list compares against it (T-0273)
        State(f"{prefix}-ctl-sc-store-baseline", "data"),
        prevent_initial_call=True,
        # one click, one save: the button rests while the column is written
        running=[(Output(f"{prefix}-sc-save", "disabled"), True, False)],
    )
    def save_scenario(
        _,
        request,
        col_children,
        factory_file,
        agents_file,
        start_datetime,
        stop_criterion,
        time_limit,
        time_limit_unit,
        order_source,
        order_amount,
        fail_enabled,
        fail_seed,
        availability_plan,
        ctl_loaded,
        ctl_field_values,
        ctl_field_ids,
        ctl_pool,
        ctl_rows,
        scenarios_state,
        settings_state,
        project_cfg,
        dirty,
        ctl_baseline,
        _ctx=ctx,
        _prefix=prefix,
    ):
        dirty_key = f"{_prefix}-sc-save"
        # ADR 0049: idle on a renderer page-mount (no click, no popup request)
        if unsaved.is_mount_fire(_, request):
            raise PreventUpdate
        if dash_ctx.triggered_id == STORE_SAVE_REQUEST and (
            dirty_key not in unsaved.requested_keys(request)
        ):
            raise PreventUpdate
        if not col_children:
            raise PreventUpdate

        scenario_path = get_scenario_path(_ctx.projects_base, settings_state)
        if scenario_path is None:
            return (
                dbc.Alert(
                    "Select a project first — the scenario file is written "
                    "into its models/scenarios/ folder.",
                    color="warning",
                ),
                no_update,
                no_update,
            )

        # The "● Current model" dropdown entry (ADR 0026 rule 7) names the
        # in-memory StateModel, not a file; a saved scenario must reference
        # the Static State Model the current model was saved to.
        if factory_file == current_state_model.CURRENT_MODEL_OPTION:
            factory_file, error = resolve_current_state_model_save(scenario_path)
            if error is not None:
                return dbc.Alert(error, color="danger"), no_update, no_update

        # The column's input (the four sections of the Scenario Creation
        # card); same shape as the run validation.
        inp = ScenarioCreationInput(
            factory_file=factory_file,
            agents_file=agents_file,
            order_source=order_source or "generator",
            availability_plan=availability_plan,
            order_count=order_amount,
            start_datetime=start_datetime,
            stop_criterion=stop_criterion or "time_limit",
            time_limit=time_limit,
            time_limit_unit=time_limit_unit or "h",
        )
        # A field the Use Case Template does not place is hidden and
        # cannot be filled — only placed fields are required (ADR 0038)
        placed = use_case_placed(
            column_use_case(
                (scenarios_state or {}).get("created", {}).get(_prefix) or {},
                project_cfg,
            )
        )
        errors = validate_scenario_creation(inp, placed)
        # Saving needs the base models and simulation parameters, not the
        # uploads (availability plan / order notifications are run-time
        # inputs) — scenario_yaml_from_creation applies the same rule.
        if errors and all(
            e.startswith(("Resource Area:", "Sales Area: order notifications"))
            for e in errors
        ):
            errors = []
        if errors:
            _ctx.logger.warning(f"[{_prefix}] 💾 Save refused: {'; '.join(errors)}")
            # One compact alert (required fields combined) instead of one
            # alert per field distorting the card header (user, 2026-11-30)
            return (
                _creation_error_alert(compact_creation_errors(errors)),
                no_update,
                no_update,
            )

        # Agent model reference: resolve the dropdown value (search order
        # ADR 0035 §1) and reference it relative to models/scenarios/. The
        # "● Current Agent Model" entry (T-0146 Part A) references the
        # file the Control tab wrote, when there is one.
        # the agent model a scenario selection references (T-0290)
        try:
            if is_current_agent_model(agents_file):
                agent_file, error = resolve_current_agent_model_save(scenario_path)
                if error is not None:
                    return dbc.Alert(error, color="danger"), no_update, no_update
                agent_content = _read_scenario_yaml(agent_file) or {}
            else:
                agent_file, agent_content = column_agent_model(
                    scenario_path, agents_file
                )
        except (FileNotFoundError, ValueError) as error:
            return dbc.Alert(str(error), color="danger"), no_update, no_update

        label = (scenarios_state or {}).get("created", {}).get(_prefix, {}).get("label")
        name = str(label or "").strip() or (agent_file.stem or "scenario")
        scenarios_dir = scenario_path / "models" / "scenarios"
        scenarios_dir.mkdir(parents=True, exist_ok=True)

        # A scenario is its State Model, its Agent Model and its simulation
        # configuration (user, 2026-12-01): a changed column model is written
        # as a new State Model, a changed agent model as a new Agent Model,
        # and the scenario file references both (T-0290 step 1c).
        from ofact_ui.modules.manual_model_generation.resource_duplication import (
            agents_with_duplications,
            duplications_of,
            save_column_state_model,
            variant_name,
        )
        from ofact_ui.modules.scenario_analytics.layouts.resource_duplication import (
            _static_xlsx,
            column_model,
            is_adapted,
        )

        failures_on = "on" in (fail_enabled or [])
        state_model = column_model(_prefix)
        state_model_ref = None
        pool_agents = None
        variant_note = ""
        duplications = duplications_of(state_model) if state_model is not None else []
        if state_model is not None and (is_adapted(_prefix) or duplications):
            static = _static_xlsx(scenario_path, factory_file)
            if static is None:
                return (
                    dbc.Alert(
                        "Load a State Model first — the column's model "
                        "edits cannot be saved.",
                        color="warning",
                    ),
                    no_update,
                    no_update,
                )
            try:
                written = save_column_state_model(
                    state_model, scenario_path, static.stem, name
                )
            except Exception as error:  # noqa: BLE001 — user-facing message
                _ctx.logger.exception(f"[{_prefix}] State Model save error: {error}")
                return dbc.Alert(str(error), color="danger"), no_update, no_update
            state_model_ref = f"../state/{written.name}"
            variant_note = f" (with the State Model {written.stem})"
            # a later run generates its Orders on this saved model
            remember_saved_model(_prefix, written)
            # copies of resources an agent holds join its pool
            pool_agents = agents_with_duplications(agent_content, duplications)

        # Agents Model Adaption panel of this column: collected like the
        # panel's own validate (ADR 0039); `collect` filters the pattern
        # states to this column's ``{prefix}-ctl`` editor. A column whose
        # panels are not mounted contributes empty data — the merge then
        # keeps the pure column form.
        from ofact_ui.modules.scenario_configurator import view as editor_view

        panel_data = editor_view.collect(
            f"{_prefix}-ctl",
            ctl_loaded,
            ctl_field_ids or [],
            ctl_field_values or [],
            ctl_pool,
            ctl_rows,
        )
        merge_notes: list[str] = []

        # the scenario as the run builds it (T-0290)
        try:
            data, variant_agents = column_scenario_data(
                inp,
                name,
                scenario_path,
                panel_data,
                {"enabled": failures_on, "seed": int(fail_seed or 0)},
                placed,
                agent_file,
                agent_content,
                state_model_ref=state_model_ref,
                notes=merge_notes,
            )
        except ValueError as error:
            return dbc.Alert(str(error), color="danger"), no_update, no_update
        if variant_agents is None:
            # an unchanged Agents table keeps the agent model, plus the copies
            variant_agents = pool_agents

        # 5b — the panel's Agents table (ADR 0039): a table that differs
        # from the agent model becomes models/agents/<base>_<scenario>_agents_v2.yaml
        # (ADR 0035 §3); the scenario then references it
        if variant_agents is not None:
            from ofact.twin.agent_control_v2.config.scenario_config import (
                ScenarioConfigError,
            )
            from ofact_ui.modules.scenario_configurator import logic as editor_logic

            agents_dir = scenario_path / "models" / "agents"
            agents_dir.mkdir(parents=True, exist_ok=True)
            base_stem = Path(str(inp.factory_file or "agents")).stem
            agent_target = (
                agents_dir / f"{variant_name(base_stem, name)}_agents_v2.yaml"
            )
            try:
                editor_logic.write_agent_model_pl(agent_target, variant_agents)
            except (ScenarioConfigError, ValueError) as error:
                return (
                    dbc.Alert(
                        f"The panel's Agents table is not a valid agent model: {error}",
                        color="danger",
                    ),
                    no_update,
                    no_update,
                )
            data["scenario"]["agent_model"] = f"../agents/{agent_target.name}"
            merge_notes.append(
                f"Agent Model {agent_target.name} written; the scenario references it"
            )

        if state_model is not None:
            # the agents must find their resources in the saved model
            from ofact.twin.agent_control_v2.config.scenario_config import (
                ScenarioConfig,
                ScenarioConfigError,
            )

            try:
                ScenarioConfig.from_dict(data, base_path=scenarios_dir).resolve(
                    state_model
                )
            except (ScenarioConfigError, ValueError) as error:
                return dbc.Alert(str(error), color="danger"), no_update, no_update

        from ofact_ui.modules.scenario_configurator.logic import dump_yaml

        target = scenarios_dir / f"{name}.yaml"
        # the saved scenario names its model changes (ADR 0050)
        from ofact_ui.modules.scenario_analytics import column_changes

        changes_header = column_changes.as_yaml_comment(
            column_changes.change_lines(
                _prefix,
                failures={"enabled": failures_on, "seed": int(fail_seed or 0)},
                loaded=ctl_baseline,
                field_ids=ctl_field_ids or [],
                field_values=ctl_field_values or [],
                availability_plan=availability_plan,
            )
        )
        target.write_text(changes_header + dump_yaml(data), encoding="utf-8")
        message = f"Saved the scenario column {name!r} to {target}{variant_note}"
        _ctx.logger.info(f"[{_prefix}] 💾 {message}")
        # ADR 0049: the save succeeded — this column is clean again and the
        # consumed save request is acknowledged
        clean, acked = (
            unsaved.mark_clean(dirty, dirty_key),
            unsaved.request_done(request, dirty_key),
        )
        if not merge_notes:
            return (
                dbc.Alert(message, color="success", duration=6000),
                clean,
                acked,
            )
        return (
            dbc.Alert(
                [
                    html.Div(message),
                    # which panel parts were written and which release rule won
                    html.Ul(
                        [
                            html.Li(note, className="small text-muted")
                            for note in merge_notes
                        ],
                        className="mb-0 mt-1",
                    ),
                ],
                color="success",
                duration=10000,
            ),
            clean,
            acked,
        )


# Buttons of the column's model cards that change the column model (T-0280)
MODEL_EDIT_BUTTONS = ("dup-apply", "fail-apply", "fail-remove", "proc-apply")


def panel_loaded_from_file(
    triggered_id: object, loaded: Optional[dict], baseline: Optional[dict]
) -> bool:
    """Whether the watch fired for the agent panel freshly loaded from a file.

    Args:
        triggered_id: Id of the input that triggered the watch.
        loaded: Content of ``<prefix>-ctl-sc-store-loaded``.
        baseline: Content of ``<prefix>-ctl-sc-store-baseline``.

    Returns:
        True when the panel store changed and equals its baseline — the
        load of the selected agents file, no user edit (a template or
        criterion switch changes the panel but not the baseline).
    """
    return (
        isinstance(triggered_id, str)
        and triggered_id.endswith("-ctl-sc-store-loaded")
        and loaded is not None
        and loaded == baseline
    )


# column prefix → Static State Model file its last save wrote (T-0280)
_SAVED_MODELS: dict[str, Path] = {}


def remember_saved_model(prefix: str, path: Path) -> None:
    """Record the State Model variant a column's "Save scenario" wrote.

    Args:
        prefix: Column prefix.
        path: The written ``models/state/<variant>.xlsx``.
    """
    _SAVED_MODELS[prefix] = Path(path)


def saved_model(prefix: Optional[str]) -> Optional[Path]:
    """The State Model variant of the column's last save, if it still exists.

    Args:
        prefix: Column prefix; ``None`` for no column.

    Returns:
        The file, or ``None`` when the column saved no variant.
    """
    path = _SAVED_MODELS.get(prefix) if prefix else None
    return path if path is not None and path.exists() else None


def _register_column_dirty_watchdog(ctx: Ctx, prefix: str):
    """Mark the scenario column dirty on any edit (ADR 0049 pilot, T-0244).

    Event-based (ADR 0049 Decision 1): every component the column's save
    flow reads as State is an Input here, so the watchdog covers everything
    the "Save scenario" button could lose — a returned-to-original value
    stays dirty until saved (accepted false positive). The surface key is
    the save button id ``<prefix>-sc-save``.
    """

    @ctx.app.callback(
        Output(STORE_DIRTY, "data", allow_duplicate=True),
        Input(f"{prefix}-factory-file", "value"),
        Input(f"{prefix}-agents-file", "value"),
        Input(f"{prefix}-start-datetime", "value"),
        Input(f"{prefix}-stop-criterion", "value"),
        Input(f"{prefix}-time-limit", "value"),
        Input(f"{prefix}-time-limit-unit", "value"),
        Input(f"{prefix}-order-source", "value"),
        Input(f"{prefix}-order-amount", "value"),
        Input(f"{prefix}-fail-enabled", "value"),
        Input(f"{prefix}-fail-seed", "value"),
        Input(f"{prefix}-schedule-dropdown", "value"),
        Input(f"{prefix}-ctl-sc-store-loaded", "data"),
        Input({"type": "sc-field", "path": ALL, "pfx": f"{prefix}-ctl"}, "value"),
        Input(f"{prefix}-ctl-sc-order-pool", "value"),
        Input(f"{prefix}-ctl-sc-agents", "data"),
        State(STORE_DIRTY, "data"),
        State(f"{prefix}-ctl-sc-store-baseline", "data"),
        prevent_initial_call=True,
    )
    def mark_column_dirty(
        _factory_file,
        _agents_file,
        _start_datetime,
        _stop_criterion,
        _time_limit,
        _time_limit_unit,
        _order_source,
        _order_amount,
        _fail_enabled,
        _fail_seed,
        _availability_plan,
        _ctl_loaded,
        _ctl_values,
        _ctl_pool,
        _ctl_rows,
        dirty,
        ctl_baseline=None,
        _key=f"{prefix}-sc-save",
    ):
        """Mark the scenario column dirty on a real user edit.

        A renderer page-mount (all inputs appear at once) and a column
        population write (several values change at once) are no user
        edit — ``unsaved.single_trigger`` keeps the watch idle for them,
        so loading a scenario does not dirty its column. Neither is the
        agent panel loaded from the selected agents file (T-0278): it
        arrives equal to its baseline (T-0280).
        """
        if not unsaved.single_trigger():
            raise PreventUpdate
        if panel_loaded_from_file(dash_ctx.triggered_id, _ctl_loaded, ctl_baseline):
            raise PreventUpdate
        return unsaved.mark_dirty(dirty, _key)

    # model edits of the column's cards are server-side writes the watch
    # cannot see: their buttons mark the column dirty (ADR 0049, T-0280)
    for button in MODEL_EDIT_BUTTONS:
        unsaved.register_button_watch(
            ctx.app, f"{prefix}-{button}", f"{prefix}-sc-save"
        )


def _register_run_simulation(ctx: Ctx, prefix: str):
    sim_cfg = find_component(ctx.config, "run_button", "run-simulation") or {
        "simulation": {}
    }

    @ctx.app.callback(
        Output(f"{prefix}-simulation-running-store", "data"),
        Output(f"{prefix}-waiting-banner", "style", allow_duplicate=True),
        Output(f"{prefix}-waiting-msg", "children", allow_duplicate=True),
        Output(f"{prefix}-simulation-status", "children", allow_duplicate=True),
        Output(f"{prefix}-simulation-progress", "style"),
        Output(f"{prefix}-scenario-intro", "children", allow_duplicate=True),
        Output(f"{prefix}-scenario-intro", "style", allow_duplicate=True),
        Output("sa-simulation-queue-store", "data", allow_duplicate=True),
        Output("sa-globally-running-store", "data", allow_duplicate=True),
        # The validation errors of a failed start render directly under
        # the Scenario picker of the card header (user, 2026-11-30): one
        # compact line — the former error list below the fields
        # duplicated them
        Output(f"{prefix}-sc-messages", "children", allow_duplicate=True),
        Input(f"{prefix}-run-simulation-btn", "n_clicks"),
        State(f"{prefix}-schedule-data-store", "data"),
        State(f"{prefix}-start-datetime", "value"),
        State(f"{prefix}-time-limit", "value"),
        State(f"{prefix}-time-limit-unit", "value"),
        State(f"{prefix}-stop-criterion", "value"),
        State(f"{prefix}-order-source", "value"),
        State(f"{prefix}-reset-orders", "value"),
        State(f"{prefix}-schedule-dropdown", "value"),
        State(f"{prefix}-avisierungen-dropdown", "value"),
        State(f"{prefix}-schedule-name", "value"),
        State(f"{prefix}-factory-file", "value"),
        State(f"{prefix}-agents-file", "value"),
        State(f"{prefix}-order-amount", "value"),
        State("sa-scenarios-state-store", "data"),
        State("sa-settings-state-store", "data"),
        State("sa-simulation-queue-store", "data"),
        State("sa-globally-running-store", "data"),
        State(f"{prefix}-order-pool-store", "data"),
        # Active version-2 project config (ADR 0038): its run block
        State("sa-use-case-config-store", "data"),
        # the column's failures switch reaches the run (ADR 0050)
        State(f"{prefix}-fail-enabled", "value"),
        State(f"{prefix}-fail-seed", "value"),
        # agent panel of the column: its changes against the panel's baseline
        # are listed on start and run (ADR 0050, T-0273)
        State(f"{prefix}-ctl-sc-store-baseline", "data"),
        State({"type": "sc-field", "path": ALL, "pfx": f"{prefix}-ctl"}, "value"),
        State({"type": "sc-field", "path": ALL, "pfx": f"{prefix}-ctl"}, "id"),
        # the whole agent panel builds the run's scenario, as on save (T-0290)
        State(f"{prefix}-ctl-sc-store-loaded", "data"),
        State(f"{prefix}-ctl-sc-order-pool", "value"),
        State(f"{prefix}-ctl-sc-agents", "data"),
        prevent_initial_call=True,
    )
    def run_sim(
        n_clicks,
        schedule_data,
        start_datetime,
        time_limit,
        time_limit_unit,
        stop_criterion,
        order_source,
        reset_orders,
        availability_plan,
        order_notification_file,
        schedule_name,
        factory_file,
        agents_file,
        order_amount,
        scenarios_state,
        settings_state,
        queue_data,
        globally_running,
        order_pool_data,
        project_cfg,
        fail_enabled,
        fail_seed,
        ctl_baseline,
        ctl_field_values,
        ctl_field_ids,
        ctl_loaded,
        ctl_pool,
        ctl_rows,
        _pfx=prefix,
        _cfg=sim_cfg,
        _ctx=ctx,
    ):
        SHOW = {"display": "block"}
        HIDE = {"display": "none"}

        created = (scenarios_state or {}).get("created", {})
        scenario_info = created.get(_pfx, {})
        scenario_label = scenario_info.get("label", _pfx.upper())
        mode = scenario_info.get("mode", "simulation")
        timestamp = datetime.now().strftime("%H:%M:%S")

        if mode in _LOAD_MODES:
            if not factory_file:
                return (
                    False,
                    HIDE,
                    "",
                    dbc.Alert("⚠️ Please select a model file first!", color="warning"),
                    HIDE,
                    no_update,
                    no_update,
                    queue_data,
                    globally_running,
                    "",
                )

        # ── Scenario Creation validation (four sections) ───────────────────
        if mode not in _LOAD_MODES:
            creation = ScenarioCreationInput(
                factory_file=factory_file,
                agents_file=agents_file,
                order_source=order_source or "generator",
                order_notification_file=order_notification_file,
                availability_plan=availability_plan,
                order_count=order_amount,
                start_datetime=start_datetime,
                stop_criterion=stop_criterion or "time_limit",
                time_limit=time_limit,
                time_limit_unit=time_limit_unit or "h",
                reset_orders=bool(reset_orders),
            )
            # A field the Use Case Template does not place is hidden and
            # cannot be filled — only placed fields are required (ADR 0038)
            placed = use_case_placed(column_use_case(scenario_info, project_cfg))
            errors = validate_scenario_creation(creation, placed)
            if errors:
                return (
                    False,
                    HIDE,
                    "",
                    dbc.Alert(
                        "⚠️ The scenario cannot be started — please fix the "
                        "fields in the card header.",
                        color="warning",
                    ),
                    HIDE,
                    no_update,
                    no_update,
                    queue_data,
                    globally_running,
                    _creation_error_alert(compact_creation_errors(errors)),
                )
            creation_params = build_run_params(creation)
            hours = creation_params["hours"]
            order_amount = creation_params["order_amount"]
        else:
            hours = None

        # Simulation runs v2 only; a v1 model runs via its main.py (E-022 T-0186)
        if (
            mode not in _LOAD_MODES
            and not is_v2_agent_model(agents_file)
            and not is_current_agent_model(agents_file)
        ):
            return (
                False,
                HIDE,
                "",
                dbc.Alert(V1_NOT_SUPPORTED, color="warning"),
                HIDE,
                no_update,
                no_update,
                queue_data,
                globally_running,
                "",
            )

        params = {
            "prefix": _pfx,
            "label": scenario_label,
            "timestamp": timestamp,
            "mode": mode,
            "schedule_data": schedule_data,
            "start_datetime": start_datetime,
            "hours": hours,
            "schedule_name": schedule_name,
            "factory_file": factory_file,
            "agents_file": agents_file,
            "order_amount": order_amount,
            "settings_state": settings_state,
            "scenarios_state": scenarios_state,
            "color_hex": scenario_info.get("color", "#6c757d"),
            # project specifics of schedule / KPIs (ADR 0039)
            "analytics": (project_cfg or {}).get("analytics") or {},
            # the current StateModel at click time (ADR 0026 rule 7)
            "current_ref": current_state_model.get_current_ref(),
        }
        # the column as the user sees it, read by the assistant (T-0218)
        COLUMN_INFO[_pfx] = {
            "label": scenario_label,
            "mode": mode,
            "schedule_name": schedule_name,
        }
        if mode not in _LOAD_MODES:
            params["stop_criterion"] = creation_params["stop_criterion"]
            params["time_limit_seconds"] = creation_params["time_limit_seconds"]
            params["order_source"] = creation_params["order_source"]
            params["order_notification_file"] = creation_params[
                "order_notification_file"
            ]
            params["reset_orders"] = creation_params["reset_orders"]
            params["failures"] = {
                "enabled": "on" in (fail_enabled or []),
                "seed": int(fail_seed or 0),
            }
            # the scenario of the column, built like "Save scenario" (T-0290)
            run_path = get_scenario_path(_ctx.projects_base, settings_state)
            try:
                if run_path is None:
                    raise ValueError("Select a project first.")
                from ofact_ui.modules.scenario_configurator import view as editor_view

                agent_file, agent_content = column_agent_model(run_path, agents_file)
                data, variant_agents = column_scenario_data(
                    creation,
                    scenario_label,
                    run_path,
                    editor_view.collect(
                        f"{_pfx}-ctl",
                        ctl_loaded,
                        ctl_field_ids or [],
                        ctl_field_values or [],
                        ctl_pool,
                        ctl_rows,
                    ),
                    params["failures"],
                    placed,
                    agent_file,
                    agent_content,
                )
            except (FileNotFoundError, ValueError) as error:
                return (
                    False,
                    HIDE,
                    "",
                    dbc.Alert(str(error), color="danger"),
                    HIDE,
                    no_update,
                    no_update,
                    queue_data,
                    globally_running,
                    "",
                )
            if agent_file is None or variant_agents is not None:
                # the current Agent Model or a changed Agents table runs inline
                data["agents"] = (
                    variant_agents if variant_agents is not None else agent_content
                )
            params["scenario_data"] = data
            params["scenario_base"] = str(run_path / "models" / "scenarios")

        # a different State Model in the scenario than in the dropdown only
        # warns: the dropdown decides (ADR 0050)
        mismatch = None
        if mode not in _LOAD_MODES:
            mismatch_path = get_scenario_path(_ctx.projects_base, settings_state)
            if mismatch_path is not None:
                mismatch = state_model_mismatch(
                    mismatch_path, agents_file, factory_file
                )
        mismatch_note = (
            dbc.Alert(mismatch, color="warning", className="small mt-2")
            if mismatch
            else ""
        )
        if mode not in _LOAD_MODES:
            params["changes"] = column_change_lines(
                _pfx,
                params.get("failures"),
                ctl_baseline,
                ctl_field_ids or [],
                ctl_field_values or [],
                availability_plan,
            )
            # the changes show at the info icon before "Save scenario" (T-0287)
            # the changed agent-panel fields run without saving (ADR 0050)
            from ofact_ui.modules.scenario_analytics import column_changes

            params["panel_fields"] = column_changes.changed_panel_fields(
                ctl_baseline,
                ctl_field_ids or [],
                ctl_field_values or [],
            )

        with QUEUE_LOCK:
            if SIMULATION_RUNNING:
                SIMULATION_QUEUE.append(params)
                queue_len = len(SIMULATION_QUEUE)
                running_lbl = (globally_running or {}).get("label", "another scenario")
                running_ts = (globally_running or {}).get("timestamp", "")
                wait_msg = (
                    f"Waiting... '{running_lbl}' (started {running_ts}) is running. "
                    f"You are position {queue_len} in queue."
                )
                new_queue = list(queue_data or [])
                new_queue.append(
                    {"prefix": _pfx, "timestamp": timestamp, "label": scenario_label}
                )
                _ctx.logger.info(f"[{_pfx}] ⏳ Queued at position {queue_len}")
                return (
                    False,
                    SHOW,
                    wait_msg,
                    "",
                    HIDE,
                    no_update,
                    no_update,
                    new_queue,
                    globally_running,
                    mismatch_note,
                )

            SIMULATION_RUNNING[_pfx] = True
            new_globally = {
                "prefix": _pfx,
                "label": scenario_label,
                "timestamp": timestamp,
            }
            threading.Thread(
                target=_run_simulation_thread,
                args=(_ctx, params, _cfg),
                daemon=True,
            ).start()
            _ctx.logger.info(f"[{_pfx}] 🚀 Started simulation thread")
            return (
                True,
                HIDE,
                "",
                "",
                HIDE,
                no_update,
                no_update,
                queue_data or [],
                new_globally,
                mismatch_note,
            )


# ── Running banner ─────────────────────────────────────────────────────────────


def _register_running_banner(ctx: Ctx):
    for prefix in ctx.prefixes:
        ctx.app.clientside_callback(
            """
            function(n_clicks) {
                if (n_clicks && n_clicks > 0) { return {display: 'block'}; }
                return {display: 'none'};
            }
            """,
            Output(f"{prefix}-running-banner", "style", allow_duplicate=True),
            Input(f"{prefix}-run-simulation-btn", "n_clicks"),
            prevent_initial_call=True,
        )

        @ctx.app.callback(
            Output(f"{prefix}-running-banner", "style", allow_duplicate=True),
            Input(f"{prefix}-simulation-results-store", "data"),
            Input(f"{prefix}-simulation-status", "children"),
            prevent_initial_call=True,
        )
        def hide_banner(results, status):
            return {"display": "none"}


# ── Background thread ──────────────────────────────────────────────────────────


V1_NOT_SUPPORTED = (
    "⚠️ Simulation needs a v2 scenario (YAML) as Agents Model; "
    "v1 models run via their main.py."
)

REPLAY_PLAN_NOTE = (
    "The model contains no executed ProcessExecutions: "
    "the replay shows the planned ones."
)


def load_replay_state_model(params: dict, scenario_path, deserialize) -> tuple:
    """Return the StateModel to replay, or an error message.

    Args:
        params: Run parameters; ``factory_file`` is a saved Dynamic State Model
            (stem in ``data/``) or ``CURRENT_MODEL_OPTION``, then ``current_ref``
            names the current StateModel at click time.
        scenario_path: Folder of the selected scenario.
        deserialize: Project function loading a ``.pkl`` with dynamics.

    Returns:
        ``(state_model, None)`` or ``(None, message)``.
    """
    if params["factory_file"] == current_state_model.CURRENT_MODEL_OPTION:
        state_model = current_state_model.get_current(params.get("current_ref"))
        if state_model is None:
            return None, "The current model has changed; select it again."
    else:
        pkl_path = scenario_path / "data" / f"{params['factory_file']}.pkl"
        if not pkl_path.exists():
            return None, f"Model file not found: {pkl_path.name}"
        state_model = deserialize(pkl_path, dynamics=True)
    # Replay falls back to planned ProcessExecutions (T-0178)
    if params.get("mode") == "replay" and replay_event_type(state_model) is None:
        return None, "The model contains no ProcessExecutions to replay."
    return state_model, None


def resolve_scenario_file(scenario_path: Path, agents_file: str) -> Path:
    """Find the scenario YAML wherever ADR 0035 lets it live.

    Search order (first hit wins, ADR 0035 §1 + fallback):
    ``models/scenarios/<agents_file>`` → ``models/agents/<agents_file>`` —
    both spellings (``<name>.yaml`` and ``<name>_v2.yaml``) work; a bare
    stem matches ``<stem>.yaml`` in the scenarios folder.

    Args:
        scenario_path: Folder of the selected scenario (holds ``models/``).
        agents_file: File name or stem from the Agents Model dropdown.

    Returns:
        The first existing scenario file.

    Raises:
        FileNotFoundError: nothing matched; the message names the folders.
    """
    name = str(agents_file or "").strip()
    models = scenario_path / "models"
    candidates = [
        models / "scenarios" / name,
        models / "agents" / name,
    ]
    if not name.endswith(".yaml") and not name.endswith(".yml"):
        candidates += [
            models / "scenarios" / f"{name}.yaml",
            models / "agents" / f"{name}.yaml",
        ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Scenario file {name!r} not found (looked in "
        f"models/scenarios/ and models/agents/ of {scenario_path})"
    )


def column_agent_model(
    scenario_path: Path, agents_file: str
) -> tuple[Optional[Path], Optional[dict]]:
    """The agent model of the column's Agents Model selection (T-0290).

    A scenario YAML names its agent model (ADR 0035 reference form); the
    column then works on that agent model, so the panel is compared with it
    and an unchanged panel writes no new agent model. A bare agent model or
    a version-1 monolith (inline ``agents``) is its own agent model. The
    current Agent Model has no file: its mapping runs inline.

    Args:
        scenario_path: Folder of the selected project (holds ``models/``).
        agents_file: Value of the Agents Model dropdown.

    Returns:
        ``(agent model file, its content)``; the file is None for the
        current Agent Model.

    Raises:
        FileNotFoundError: the selection or its agent model is missing.
        ScenarioConfigError: a file is no valid YAML.
    """
    if is_current_agent_model(agents_file):
        current = current_agent_model.get_current()
        if current is None:
            raise FileNotFoundError(
                "No current Agent Model: derive or save one in the "
                "Control tab (Model Generation) first."
            )
        return None, current.agents
    agent_file = resolve_scenario_file(scenario_path, agents_file)
    content = _read_scenario_yaml(agent_file) or {}
    reference = (content.get("scenario") or {}).get("agent_model")
    if reference and content.get("agents") is None:
        target = (agent_file.parent / reference).resolve()
        if not target.is_file():
            raise FileNotFoundError(
                f"Agent model of {agent_file.name} not found: {reference}"
            )
        return target, _read_scenario_yaml(target) or {}
    return agent_file, content


def column_scenario_data(
    inp: ScenarioCreationInput,
    name: str,
    scenario_path: Path,
    panel: Optional[dict],
    failures: dict,
    placed: Optional[set],
    agent_file: Optional[Path],
    agent_content: Optional[dict],
    state_model_ref: Optional[str] = None,
    variant_engine: Optional[dict] = None,
    notes: Optional[list] = None,
) -> tuple[dict, Optional[dict]]:
    """The scenario of a column, as run and "Save scenario" both use it (T-0290).

    A scenario consists of the State Model reference, the Agent Model
    reference, the simulation configuration (column parameters and agent
    panel) and the column's failures switch, which always decides
    ``engine.failures``.

    Args:
        inp: The column's input.
        name: Scenario name (the column label).
        scenario_path: Folder of the selected project.
        panel: Collected agent panel data, or None (pure column form).
        failures: ``{"enabled": bool, "seed": int}`` of the column.
        placed: Element ids the column's Use Case Template places.
        agent_file: Agent model file (:func:`column_agent_model`); None for
            the current Agent Model.
        agent_content: Its content (base of the agent model comparison).
        state_model_ref: State Model path relative to ``models/scenarios``
            overriding the selected one (a saved model variant).
        variant_engine: ``engine`` section of a saved model variant.
        notes: Optional list filled with the applied panel merge rules.

    Returns:
        ``(scenario data, changed agents)``: the agents mapping of the panel
        when it differs from the agent model, else None.

    Raises:
        ValueError: invalid input or scenario.
    """
    engine = dict(variant_engine or {})
    engine["failures"] = {
        "enabled": bool(failures.get("enabled")),
        "seed": int(failures.get("seed") or 0),
    }
    agent_ref = (
        f"../{agent_file.parent.name}/{agent_file.name}"
        if agent_file is not None
        else None
    )
    scenarios_dir = scenario_path / "models" / "scenarios"
    # the references resolve from models/scenarios, as in the saved file
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    data = scenario_yaml_from_creation(
        inp,
        name,
        agent_ref,
        scenarios_dir if agent_ref is not None else None,
        state_model_ref=state_model_ref,
        engine=engine,
        panel=panel,
        notes=notes,
        placed=placed,
    )
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        agent_variant_of,
    )

    return data, agent_variant_of(panel or {}, agent_content)


def is_v2_agent_model(agents_file) -> bool:
    """Whether the agents file is a v2 scenario YAML (ADR 0026 rule 3)."""
    return bool(agents_file) and str(agents_file).endswith(".yaml")


def _read_scenario_yaml(path: Path) -> Optional[dict]:
    """Parse a scenario / agent model YAML (None on an empty file).

    Args:
        path: The YAML file of the Agents Model dropdown selection.

    Returns:
        The parsed mapping, or None for an empty document.

    Raises:
        ScenarioConfigError: the file is not valid YAML (the same message
            ``ScenarioConfig.from_yaml`` would raise).
    """
    import yaml

    from ofact.twin.agent_control_v2.config.scenario_config import (
        ScenarioConfigError,
    )

    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ScenarioConfigError(f"invalid YAML: {error}") from None
    return content if isinstance(content, dict) else None


def is_current_agent_model(agents_file) -> bool:
    """Whether the Agents Model dropdown names the current one (no file)."""
    return agents_file == current_agent_model.CURRENT_AGENT_MODEL_OPTION


def resolve_current_state_model_save(
    scenario_path: Path,
) -> tuple[Optional[str], Optional[str]]:
    """The Static State Model stem a scenario save can reference.

    The "● Current model" dropdown entry (``CURRENT_MODEL_OPTION``) names
    the in-memory StateModel; a run injects the object from the registry
    (ADR 0026 rule 7), but a saved scenario YAML must reference a file.
    This resolver maps the entry to the Static State Model the current
    StateModel was saved to.

    Args:
        scenario_path: Folder of the selected scenario (holds ``models/``).

    Returns:
        ``(stem, None)`` on success, ``(None, error)`` when there is no
        current StateModel, it has no saved Static State Model, its file
        is gone, or it belongs to another project.
    """
    from ofact_ui.modules.scenario_configurator.logic import (
        static_state_model_file,
    )

    info = current_state_model.describe(current_state_model.get_current_ref())
    static = static_state_model_file(info.source_path if info else None)
    if static is None:
        return None, (
            "The current State Model has no saved Static State Model "
            "(models/state/<name>.xlsx) — save it in the Control tab "
            "(Model Generation) first, or select a model file."
        )
    static = Path(static).resolve()
    if not static.is_file():
        return None, f"Model file not found: {static.name}"
    if static.parents[2] != Path(scenario_path).resolve():
        return None, (
            "The current State Model was saved in another project — "
            "select a State Model of this project."
        )
    return static.stem, None


def resolve_current_agent_model_save(
    scenario_path: Path,
) -> tuple[Optional[Path], Optional[str]]:
    """The agent model file a scenario save can reference for the current one.

    The "● Current Agent Model" dropdown entry
    (``CURRENT_AGENT_MODEL_OPTION``) has no file; a run builds the
    ``ScenarioConfig`` from the registered mapping (T-0146 Part A), but a
    saved scenario YAML must reference a file. This resolver maps the
    entry to the agent model file the Control tab wrote, when there is
    one.

    Args:
        scenario_path: Folder of the selected scenario (holds ``models/``).

    Returns:
        ``(file, None)`` on success, ``(None, error)`` when there is no
        current Agent Model, it was only derived (no file), its file is
        gone, or it belongs to another project.
    """
    current = current_agent_model.get_current()
    if current is None:
        return None, (
            "No current Agent Model — derive or save one in the Control "
            "tab (Model Generation) first, or select an Agents Model."
        )
    if current.source_path is None:
        return None, (
            "The current Agent Model is not saved as a file yet — save it "
            "in the Control tab (Model Generation) first, or select an "
            "Agents Model."
        )
    agent_file = Path(current.source_path).resolve()
    if not agent_file.is_file():
        return None, f"Agent model file not found: {agent_file.name}"
    if agent_file.parents[1] != (Path(scenario_path) / "models").resolve():
        return None, (
            "The current Agent Model was saved in another project — "
            "select an Agents Model of this project."
        )
    return agent_file, None


def column_use_case(info: dict, project_cfg: dict | None) -> dict | None:
    """The column's Use Case Template of the active project config.

    Args:
        info: The column's entry of ``sa-scenarios-state-store.created``
            (its ``use_case`` field names the template, ADR 0038).
        project_cfg: ``sa-use-case-config-store`` data (the loaded
            version-2 config) — ``None`` in the standalone app or before
            a config was loaded.

    Returns:
        The Use Case Template dict, or ``None`` when the column has none
        (validation then keeps the all-required behaviour).
    """
    use_cases = (project_cfg or {}).get("use_cases") or []
    return next(
        (u for u in use_cases if u.get("id") == (info or {}).get("use_case")),
        None,
    )


def current_agent_scenario_data(current, factory_stem: str) -> dict:
    """Scenario data running the current Agent Model on a Static State Model.

    Args:
        current: The registered current Agent Model entry.
        factory_stem: Stem of the Static State Model in ``models/state``.

    Returns:
        Scenario data for ``ScenarioConfig.from_dict``.
    """
    return bare_agent_model_scenario_data(
        current.agents, current.label or factory_stem, factory_stem
    )


def bare_agent_model_scenario_data(content: dict, name: str, factory_stem: str) -> dict:
    """Scenario data running an Agent Model mapping on a Static State Model.

    ADR 0035 §1 offers bare agent model files (``order_pool`` +
    ``resource_agents`` at the top level) in the Agents Model dropdown;
    they are no scenario YAML, so the run wraps the mapping inline under
    ``agents`` with the derive defaults (release
    ``DEFAULT_RELEASE_CRITERION``, CONWIP 4, T-0281; ``ScenarioFrame``
    fills in the start; the run parameters override start and end).

    Args:
        content: The parsed agent model mapping.
        name: Scenario name (the source file stem or label).
        factory_stem: Stem of the Static State Model in ``models/state``.

    Returns:
        Scenario data for ``ScenarioConfig.from_dict``.
    """
    return {
        "scenario": {
            "name": name,
            "state_model": f"../state/{factory_stem}.xlsx",
        },
        "release": {"criterion": dict(DEFAULT_RELEASE_CRITERION)},
        "agents": content,
    }


def load_v2_state_model(path: Path, order_amount: int):
    """Load the Static State Model with integrated or generated Orders.

    Args:
        path: ``models/state/<name>.xlsx``.
        order_amount: 0 (or negative — the "existing" order source) keeps the
            Orders of the StateModel; N > 0 generates N Orders (settings as
            in the t_shirt ``main_v2.py``).

    Returns:
        The StateModel.
    """
    if order_amount <= 0:
        from ofact.twin.repository_services.persistence import (
            deserialize_state_model,
        )

        return deserialize_state_model(
            source_file_path=path, deserialization_required=True
        )
    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )
    from ofact.twin.repository_services.deserialization.order_types import OrderType

    return deserialize_state_model(
        path,
        persistence_format="xlsx",
        state_model_generation_settings={
            "order_generation_from_excel": False,
            "customer_generation_from_excel": True,
            "customer_amount": 5,
            "order_amount": order_amount,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
        deserialization_required=True,
    )


def column_change_lines(
    prefix: str,
    failures: Optional[dict],
    loaded: Optional[dict],
    field_ids: list,
    field_values: list,
    availability_plan: Optional[str] = None,
) -> list[str]:
    """Return the model changes of a column (ADR 0050).

    Args:
        prefix: Column prefix.
        failures: The column's failures switch (``{"enabled", "seed"}``).
        loaded: Scenario data of the column's agent panel.
        field_ids: Pattern ids of the agent-panel fields.
        field_values: Current texts of the agent-panel fields.
        availability_plan: The column's Availability Plan file (ADR 0053).

    Returns:
        The change lines, recorded edits first.
    """
    from ofact_ui.modules.scenario_analytics import column_changes

    return column_changes.change_lines(
        prefix, failures, loaded, field_ids, field_values, availability_plan
    )


def state_model_mismatch(
    scenario_path: Path, agents_file: Optional[str], factory_file: Optional[str]
) -> Optional[str]:
    """Name a scenario YAML that points to another State Model (ADR 0050).

    Args:
        scenario_path: Folder of the selected project.
        agents_file: Scenario selection of the column (file name or stem).
        factory_file: State Model stem of the column's dropdown.

    Returns:
        The warning text, or ``None`` when both agree, when the column runs
        the current model or a current Agent Model, or when the scenario
        names no State Model.
    """
    if (
        not agents_file
        or not factory_file
        or factory_file == current_state_model.CURRENT_MODEL_OPTION
        or is_current_agent_model(agents_file)
    ):
        return None
    try:
        content = _read_scenario_yaml(resolve_scenario_file(scenario_path, agents_file))
    except Exception:  # noqa: BLE001 — a warning never blocks the run
        return None
    named = ((content or {}).get("scenario") or {}).get("state_model")
    if not named or Path(str(named)).stem == factory_file:
        return None
    return (
        f"The scenario {Path(str(agents_file)).stem!r} names the State Model "
        f"{Path(str(named)).stem!r}, but this column runs {factory_file!r} "
        "(the dropdown decides)."
    )


def copy_state_model(state_model):
    """Return an independent copy of a StateModel (pickle round trip, ADR 0050).

    A run mutates the model it simulates; the registered current model and
    the column models stay as they were.

    Args:
        state_model: The StateModel to copy.

    Returns:
        A new StateModel object with the same content.
    """
    import pickle
    import tempfile

    from ofact.twin.state_model.entities import StationaryResource
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.state_model.process_models import set_time_factors

    try:
        # the C pickler in memory: ~0.1 s instead of ~2 s with dill to a file
        copied = pickle.loads(pickle.dumps(state_model, pickle.HIGHEST_PROTOCOL))
    except (pickle.PicklingError, TypeError, AttributeError):
        # content only dill can serialise (e.g. lambdas): the former way
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "run_copy.pkl"
            state_model.to_pickle(path)
            return StateModel.from_pickle(path)
    # as StateModel.from_pickle: the time factors of the copied entity types
    for resource in copied.get_all_resources():
        set_time_factors(
            resource.entity_type,
            isinstance(resource, StationaryResource),
            resource.get_performance(),
        )
    return copied


def with_panel_fields(config, fields: Optional[dict]):
    """Write the changed agent-panel fields into the run config (ADR 0050).

    Args:
        config: The ScenarioConfig of the run.
        fields: Dotted path → text of the changed panel fields, or ``None``.

    Returns:
        The config with the fields applied; unchanged without fields.

    Raises:
        ScenarioConfigError: a field value is invalid for the scenario.
    """
    if not fields:
        return config
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
    from ofact_ui.modules.scenario_configurator import logic as editor_logic

    data = editor_logic.apply_fields(config.to_dict(), fields)
    return ScenarioConfig.from_dict(data, base_path=config.base_path)


def with_failures_switch(config, failures: Optional[dict]):
    """Apply the column's failures switch to the run config (ADR 0050).

    Args:
        config: The ScenarioConfig of the run.
        failures: ``{"enabled": bool, "seed": int}`` from the column, or
            ``None`` (no switch on the column).

    Returns:
        The config with ``failures`` enabled and seeded when the switch is
        on; otherwise unchanged, so a saved variant keeps its own section.
    """
    if not failures or not failures.get("enabled"):
        return config
    from ofact.twin.agent_control_v2.config.scenario_config import FailureSettings

    return dataclasses.replace(
        config,
        failures=FailureSettings(enabled=True, seed=int(failures.get("seed") or 0)),
    )


def _edited_column_model(prefix: Optional[str]):
    """The column model with unsaved edits, or None (ADR 0050)."""
    from ofact_ui.modules.scenario_analytics.layouts.resource_duplication import (
        edited_column_model,
    )

    return edited_column_model(prefix)


def run_v2_simulation(
    params: dict, scenario_path: Path, adapt: Optional[Callable] = None
) -> tuple:
    """Run a v2 simulation from the UI parameters (ADR 0026 rule 3).

    Args:
        params: Run parameters: ``agents_file`` (scenario YAML —
            ``models/scenarios/`` first, then ``models/agents/``,
            ADR 0035; or ``CURRENT_AGENT_MODEL_OPTION`` to run the Agent
            Model registered by the Control tab), ``factory_file``
            (stem in ``models/state``, or ``CURRENT_MODEL_OPTION`` to run
            the StateModel registered as current — no file needed,
            ADR 0026 rule 7), ``order_amount``, ``start_datetime`` and
            ``hours``, plus the Scenario Creation keys ``stop_criterion``
            (``time_limit`` or ``order_count``) and ``time_limit_seconds``.
        scenario_path: Folder of the selected scenario.
        adapt: Optional ``adapt(state_model, config) -> config`` called after loading
            and before the run, e.g. to apply a proposal to a scratch variant
            (E-024 T-0222).

    Returns:
        ``(simulated StateModel, warnings)``.

    Raises:
        FileNotFoundError: the Static State Model or the scenario YAML
            does not exist.
        ScenarioConfigError: the scenario YAML is invalid.
    """
    from ofact.twin.agent_control_v2.config.scenario_config import (
        ScenarioConfig,
        ScenarioEnd,
    )

    column_config = params.get("scenario_data") is not None
    if column_config:
        # the column's scenario, built like "Save scenario" (T-0290)
        config = ScenarioConfig.from_dict(
            params["scenario_data"], base_path=Path(params["scenario_base"])
        )
    elif is_current_agent_model(params["agents_file"]):
        current = current_agent_model.get_current()
        if current is None:
            raise FileNotFoundError(
                "No current Agent Model: derive or save one in the "
                "Control tab (Model Generation) first."
            )
        config = ScenarioConfig.from_dict(
            current_agent_scenario_data(current, str(params["factory_file"]))
        )
    else:
        agent_file = resolve_scenario_file(scenario_path, params["agents_file"])
        content = _read_scenario_yaml(agent_file)
        if content and set(content) <= {"order_pool", "resource_agents"}:
            # A bare agent model file (ADR 0035 §1 search order): no
            # scenario YAML — run it like the current Agent Model, inline.
            config = ScenarioConfig.from_dict(
                bare_agent_model_scenario_data(
                    content, agent_file.stem, str(params["factory_file"])
                )
            )
        else:
            config = ScenarioConfig.from_file(agent_file)
    if params["factory_file"] == current_state_model.CURRENT_MODEL_OPTION:
        # The current StateModel comes from the registry — no file is read,
        # so an unsaved model runs too (ADR 0026 rule 7). The config's
        # model path stays a placeholder: the object is injected below,
        # ``ScenarioSimulation.build`` loads only when it is absent.
        state_model = current_state_model.get_current(params.get("current_ref"))
        if state_model is None:
            raise FileNotFoundError(
                "No current State Model: load or generate one first — "
                "or select it again, it has changed."
            )
        if int(params.get("order_amount") or 0) > 0:
            # Order generation happens during deserialization of a file;
            # the registered object carries its own Orders.
            raise FileNotFoundError(
                "Generated orders need a saved State Model: save the "
                "current model (models/state) and select its file, or "
                "use the 'existing' order source."
            )
        # a run never simulates the registered object (ADR 0050)
        state_model = copy_state_model(state_model)
    elif (edited := _edited_column_model(params.get("prefix"))) is not None:
        order_amount = int(params.get("order_amount") or 0)
        saved = saved_model(params.get("prefix"))
        if order_amount > 0 and saved is not None:
            # generated Orders need a file: the variant the column's last
            # "Save scenario" wrote carries its model changes (T-0280)
            state_model = load_v2_state_model(saved, order_amount)
        elif order_amount > 0:
            raise ValueError(
                "This column has model changes that are not saved yet: save "
                "the scenario first, or choose the 'existing' order source."
            )
        else:
            # the column's edits run on the Orders of the State Model (ADR 0050)
            state_model = copy_state_model(edited)
    else:
        state_model_path = (
            scenario_path / "models" / "state" / f"{params['factory_file']}.xlsx"
        )
        if not state_model_path.exists():
            raise FileNotFoundError(
                f"Static State Model not found: {state_model_path.name}"
            )
        state_model = load_v2_state_model(
            state_model_path, int(params.get("order_amount") or 0)
        )

    if params.get("reset_orders"):
        # The Orders of a historical model carry their executed past; the
        # Order Pool Agent would skip them. The toggle rolls them back so
        # the run plans fresh ProcessExecutions (never for Replay).
        from ofact.twin.agent_control_v2.utils.order_reset import (
            reset_orders_for_release,
        )

        reset_orders_for_release(state_model)

    if adapt is not None:
        config = adapt(state_model, config)

    if column_config:
        # panel, failures switch, stopping criterion and start are part of it
        return _run_config(config, state_model, params)
    config = with_panel_fields(config, params.get("panel_fields"))
    config = with_failures_switch(config, params.get("failures"))

    # Stopping criterion (Scenario Creation screen): the active one wins.
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        STOP_CRITERIA_WITH_ORDERS,
        STOP_CRITERION_ORDERS,
        STOP_CRITERION_TIME,
    )

    stop = params.get("stop_criterion") or STOP_CRITERION_TIME
    if stop in STOP_CRITERIA_WITH_ORDERS:
        # The OPA releases at most the order count (max_released_orders). A
        # termination set in the agent panel wins, as on save (ADR 0039 step 5a).
        panel_termination = any(
            path.startswith("release.termination")
            for path in params.get("panel_fields") or {}
        )
        if not panel_termination:
            release = dataclasses.replace(
                config.release,
                termination=dataclasses.replace(
                    config.release.termination,
                    max_released_orders=int(abs(int(params.get("order_amount") or 0))),
                ),
            )
            config = dataclasses.replace(config, release=release)
    if stop == STOP_CRITERION_ORDERS:
        # the run ends when all released orders are finished
        end = ScenarioEnd(all_orders_finished=True)
    else:
        seconds = params.get("time_limit_seconds")
        if seconds:
            end = ScenarioEnd(time_limit=timedelta(seconds=float(seconds)))
        else:
            end = ScenarioEnd(time_limit=timedelta(hours=float(params["hours"])))

    # A start the Use Case Template does not place keeps the scenario
    # file's start (or the ScenarioFrame now() default)
    start = (
        datetime.fromisoformat(params["start_datetime"])
        if params.get("start_datetime")
        else config.scenario.start
    )
    scenario = dataclasses.replace(
        config.scenario,
        start=start,
        end=end,
    )
    return _run_config(
        dataclasses.replace(config, scenario=scenario), state_model, params
    )


def _static_resource_name(resource) -> Optional[str]:
    names = (getattr(resource, "external_identifications", None) or {}).get(
        "static_model"
    )
    return str(names[0]).lstrip("_") if names else None


def join_resources_without_agent(
    agents: AgentModel, resources: list, processes: list
) -> tuple[AgentModel, list[str]]:
    """Give resources without a ResourceAgent the agent of their Entity Type (T-0327).

    A resource added in a scenario column (e.g. a second DTG printer) is not in
    the agent model file of the column; without an agent the Orders sent to it
    hang. It joins the agent owning resources of the same Entity Type. A
    resource that is main resource of a Process and finds no such agent stays
    without one and is named in a warning.

    Args:
        agents: The agent model of the run.
        resources: All resources of the StateModel.
        processes: All Processes of the StateModel.

    Returns:
        The completed agent model and one note per joined or agentless resource.
    """
    owned = {
        name.lstrip("_") for spec in agents.resource_agents for name in spec.resources
    }
    by_name = {_static_resource_name(r): r for r in resources}
    agent_of_type = {}
    for spec in agents.resource_agents:
        for name in spec.resources:
            resource = by_name.get(name.lstrip("_"))
            if resource is not None:
                agent_of_type.setdefault(resource.entity_type, spec.name)
    main_types = {
        entity_type
        for process in processes
        for group in process.get_resource_groups()
        for entity_type in group.main_resources
    }
    added: dict[str, list[str]] = {}
    notes = []
    for name, resource in by_name.items():
        if name is None or name in owned:
            continue
        agent = agent_of_type.get(resource.entity_type)
        if agent is not None:
            added.setdefault(agent, []).append(name)
            notes.append(f"{name} joins {agent} (same Entity Type)")
        elif resource.entity_type in main_types:
            notes.append(f"{name} has no Resource Agent: its Processes cannot run")
    if not added:
        return agents, notes
    specs = tuple(
        dataclasses.replace(spec, resources=(*spec.resources, *added[spec.name]))
        if spec.name in added
        else spec
        for spec in agents.resource_agents
    )
    return dataclasses.replace(agents, resource_agents=specs), notes


def _run_config(config, state_model, params: dict) -> tuple:
    """Run *config* on *state_model* with live progress (ADR 0026 rule 3).

    Args:
        config: The complete ScenarioConfig of the run.
        state_model: The StateModel to simulate (mutated).
        params: Run parameters (``prefix`` for the progress banner,
            ``order_source`` / ``order_notification_file`` for the warning).

    Returns:
        ``(simulated StateModel, warnings)``.
    """
    from ofact.twin.agent_control_v2.simulate import ScenarioSimulation

    start, end = config.scenario.start, config.scenario.end
    agents, agent_notes = join_resources_without_agent(
        config.agents,
        state_model.get_all_resources(),
        state_model.get_all_processes(),
    )
    config = dataclasses.replace(config, agents=agents)
    simulation = ScenarioSimulation(config, state_model)
    prefix = params.get("prefix")
    if prefix:  # live progress in the running banner (T-0208)
        progress.track(
            prefix,
            simulation,
            end_time=start + end.time_limit if end.time_limit else None,
        )
    try:
        run = simulation.run()
    finally:
        if prefix:
            progress.untrack(prefix)
    warnings = agent_notes + list(run.warnings)
    if (params.get("order_source") or "") == "existing":
        # The orders integrated in the State Model run; the order
        # notifications file is not loaded yet (no mapping Avisierungen →
        # Order exists — see E-018 open gap).
        warnings.append(
            "Order source 'existing' uses the orders integrated in the "
            "State Model; the order notifications file "
            f"{params.get('order_notification_file')!r} is not loaded yet."
        )
    return run.state_model, warnings


def _run_simulation_thread(ctx: Ctx, params: dict, sim_cfg: dict):
    prefix = params["prefix"]
    label = params["label"]

    try:
        ctx.logger.info(f"[{prefix}] 🔄 Thread started")

        scenario_path = get_scenario_path(ctx.projects_base, params["settings_state"])
        if scenario_path is None:
            SIMULATION_ERRORS[prefix] = "No project selected."
            return

        is_valid, missing = validate_project_structure(scenario_path, ctx.config)
        if not is_valid:
            SIMULATION_ERRORS[prefix] = f"Missing: {', '.join(missing)}"
            return

        mode = params.get("mode", "simulation")

        if mode in _LOAD_MODES:
            state_model, error = load_replay_state_model(
                params, scenario_path, ctx.funcs["deserialize_model"]
            )
            if error:
                SIMULATION_ERRORS[prefix] = error
                return
            ctx.logger.info(f"[{prefix}] 📂 State model loaded")
        elif is_v2_agent_model(params.get("agents_file")) or is_current_agent_model(
            params.get("agents_file")
        ):
            state_model, warnings = run_v2_simulation(params, scenario_path)
            for warning in warnings:
                ctx.logger.warning(f"[{prefix}] v2: {warning}")
        else:
            SIMULATION_ERRORS[prefix] = V1_NOT_SUPPORTED
            return

        STATE_MODELS[prefix] = state_model
        # how the column was run, so a variant can be simulated alike (T-0222)
        COLUMN_INFO.setdefault(prefix, {}).update(
            {"params": dict(params), "scenario_path": scenario_path}
        )
        prepare_scenario(prefix, state_model, mode, ctx.logger)

        # A Replay of a model without executed ProcessExecutions shows the plan
        plan_replay = mode == "replay" and (
            replay_event_type(state_model) is ProcessExecutionTypes.PLAN
        )
        event_type = "PLAN" if plan_replay else "ACTUAL"
        # General schedule / KPI functions with the project specifics (ADR 0039)
        analytics = params.get("analytics") or {}
        shown_resources = analytics.get("shown_resources") or None
        schedule_df = scenario_kpis.get_schedule_dataframe(
            scenario_kpis.get_schedule(
                state_model,
                reference_resource_types=analytics.get("reference_resource_types")
                or None,
                shown_resources=shown_resources,
                relevant_processes=analytics.get("relevant_processes") or None,
                event_type=event_type,
            ),
            event_type=event_type,
        )
        if not isinstance(schedule_df, pd.DataFrame):
            schedule_df = pd.DataFrame(
                columns=["resource", "activity", "start", "end", "duration"]
            )

        utilization_dict = scenario_kpis.create_utilization_chart(
            state_model, shown_resources=shown_resources, event_type=event_type
        ).to_dict("records")

        actual_hours = (
            float(schedule_df["duration"].sum())
            if not schedule_df.empty and "duration" in schedule_df.columns
            else 0.0
        )
        planned_hours = 0.0
        plan_executions = state_model.get_process_executions_list(
            event_type=ProcessExecutionTypes.PLAN
        )
        for pe in plan_executions:
            if pe.executed_start_time is not None and pe.executed_end_time is not None:
                num_resources = len(pe.resources_used) if pe.resources_used else 1
                planned_hours += (
                    (pe.executed_end_time - pe.executed_start_time).total_seconds()
                    / 3600
                    * num_resources
                )
        if planned_hours == 0.0 and not schedule_df.empty:
            period_hours = (
                schedule_df["end"].max() - schedule_df["start"].min()
            ).total_seconds() / 3600
            planned_hours = period_hours * schedule_df["resource"].nunique()

        delivery = scenario_kpis.get_delivery_reliability(state_model)
        reliabilities = scenario_kpis.get_delivery_reliabilities(state_model)
        orders_done = scenario_kpis.get_order_finished(state_model)
        total_ord = len(state_model.get_orders())
        efficiency = actual_hours / planned_hours * 100 if planned_hours else 0.0

        SIMULATION_RESULTS[prefix] = {
            "schedule": serialize_schedule(schedule_df),
            "utilization": utilization_dict,
            "actual_hours": actual_hours,
            "planned_hours": planned_hours,
            "efficiency": efficiency,
            "delivery_reliability": delivery,
            # T-0326: share and "on time / Orders" of finished and relevant Orders
            "delivery_reliability_finished": reliabilities.finished_share,
            "delivery_reliability_relevant": reliabilities.relevant_share,
            "delivery_on_time_finished": reliabilities.on_time_finished,
            "orders_delivered": reliabilities.finished,
            "delivery_on_time_relevant": reliabilities.on_time_relevant,
            "orders_relevant": reliabilities.relevant,
            "orders_finished": orders_done,
            "total_orders": total_ord,
            "schedule_name": params["schedule_name"],
            "start_datetime": params["start_datetime"],
            "hours": params["hours"],
            "color_hex": params.get("color_hex", "#6c757d"),
            # model changes of the column at run start (ADR 0050)
            "changes": list(params.get("changes") or []),
            "mode": mode,
            "label": label,
            "replay_note": REPLAY_PLAN_NOTE if plan_replay else "",
        }
        ctx.logger.info(f"[{prefix}] ✅ Done — {orders_done}/{total_ord} orders")

    except Exception as e:
        import traceback

        ctx.logger.exception(f"[{prefix}] ❌ Thread error")
        SIMULATION_ERRORS[prefix] = f"{e}\n{traceback.format_exc()}"

    finally:
        with QUEUE_LOCK:
            SIMULATION_RUNNING.pop(prefix, None)
            ctx.logger.info(f"[{prefix}] Queue check — {len(SIMULATION_QUEUE)} waiting")
            if SIMULATION_QUEUE:
                next_params = SIMULATION_QUEUE.pop(0)
                next_prefix = next_params["prefix"]
                SIMULATION_RUNNING[next_prefix] = True
                ctx.logger.info(f"Auto-starting next: [{next_prefix}]")
                threading.Thread(
                    target=_run_simulation_thread,
                    args=(ctx, next_params, sim_cfg),
                    daemon=True,
                ).start()


# ── Poll callback (store-only) ─────────────────────────────────────────────────


def _register_poll_callback(ctx: Ctx):
    prefixes = ctx.prefixes

    @ctx.app.callback(
        [
            Output(f"{p}-simulation-results-store", "data", allow_duplicate=True)
            for p in prefixes
        ]
        + [
            Output(f"{p}-simulation-running-store", "data", allow_duplicate=True)
            for p in prefixes
        ]
        + [Output("sa-globally-running-store", "data", allow_duplicate=True)]
        + [Output("sa-simulation-queue-store", "data", allow_duplicate=True)],
        Input("sa-simulation-poll-interval", "n_intervals"),
        [State(f"{p}-simulation-results-store", "data") for p in prefixes],
        State("sa-globally-running-store", "data"),
        State("sa-simulation-queue-store", "data"),
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def poll_results(n, *args, _ctx=ctx):
        try:
            n_p = len(prefixes)
            globally_running = args[n_p] or {}
            queue_data = args[n_p + 1] or []
            scenarios_state = args[n_p + 2] or {}
            created = scenarios_state.get("created", {})

            results_out = [no_update] * n_p
            running_out = [no_update] * n_p
            new_globally = no_update
            new_queue = no_update
            changed = False

            for i, p in enumerate(prefixes):
                if p in SIMULATION_RESULTS:
                    results = SIMULATION_RESULTS.pop(p)
                    results_out[i] = results
                    running_out[i] = False
                    if (globally_running or {}).get("prefix") == p:
                        new_globally = None
                    changed = True

                elif p in SIMULATION_ERRORS:
                    error = SIMULATION_ERRORS.pop(p)
                    lbl = created.get(p, {}).get("label", p.upper())
                    results_out[i] = {"error": error, "label": lbl}
                    running_out[i] = False
                    if (globally_running or {}).get("prefix") == p:
                        new_globally = None
                    changed = True

                elif p in [q.get("prefix") for q in SIMULATION_QUEUE]:
                    if p in SIMULATION_RUNNING:
                        running_out[i] = True
                    changed = True

                elif p in SIMULATION_RUNNING and p not in SIMULATION_RESULTS:
                    running_out[i] = True
                    lbl = created.get(p, {}).get("label", p.upper())
                    new_globally = {
                        "prefix": p,
                        "label": lbl,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                    }
                    new_queue = [q for q in queue_data if q.get("prefix") != p]
                    changed = True

            if not changed:
                raise PreventUpdate

            return (*results_out, *running_out, new_globally, new_queue)

        except PreventUpdate:
            raise
        except Exception as e:
            _ctx.logger.error(f"Poll callback error: {e}")
            raise PreventUpdate


# ── Poll UI (per-prefix lazy components) ────────────────────────────────────────


def run_button_color(results: Optional[dict], is_running: bool) -> object:
    """Colour of "Start Simulation": red after a failed run (T-0287).

    Args:
        results: Content of ``<prefix>-simulation-results-store``.
        is_running: Content of ``<prefix>-simulation-running-store``.

    Returns:
        ``"danger"`` after a failed run, ``"success"`` after a successful
        one or while a new run starts; ``no_update`` before the first run.
    """
    if is_running:
        return "success"
    if not results:
        return no_update
    return "danger" if "error" in results else "success"


def _register_run_button_color(ctx: Ctx, prefix: str):
    @ctx.app.callback(
        Output(f"{prefix}-run-simulation-btn", "color"),
        Input(f"{prefix}-simulation-results-store", "data"),
        Input(f"{prefix}-simulation-running-store", "data"),
        prevent_initial_call=True,
    )
    def color(results, is_running):
        value = run_button_color(results, bool(is_running))
        if value is no_update:
            raise PreventUpdate
        return value


def _register_poll_ui(ctx: Ctx, prefix: str):
    @ctx.app.callback(
        Output(f"{prefix}-running-banner", "style", allow_duplicate=True),
        Output(f"{prefix}-waiting-banner", "style", allow_duplicate=True),
        Output(f"{prefix}-waiting-msg", "children", allow_duplicate=True),
        Output(f"{prefix}-simulation-status", "children", allow_duplicate=True),
        Output(f"{prefix}-results-section", "style", allow_duplicate=True),
        Output(f"{prefix}-scenario-intro", "children", allow_duplicate=True),
        Output(f"{prefix}-scenario-intro", "style", allow_duplicate=True),
        Input(f"{prefix}-col", "children"),
        Input(f"{prefix}-simulation-results-store", "data"),
        Input(f"{prefix}-simulation-running-store", "data"),
        Input("sa-globally-running-store", "data"),
        Input("sa-simulation-queue-store", "data"),
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def update_ui(
        col_children,
        results,
        is_running,
        globally_running,
        queue_data,
        scenarios_state,
        _pfx=prefix,
        _ctx=ctx,
    ):
        if not col_children:
            raise PreventUpdate

        SHOW = {"display": "block"}
        HIDE = {"display": "none"}
        created = (scenarios_state or {}).get("created", {})
        lbl = created.get(_pfx, {}).get("label", _pfx.upper())

        if is_running:
            return (SHOW, HIDE, "", no_update, HIDE, no_update, no_update)

        if results and "error" not in results:
            # no success bar: the summary line shows the result figures and
            # the info icon before "Save scenario" the changes (T-0287)
            return (HIDE, HIDE, "", "", SHOW, _build_intro(results), SHOW)

        if results and "error" in results:
            error = results["error"]
            err_lbl = results.get("label", lbl)
            status = dbc.Alert(
                [
                    html.I(className="fas fa-times-circle me-2"),
                    f"❌ [{err_lbl}] Error: {error[:100]}...",
                ],
                color="danger",
            )
            return (HIDE, HIDE, "", status, HIDE, no_update, no_update)

        queue_entry = next(
            (q for q in (queue_data or []) if q.get("prefix") == _pfx), None
        )
        if queue_entry:
            pos = next(
                (
                    idx + 1
                    for idx, q in enumerate(queue_data or [])
                    if q.get("prefix") == _pfx
                ),
                1,
            )
            running_lbl = (globally_running or {}).get("label", "a scenario")
            running_ts = (globally_running or {}).get("timestamp", "")
            wait_msg = (
                f"'{running_lbl}' (started {running_ts}) is running. "
                f"You are position {pos} in queue."
            )
            return (HIDE, SHOW, wait_msg, no_update, HIDE, no_update, no_update)

        raise PreventUpdate
