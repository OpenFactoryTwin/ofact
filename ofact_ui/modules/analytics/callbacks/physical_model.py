# This file was developed with AI assistance.
"""This file is the physical_model callback wiring of the analytics plugin.

Every scenario launcher — combined app and SA standalone alike — opens
the ONE shared ``sa-physical-model-modal`` whose body hosts the React
factory_visualization microfrontend (ADR 0016). Opening it for a scenario
copies that scenario's replay events into the shared replay singleton
(``share_scenario``) and re-sends its resources as a fresh ``state:init``
into the bridge mirror store, so the single iframe renders the chosen
scenario (single FV instance per route, ADR 0003).

Usage example:
    from ofact_ui.modules.shared.callback_factory import CallbackFactory

    physical_model.register(factory.ctx)
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

import dash_bootstrap_components as dbc
from dash import Input, Output, State, ctx as dash_ctx, no_update
from dash.exceptions import PreventUpdate

from ofact.twin.repository_services.serialization.event_log import write_event_log
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact_ui.modules.factory_visualization import bridge
from ofact_ui.modules.shared.helpers import get_scenario_path
from ofact_ui.modules.shared.replay_instance import get_replay
from modules.shared.context import Ctx

from .runtime import PHYSICAL_RESOURCES, STATE_MODELS

_EVENT_TYPE = {
    "simulation": ProcessExecutionTypes.ACTUAL,
    "replay": ProcessExecutionTypes.ACTUAL,
    "plan_validation": ProcessExecutionTypes.PLAN,
}


def replay_event_type(state_model) -> ProcessExecutionTypes | None:
    """Event type a Replay shows (T-0178).

    The executed ProcessExecutions if the model has any, otherwise the planned
    ones (e.g. a data-driven generated model).

    Args:
        state_model: The StateModel to replay.

    Returns:
        ``ACTUAL``, ``PLAN``, or None without ProcessExecutions.
    """
    for event_type in (ProcessExecutionTypes.ACTUAL, ProcessExecutionTypes.PLAN):
        if state_model.get_process_executions_list(event_type=event_type):
            return event_type
    return None


def prepare_scenario(prefix: str, state_model, mode: str, logger) -> None:
    """Extract one scenario's resources and initialize its replay."""
    resources = bridge.extract_resources(state_model)
    PHYSICAL_RESOURCES[prefix] = resources

    event_type = _EVENT_TYPE.get(mode, ProcessExecutionTypes.ACTUAL)
    if mode == "replay":
        event_type = replay_event_type(state_model) or event_type
    replay = get_replay(prefix)
    replay.initialize(state_model.get_process_executions_list(), event_type=event_type)
    start, end = replay.time_bounds
    logger.info(
        f"[{prefix}] 🏭 Physical model — "
        f"{len(resources['stationary'])} stationary, "
        f"{len(resources['moving'])} moving, "
        f"{len(replay._events)} events ({start} → {end})"
    )


def share_scenario(prefix: str) -> None:
    """Point the shared FV replay singleton at one scenario's event data.

    The factory_visualization playback callbacks read the empty-prefix
    singleton (``get_replay("")``); this copies the scenario's prepared
    process executions and events over, so the shared iframe animates
    the scenario whose popup was opened last. ``_cursor`` resets so
    playback starts at the beginning of the event stream.
    """
    replay = get_replay(prefix)
    shared = get_replay("")
    shared._process_executions = list(replay._process_executions)
    shared._replay_table = replay._replay_table
    shared._events = list(replay._events)
    shared._cursor = 0


_ANIM_ZERO = {"elapsed_s": 0.0, "progress": 0.0, "current": None}
_EMPTY_SNAPSHOT = {"stationary": [], "moving": []}


def open_outputs(label: str, resources: dict | None) -> tuple:
    """Build the shared modal's six outputs for one launcher open.

    Reference behaviour is the Model Generation Layout sub-tab: the click
    always reacts. With *resources* the scenario's snapshot rides the
    ``state:init``; without them an explicit empty snapshot is sent so the
    React view opens deterministically empty (overriding any stashed
    previous scenario on the client) while ``fv-status`` reports
    ``0 + 0 resources``.

    Usage example:
        outputs = open_outputs("S1", PHYSICAL_RESOURCES.get("sa-s1"))
    """
    suffix = "" if resources else " — no data, run the scenario first"
    snapshot = (
        {"stationary": resources["stationary"], "moving": resources["moving"]}
        if resources
        else _EMPTY_SNAPSHOT
    )
    return (
        True,
        f"Process Visualization — {label}{suffix}",
        {
            "type": "state:init",
            "payload": {"stateModelRef": "", "snapshot": snapshot},
        },
        _ANIM_ZERO,
        True,
        "",
    )


def register(ctx: Ctx) -> None:
    """Register the shared-modal callbacks on *ctx*'s app.

    Identical in the combined app and the SA standalone wrapper: both
    build the ONE shared modal plus wrap-only launcher buttons. The
    launcher is visible from scenario creation onwards (Model Generation
    Layout sub-tab parity), so there is no visibility gating any more.
    """
    prefixes = ctx.prefixes

    _register_fv_modal(ctx, prefixes)
    for prefix in prefixes:
        _register_export_ocel(ctx, prefix)


# ── OCEL export (ADR 0042) ───────────────────────────────────────────────────


def export_ocel(
    prefix: str,
    scenario_path: Optional[Path],
    info: Optional[dict],
    now: Optional[datetime] = None,
) -> dbc.Alert:
    """Write the OCEL of one scenario column into the project (ADR 0042).

    Args:
        prefix: Prefix of the scenario column (e.g. ``sa-s1``).
        scenario_path: Folder of the selected project, None without project.
        info: The column's entry of ``sa-scenarios-state-store.created``.
        now: Time stamp of the target folder; defaults to the current time.

    Returns:
        An alert naming the written files, or why nothing was written.
    """
    state_model = STATE_MODELS.get(prefix)
    if state_model is None:
        return dbc.Alert("No data — run the scenario first.", color="warning")
    if scenario_path is None:
        return dbc.Alert("No project selected.", color="warning")
    mode = (info or {}).get("mode", "simulation")
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    column = prefix.removeprefix("sa-")
    target = Path(scenario_path) / "data" / "ocel" / f"{column}_{mode}_{stamp}"
    try:
        orders_file, executions_file, event_type = write_event_log(state_model, target)
    except (ValueError, FileExistsError) as error:
        return dbc.Alert(str(error), color="danger")
    plan_hint = (
        " — planned ProcessExecutions (no executed ones in this model)"
        if event_type is ProcessExecutionTypes.PLAN
        else ""
    )
    return dbc.Alert(
        f"OCEL exported{plan_hint}: {orders_file}, {executions_file}",
        color="success",
    )


def _register_export_ocel(ctx: Ctx, prefix: str) -> None:
    @ctx.app.callback(
        Output(f"{prefix}-export-ocel-status", "children"),
        Input(f"{prefix}-export-ocel-btn", "n_clicks"),
        State("sa-settings-state-store", "data"),
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def export_ocel_clicked(clicks, settings_state, scenarios_state, _ctx=ctx):
        # The renderer fires n_clicks=0 once per mounted button; only clicks count
        if not isinstance(clicks, int) or clicks < 1:
            raise PreventUpdate
        info = ((scenarios_state or {}).get("created") or {}).get(prefix)
        return export_ocel(
            prefix, get_scenario_path(_ctx.projects_base, settings_state), info
        )


# ── Shared FV modal — single writer ──────────────────────────────────────────


def _register_fv_modal(ctx: Ctx, prefixes):
    """Open/close the ONE shared React physical-model popup.

    One callback for all launcher buttons + the close button. Every open
    hands the clicked scenario's replay to the shared singleton
    (``share_scenario``), re-sends its resources as ``state:init`` into
    the bridge mirror and stops leftover playback from a previously open
    scenario (animation store, tick interval, sim clock) with duplicate
    writes alongside the factory_visualization callbacks.

    Launcher inputs are ``allow_optional`` because only created scenarios
    render launcher buttons; a plain aggregated Input for a prefix whose
    button is absent makes the renderer abort the click client-side with
    a ReferenceError before any request reaches the server (E-003
    defect 4, run-16).

    Opening additionally requires a real click: the scenario column
    mounts the launcher button with ``n_clicks=0``, and dash_renderer
    dispatches a watched callback once for every dynamically added
    component even with ``prevent_initial_call=True``, which only
    covers app load. Left unguarded the modal popped open at scenario
    creation, i.e. on mode selection (E-003 run-17); the mount
    dispatch is now filtered out and only ``n_clicks >= 1`` opens.
    """
    suffix = "-open-physical-btn"

    @ctx.app.callback(
        Output("sa-physical-model-modal", "is_open"),
        Output("sa-physical-model-title", "children"),
        Output("fv-react-state-mirror", "data", allow_duplicate=True),
        Output("fv-anim-store", "data", allow_duplicate=True),
        Output("fv-anim-interval", "disabled", allow_duplicate=True),
        Output("fv-sim-clock", "children", allow_duplicate=True),
        *[
            Input(f"{p}-open-physical-btn", "n_clicks", allow_optional=True)
            for p in prefixes
        ],
        Input("sa-physical-model-close", "n_clicks"),
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def toggle_fv_modal(*args, _ctx=ctx, _prefixes=prefixes, _suffix=suffix):
        state = args[-1]
        triggered = dash_ctx.triggered_id

        if triggered == "sa-physical-model-close":
            return False, no_update, no_update, no_update, no_update, no_update

        if not isinstance(triggered, str) or not triggered.endswith(_suffix):
            raise PreventUpdate
        prefix = triggered[: -len(_suffix)]
        if prefix not in _prefixes:
            raise PreventUpdate

        # The renderer fires n_clicks=0 (initial value, not a click) once per
        # dynamically mounted launcher button — a real click counts >= 1
        clicks = args[_prefixes.index(prefix)]
        if not isinstance(clicks, int) or clicks < 1:
            raise PreventUpdate

        resources = PHYSICAL_RESOURCES.get(prefix)
        if resources is None:
            _ctx.logger.info(
                f"[{prefix}] 🏭 Process Visualization — no simulation data "
                "prepared in this server session, opening the no-data view"
            )
        else:
            share_scenario(prefix)

        label = (state or {}).get("created", {}).get(prefix, {}).get(
            "label"
        ) or prefix.upper()
        return open_outputs(label, resources)
