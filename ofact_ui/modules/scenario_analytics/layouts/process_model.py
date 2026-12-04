# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the process model panel of the Scenario Analytics page (E-019 T-0156).

In each scenario column, next to the duplication and failure panels: select a
ValueAddedProcess and apply one of the six editing operations of the Manually page
(successors / predecessor alternative groups) on the column model. The operations
are the pure functions of ``manual_model_generation.process_editing`` (no copy).
An alternative resource (T-0279) lets a Process also run on another resource
(ADR 0043 kind ``alternative_resource``).

Usage example:
    from ofact_ui.modules.scenario_analytics.layouts.process_model import (
        process_panel,
    )

    layout = html.Div([process_panel("sa-s1")])
"""

from __future__ import annotations

from typing import Any, Optional

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html, no_update

from modules.shared.context import Ctx
from modules.shared.helpers import get_scenario_path
from ofact.planning_services.scenario_generation.adaption_proposals import (
    AlternativeResourceProposal,
)
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.state_model.entities import Storage, Warehouse
from ofact.twin.state_model.processes import ValueAddedProcess

from .. import column_changes
from ...manual_model_generation import process_editing
from .resource_duplication import (
    _alert,
    column_model,
    mark_adapted,
)

# Operation -> (label, needs targets, needs a group)
OPERATIONS = {
    "add_successor": ("Add successor", True, False),
    "delete_successor": ("Delete successor", True, False),
    "add_predecessor_group": ("Add predecessor group", True, False),
    "delete_predecessor_group": ("Delete predecessor group", False, True),
    "add_predecessor_to_group": ("Add predecessor to group", True, True),
    "remove_predecessor_from_group": ("Remove predecessor from group", True, True),
    "add_alternative_resource": ("Add alternative resource", False, False),
    "remove_alternative_resource": ("Remove alternative resource", False, False),
}
ALTERNATIVE_OPERATIONS = ("add_alternative_resource", "remove_alternative_resource")
_HIDDEN = {"display": "none"}

# ── Pure helpers ───────────────────────────────────────────────────────────────


def process_options(state_model: Any) -> list[dict]:
    """Dropdown options of the ValueAddedProcesses, sorted by name."""
    names = sorted(
        process.name
        for process in state_model.get_all_processes()
        if isinstance(process, ValueAddedProcess)
    )
    return [{"label": name, "value": name} for name in names]


def group_options(state_model: Any, process_name: Optional[str]) -> list[dict]:
    """Dropdown options of the predecessor groups of a process (value = index)."""
    process = process_editing.find_process(state_model, process_name or "")
    if process is None:
        return []
    summary = process_editing.predecessor_group_summary(process)
    return [{"label": f"{i}: {text}", "value": i} for i, text in enumerate(summary)]


def process_info(state_model: Any, process_name: Optional[str]) -> list[str]:
    """Successors and predecessor groups of a process as text lines."""
    process = process_editing.find_process(state_model, process_name or "")
    if process is None:
        return []
    successors = ", ".join(sorted(s.name for s in process.successors)) or "-"
    groups = process_editing.predecessor_group_summary(process) or ["-"]
    resources = " | ".join(
        " + ".join(et.name for et in group.resources)
        for group in process.get_resource_model().resource_groups
    )
    return [
        f"Successors: {successors}",
        *(f"Predecessors: {g}" for g in groups),
        f"Resources: {resources or '-'}",
    ]


def _static(resource: Any) -> Optional[str]:
    names = (getattr(resource, "external_identifications", None) or {}).get(
        "static_model"
    )
    return str(names[0]).lstrip("_") if names else None


def resource_options(
    state_model: Any, process_name: Optional[str], operation: Optional[str]
) -> list[dict]:
    """Main resources of the process; for "remove" only those with an alternative."""
    if not process_name or operation not in ALTERNATIVE_OPERATIONS:
        return []
    adaption = StateModelAdaption(state_model)
    if operation == "remove_alternative_resource":
        wanted = {
            resource for resource, _ in adaption.alternative_resources(process_name)
        }
    else:
        wanted = None
    return [
        {"label": r.name, "value": _static(r)}
        for r in adaption.main_resources(process_name)
        if _static(r) and (wanted is None or _static(r) in wanted)
    ]


def alternative_options(
    state_model: Any,
    process_name: Optional[str],
    operation: Optional[str],
    resource: Optional[str],
) -> list[dict]:
    """Alternatives to offer: stations of another Entity Type, or the added ones.

    "Add" offers stationary resources (no storages, no warehouses) whose Entity
    Type is no main resource of the process yet; "remove" the alternatives added
    for the selected resource.
    """
    if not process_name or not resource or operation not in ALTERNATIVE_OPERATIONS:
        return []
    adaption = StateModelAdaption(state_model)
    names = {_static(r): r.name for r in state_model.get_all_resources()}
    if operation == "remove_alternative_resource":
        return [
            {"label": names.get(alternative, alternative), "value": alternative}
            for added_for, alternative in adaption.alternative_resources(process_name)
            if added_for == resource
        ]
    main_types = {id(r.entity_type) for r in adaption.main_resources(process_name)}
    return sorted(
        (
            {"label": r.name, "value": _static(r)}
            for r in state_model.get_all_resources()
            if hasattr(r, "position")
            and not isinstance(r, (Storage, Warehouse))
            and id(r.entity_type) not in main_types
            and _static(r)
        ),
        key=lambda option: str(option["label"]),
    )


def apply_alternative(
    state_model: Any,
    operation: str,
    process_name: Optional[str],
    resource: Optional[str],
    alternative: Optional[str],
    agent_config: Any = None,
) -> tuple[str, bool]:
    """Add or remove an alternative resource of a process (T-0279).

    Args:
        state_model: the column model.
        operation: ``add_alternative_resource`` or ``remove_alternative_resource``.
        process_name: the edited ValueAddedProcess.
        resource: static name of the main resource.
        alternative: static name of the alternative resource.
        agent_config: ScenarioConfig of the column's agents; ``None`` skips the
            check that a resource agent holds the alternative.

    Returns:
        ``(message, changed)``; the model is unchanged when ``changed`` is False.
    """
    if not process_name:
        return "Select a process.", False
    if not resource or not alternative:
        return "Select a resource and an alternative.", False
    names = {_static(r): r.name for r in state_model.get_all_resources()}
    label = f"{names.get(alternative, alternative)} for {names.get(resource, resource)}"
    adaption = StateModelAdaption(state_model)
    if operation == "remove_alternative_resource":
        try:
            adaption.remove_alternative_resource(process_name, resource, alternative)
        except ValueError as error:
            return str(error), False
        return f"{process_name}: alternative resource {label} removed", True
    proposal = AlternativeResourceProposal(process_name, resource, alternative)
    findings = proposal.validate(state_model)
    if not findings and agent_config is not None:
        findings = proposal.agent_findings(agent_config)
    if findings:
        return "; ".join(findings), False
    proposal.apply(adaption)
    warnings = proposal.warnings(state_model)
    message = f"{process_name}: alternative resource {label}"
    return (f"{message} ({'; '.join(warnings)})" if warnings else message), True


def column_agent_config(scenario_path: Any, agents_file: Optional[str]) -> Any:
    """The ScenarioConfig of the column's agents file; ``None`` if unavailable."""
    from ...analytics.callbacks.simulation import (
        _read_scenario_yaml,
        bare_agent_model_scenario_data,
        is_current_agent_model,
        resolve_scenario_file,
    )
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig

    if scenario_path is None or not agents_file or is_current_agent_model(agents_file):
        return None
    try:
        path = resolve_scenario_file(scenario_path, agents_file)
        content = _read_scenario_yaml(path)
        if content and set(content) <= {"order_pool", "resource_agents"}:
            return ScenarioConfig.from_dict(
                bare_agent_model_scenario_data(content, path.stem, "state_model"),
                base_path=path.parent,
            )
        return ScenarioConfig.from_file(path)
    except Exception:  # an unreadable agents file skips the agent check
        return None


def _network_figure(state_model: Any) -> go.Figure:
    """The process network graph of the column model, or a loading hint.

    Reuses the pure figure builder of the Manually page (same graph there,
    user, 2026-11-19); without a loaded model it shows the loading hint.
    """
    from ...manual_model_generation.visualizers import get_process_network_figure

    if state_model is not None:
        return get_process_network_figure(state_model)
    fig = go.Figure()
    fig.add_annotation(
        text="Load a State Model first.",
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 13, "color": "#888888"},
    )
    fig.update_layout(
        height=220,
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
    )
    return fig


def apply_operation(
    state_model: Any,
    operation: Optional[str],
    process_name: Optional[str],
    targets: Optional[list[str]],
    group_index: Optional[int],
) -> tuple[str, bool]:
    """Run one editing operation of ``process_editing`` on the state model.

    Args:
        state_model: the column model.
        operation: key of ``OPERATIONS``.
        process_name: the edited ValueAddedProcess.
        targets: selected other processes (one for all operations except
            ``add_predecessor_group``, which takes all of them).
        group_index: selected predecessor group for the group operations.

    Returns:
        ``(message, changed)`` of the operation; ``changed`` is False and the
        model unchanged when the input is incomplete or invalid.
    """
    if operation not in OPERATIONS:
        return "Select an operation.", False
    if operation in ALTERNATIVE_OPERATIONS:
        return "Select a resource and an alternative.", False
    _, needs_targets, needs_group = OPERATIONS[operation]
    if not process_name:
        return "Select a process.", False
    targets = list(targets or [])
    if needs_targets and not targets and operation != "add_predecessor_group":
        return "Select a target process.", False
    if needs_group and group_index is None:
        return "Select a predecessor group.", False
    function = getattr(process_editing, operation)
    if operation == "add_predecessor_group":
        return function(state_model, process_name, targets)
    if operation == "delete_predecessor_group":
        return function(state_model, process_name, int(group_index))
    if needs_group:
        return function(state_model, process_name, int(group_index), targets[0])
    return function(state_model, process_name, targets[0])


# ── Layout ────────────────────────────────────────────────────────────────────


def process_panel(pfx: str) -> html.Div:
    """The "Process model" card of one scenario column.

    Args:
        pfx: Scenario prefix (e.g. ``"sa-s1"``).

    Returns:
        The card: the process network graph of the column model (the same
        figure the Manually page shows, user 2026-11-19), then process,
        operation, target processes, predecessor group, "Apply", info
        area (successors, predecessor groups), message area. Saving the
        edits is the "Save scenario" button at the end of the Scenario
        Creation card (E-021 Step 2).
    """
    return html.Div(
        [
            html.Div(
                [
                    html.I(className="fas fa-diagram-project me-2"),
                    "Process Model",
                ],
                className="form-label small fw-semibold mb-2",
            ),
            dcc.Graph(
                id=f"{pfx}-proc-network",
                config={"displayModeBar": False},
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dcc.Dropdown(
                            id=f"{pfx}-proc-process", placeholder="Process..."
                        ),
                        md=4,
                    ),
                    dbc.Col(
                        dcc.Dropdown(
                            id=f"{pfx}-proc-operation",
                            options=[
                                {"label": label, "value": key}
                                for key, (label, _, _) in OPERATIONS.items()
                            ],
                            placeholder="Operation...",
                        ),
                        md=4,
                    ),
                ],
                className="g-2 mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dcc.Dropdown(
                            id=f"{pfx}-proc-targets",
                            multi=True,
                            placeholder="Target process(es)...",
                        ),
                        md=5,
                    ),
                    dbc.Col(
                        dcc.Dropdown(id=f"{pfx}-proc-group", placeholder="Group..."),
                        md=3,
                    ),
                    dbc.Col(
                        dbc.Button(
                            "Apply Operation",
                            id=f"{pfx}-proc-apply",
                            color="primary",
                        ),
                        width="auto",
                    ),
                ],
                className="g-2 mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dcc.Dropdown(
                            id=f"{pfx}-proc-resource", placeholder="Resource..."
                        ),
                        md=4,
                    ),
                    dbc.Col(
                        dcc.Dropdown(
                            id=f"{pfx}-proc-alternative",
                            placeholder="Alternative...",
                        ),
                        md=4,
                    ),
                    dbc.Col(
                        html.I(
                            className="fas fa-circle-info text-muted",
                            id=f"{pfx}-proc-alternative-info",
                        ),
                        width="auto",
                        className="d-flex align-items-center",
                    ),
                    dbc.Tooltip(
                        "The process may also run on the alternative resource; "
                        "process time, transformation and quality stay the "
                        "process's.",
                        target=f"{pfx}-proc-alternative-info",
                        placement="right",
                    ),
                ],
                id=f"{pfx}-proc-alternative-row",
                className="g-2 mb-2",
                style=_HIDDEN,
            ),
            html.Div(id=f"{pfx}-proc-info", className="small"),
            html.Div(id=f"{pfx}-proc-msg", className="mt-2"),
        ],
        className="border rounded p-2",
    )


# ── Callbacks ─────────────────────────────────────────────────────────────────


def register(ctx: Ctx):
    """Wire the process model panel callbacks for every scenario column."""
    for prefix in ctx.prefixes:
        _register_column(ctx, prefix)


def _info(state_model: Any, process_name: Optional[str]) -> Any:
    lines = process_info(state_model, process_name)
    return (
        html.Ul([html.Li(line) for line in lines], className="mb-0") if lines else None
    )


def _register_column(ctx: Ctx, pfx: str):

    @ctx.app.callback(
        Output(f"{pfx}-proc-process", "options"),
        Output(f"{pfx}-proc-targets", "options"),
        Input(f"{pfx}-dup-source", "options"),
        prevent_initial_call=True,
    )
    def update_processes(_, _pfx=pfx):
        """Follow the column model loaded (or adapted) by the duplication panel."""
        state_model = column_model(_pfx)
        if state_model is None:
            return [], []
        options = process_options(state_model)
        return options, options

    @ctx.app.callback(
        Output(f"{pfx}-proc-group", "options"),
        Output(f"{pfx}-proc-info", "children"),
        Input(f"{pfx}-proc-process", "value"),
        prevent_initial_call=True,
    )
    def show_process(process_name, _pfx=pfx):
        """Show the groups and the successors / predecessors of the process."""
        state_model = column_model(_pfx)
        if state_model is None:
            return [], None
        return group_options(state_model, process_name), _info(
            state_model, process_name
        )

    @ctx.app.callback(
        Output(f"{pfx}-proc-alternative-row", "style"),
        Output(f"{pfx}-proc-resource", "options"),
        Output(f"{pfx}-proc-resource", "value"),
        Input(f"{pfx}-proc-operation", "value"),
        Input(f"{pfx}-proc-process", "value"),
        prevent_initial_call=True,
    )
    def show_alternative_row(operation, process_name, _pfx=pfx):
        """Resource and alternative only for the alternative resource operations."""
        state_model = column_model(_pfx)
        if operation not in ALTERNATIVE_OPERATIONS or state_model is None:
            return _HIDDEN, [], None
        return {}, resource_options(state_model, process_name, operation), None

    @ctx.app.callback(
        Output(f"{pfx}-proc-alternative", "options"),
        Output(f"{pfx}-proc-alternative", "value"),
        Input(f"{pfx}-proc-resource", "value"),
        State(f"{pfx}-proc-operation", "value"),
        State(f"{pfx}-proc-process", "value"),
        prevent_initial_call=True,
    )
    def show_alternatives(resource, operation, process_name, _pfx=pfx):
        state_model = column_model(_pfx)
        if state_model is None:
            return [], None
        return (
            alternative_options(state_model, process_name, operation, resource),
            None,
        )

    @ctx.app.callback(
        Output(f"{pfx}-proc-msg", "children"),
        Output(f"{pfx}-proc-group", "options", allow_duplicate=True),
        Output(f"{pfx}-proc-info", "children", allow_duplicate=True),
        Input(f"{pfx}-proc-apply", "n_clicks"),
        State(f"{pfx}-proc-operation", "value"),
        State(f"{pfx}-proc-process", "value"),
        State(f"{pfx}-proc-targets", "value"),
        State(f"{pfx}-proc-group", "value"),
        State(f"{pfx}-proc-resource", "value"),
        State(f"{pfx}-proc-alternative", "value"),
        State(f"{pfx}-agents-file", "value"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=True,
    )
    def apply(
        _,
        operation,
        process_name,
        targets,
        group_index,
        resource=None,
        alternative=None,
        agents_file=None,
        settings_state=None,
        _pfx=pfx,
        _ctx=ctx,
    ):
        """Apply the operation on the column model; failures leave it unchanged."""
        state_model = column_model(_pfx)
        if state_model is None:
            return (
                _alert("Load a State Model first.", "warning"),
                no_update,
                no_update,
            )
        if operation in ALTERNATIVE_OPERATIONS:
            agent_config = column_agent_config(
                get_scenario_path(_ctx.projects_base, settings_state), agents_file
            )
            message, changed = apply_alternative(
                state_model,
                operation,
                process_name,
                resource,
                alternative,
                agent_config,
            )
        else:
            message, changed = apply_operation(
                state_model, operation, process_name, targets, group_index
            )
        if not changed:
            return _alert(message, "danger"), no_update, no_update
        mark_adapted(_pfx)
        column_changes.add(_pfx, message)
        return (
            _alert(f"{message} (unsaved).", "success"),
            group_options(state_model, process_name),
            _info(state_model, process_name),
        )

    @ctx.app.callback(
        Output(f"{pfx}-proc-network", "figure"),
        Input(f"{pfx}-dup-source", "options"),
        prevent_initial_call=True,
    )
    def show_network(_, _pfx=pfx):
        """The process network of the column model (as on the Manually page).

        Follows the model loaded (or adapted) by the duplication panel —
        the same trigger the process dropdowns use.
        """
        return _network_figure(column_model(_pfx))

    @ctx.app.callback(
        Output(f"{pfx}-proc-network", "figure", allow_duplicate=True),
        Input(f"{pfx}-proc-apply", "n_clicks"),
        prevent_initial_call=True,
    )
    def refresh_network_after_apply(_, _pfx=pfx):
        """Redraw the network after an editing operation changed the model."""
        return _network_figure(column_model(_pfx))
