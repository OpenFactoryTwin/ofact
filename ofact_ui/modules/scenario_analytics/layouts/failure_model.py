# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the resource failure panel of the Scenario Analytics page (E-019 T-0155).

Next to the Resource Area duplication panel of each scenario column: list the
resources with their failure model (MTTF / MTTR, ADR 0036) and set or remove
one on the column's model (``StateModelAdaption``). The failures switch and
seed used to be persisted by this panel's "Save as variant" button; since
E-021 Step 2 the "Save scenario" button at the end of the Scenario Creation
card persists them (``engine.failures`` switched on or off). The column model
is the one of the duplication panel, so one save combines both.

Usage example:
    from ofact_ui.modules.scenario_analytics.layouts.failure_model import (
        failure_panel,
    )

    layout = html.Div([failure_panel("sa-s1")])
"""

from __future__ import annotations

from typing import Any, Optional

import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback_context, dcc, html, no_update

from modules.shared.context import Ctx
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.state_model.probabilities import (
    NormalDistribution,
    ProbabilityDistribution,
    SingleValueDistribution,
)

from .. import column_changes
from ofact_ui.modules.shared.info_icon import info_icon
from ...manual_model_generation.resource_duplication import resource_options
from .resource_duplication import (
    _alert,
    column_model,
    mark_adapted,
)

_SECONDS_PER_MINUTE = 60.0

# ── Pure helpers ───────────────────────────────────────────────────────────────


def minutes_distribution(
    mean_minutes: Optional[float], sigma_minutes: Optional[float]
) -> ProbabilityDistribution:
    """Return the duration distribution in seconds for inputs in minutes.

    Args:
        mean_minutes: mean duration in minutes (required).
        sigma_minutes: standard deviation in minutes; empty or 0 gives a fixed
            duration.

    Returns:
        ``SingleValueDistribution`` or ``NormalDistribution`` in seconds.

    Raises:
        ValueError: no mean given.
    """
    if mean_minutes is None:
        raise ValueError("Enter MTTF and MTTR in minutes.")
    mean = float(mean_minutes) * _SECONDS_PER_MINUTE
    if not sigma_minutes:
        return SingleValueDistribution(mean)
    return NormalDistribution(mean, float(sigma_minutes) * _SECONDS_PER_MINUTE)


def describe_minutes(distribution: ProbabilityDistribution) -> str:
    """Return a distribution in seconds as ``"<mean> ± <sigma> min"`` text."""
    mean = distribution.get_expected_value() / _SECONDS_PER_MINUTE
    sigma = getattr(distribution, "sigma", 0) or 0
    if not sigma:
        return f"{mean:g} min"
    return f"{mean:g} ± {sigma / _SECONDS_PER_MINUTE:g} min"


def failure_rows(state_model: Any) -> list[str]:
    """Return one text per resource with a failure model, sorted by name."""
    rows = []
    for resource in state_model.get_all_resources():
        controller = resource.resource_failure_controller
        if controller is None:
            continue
        model = controller.get_model()
        rows.append(
            f"{resource.name}: MTTF {describe_minutes(model.mean_time_to_failure)}, "
            f"MTTR {describe_minutes(model.mean_time_to_repair)}"
        )
    return sorted(rows)


# ── Layout ────────────────────────────────────────────────────────────────────


def failure_panel(pfx: str) -> html.Div:
    """The "Resource Failures" card of one scenario column.

    Args:
        pfx: Scenario prefix (e.g. ``"sa-s1"``).

    Returns:
        The card: resource dropdown, MTTF / MTTR inputs in minutes, add and
        remove failure model, the list of failure models, failures switch,
        seed, message area. The switch and seed are persisted by the "Save
        scenario" button at the end of the Scenario Creation card
        (E-021 Step 2).
    """

    def minutes_input(suffix: str, placeholder: str) -> dbc.Col:
        return dbc.Col(
            dcc.Input(
                id=f"{pfx}-fail-{suffix}",
                type="number",
                min=0,
                placeholder=placeholder,
                style={"width": "100%"},
            ),
            md=2,
        )

    return html.Div(
        [
            html.Div(
                [
                    html.I(className="fas fa-triangle-exclamation me-2"),
                    "Resource Failures",
                ],
                className="form-label small fw-semibold mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dcc.Dropdown(
                            id=f"{pfx}-fail-resource", placeholder="Resource..."
                        ),
                        md=4,
                    ),
                    minutes_input("mttf", "MTTF [min]"),
                    minutes_input("mttf-sigma", "± [min]"),
                    minutes_input("mttr", "MTTR [min]"),
                    minutes_input("mttr-sigma", "± [min]"),
                ],
                className="g-2 mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Button(
                            "Add Failure Model",
                            id=f"{pfx}-fail-apply",
                            color="primary",
                        ),
                        width="auto",
                    ),
                    dbc.Col(
                        dbc.Button(
                            "Remove Failure Model",
                            id=f"{pfx}-fail-remove",
                            color="secondary",
                        ),
                        width="auto",
                    ),
                ],
                className="g-2 mb-2",
            ),
            html.Div(id=f"{pfx}-fail-list", className="small"),
            dbc.Row(
                [
                    dbc.Col(
                        dcc.Checklist(
                            id=f"{pfx}-fail-enabled",
                            options=[{"label": " Failures on", "value": "on"}],
                            value=["on"],
                        ),
                        width="auto",
                    ),
                    dbc.Col(
                        html.Div(
                            [
                                html.Span("Seed", className="small"),
                                dcc.Input(
                                    id=f"{pfx}-fail-seed",
                                    type="number",
                                    value=1,
                                    min=0,
                                    style={"width": "80px"},
                                ),
                                info_icon(
                                    f"{pfx}-fail-seed-info",
                                    "Start value of the random failures: the same "
                                    "seed gives the same failures, another seed "
                                    "other failures.",
                                ),
                            ],
                            className="d-flex align-items-center gap-2",
                        ),
                        width="auto",
                    ),
                ],
                className="g-2 mt-2 align-items-center",
            ),
            html.Div(id=f"{pfx}-fail-msg", className="mt-2"),
        ],
        className="border rounded p-2",
    )


# ── Callbacks ─────────────────────────────────────────────────────────────────


def register(ctx: Ctx):
    """Wire the failure panel callbacks for every scenario column."""
    for prefix in ctx.prefixes:
        _register_column(ctx, prefix)


def _list(state_model: Any) -> Any:
    rows = failure_rows(state_model)
    if not rows:
        return html.Span("No resource failures.", className="text-muted")
    return html.Ul([html.Li(row) for row in rows], className="mb-0")


def _register_column(ctx: Ctx, pfx: str):

    @ctx.app.callback(
        Output(f"{pfx}-fail-resource", "options"),
        Output(f"{pfx}-fail-list", "children"),
        Input(f"{pfx}-dup-source", "options"),
        prevent_initial_call=True,
    )
    def update_resources(_, _pfx=pfx):
        """Follow the column model loaded (or adapted) by the duplication panel."""
        state_model = column_model(_pfx)
        if state_model is None:
            return [], None
        return resource_options(state_model), _list(state_model)

    @ctx.app.callback(
        Output(f"{pfx}-fail-msg", "children"),
        Output(f"{pfx}-fail-list", "children", allow_duplicate=True),
        Input(f"{pfx}-fail-apply", "n_clicks"),
        Input(f"{pfx}-fail-remove", "n_clicks"),
        State(f"{pfx}-fail-resource", "value"),
        State(f"{pfx}-fail-mttf", "value"),
        State(f"{pfx}-fail-mttf-sigma", "value"),
        State(f"{pfx}-fail-mttr", "value"),
        State(f"{pfx}-fail-mttr-sigma", "value"),
        prevent_initial_call=True,
    )
    def edit_failure_model(
        _apply, _remove, resource, mttf, mttf_sigma, mttr, mttr_sigma, _pfx=pfx
    ):
        """Set or remove the failure model of a resource on the column model."""
        state_model = column_model(_pfx)
        if state_model is None:
            return _alert("Load a State Model first.", "warning"), no_update
        if not resource:
            return _alert("Select a resource first.", "warning"), no_update
        adaption = StateModelAdaption(state_model)
        try:
            if callback_context.triggered_id == f"{_pfx}-fail-remove":
                adaption.remove_failure_model(resource)
                change = f"Removed the failure model of {resource}"
            else:
                mttf_distribution = minutes_distribution(mttf, mttf_sigma)
                mttr_distribution = minutes_distribution(mttr, mttr_sigma)
                adaption.set_failure_model(
                    resource, mttf_distribution, mttr_distribution
                )
                change = (
                    f"Failure model {resource}: "
                    f"MTTF {describe_minutes(mttf_distribution)}, "
                    f"MTTR {describe_minutes(mttr_distribution)}"
                )
        except ValueError as error:
            return _alert(str(error), "danger"), no_update
        mark_adapted(_pfx)
        column_changes.add(_pfx, change)
        text = f"{change} (unsaved)."
        return _alert(text, "success"), _list(state_model)
