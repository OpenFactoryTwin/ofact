# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the glue of the twin workflow across the existing pages (ADR 0026 rule 7).

It renders the current StateModel badge of the shell and the next-step links
each page offers (From Data -> Agent Model / Scenario Analytics, Agent Model ->
Scenario Analytics / Manually, Manually -> Scenario Analytics / Agent Model).

Usage example:
    from ofact_ui.modules.shared.twin_workflow import next_step_links

    html.Div([next_step_links([SCENARIO_ANALYTICS])])
"""

from __future__ import annotations

from typing import Optional

from dash import dcc, html

from ofact_ui.modules.shared import current_state_model

# the agent model is edited in the Control tab of the Data-Driven page
AGENT_MODEL = ("Agent Model (Data-Driven → Control)", "/model-generation/from-data")
SCENARIO_ANALYTICS = ("Scenario Analytics (replay / simulate)", "/scenario-analytics")
MANUALLY = ("Manually (duplicate a resource)", "/model-generation/manually")


def current_model_badge_text(ref: Optional[str]) -> str:
    """Badge text for the current StateModel.

    Args:
        ref: Reference from the ``shared-state-model-ref`` store.

    Returns:
        ``"Current model: <label> · saved|unsaved"`` or ``"No current model"``.
    """
    info = current_state_model.describe(ref)
    if info is None:
        return "No current model"
    state = "saved" if info.saved else "unsaved"
    return f"Current model: {info.label} · {state}"


def next_step_links(steps: list[tuple[str, str]]) -> html.Div:
    """A row of links to the next workflow steps.

    Args:
        steps: ``(label, route)`` pairs.

    Returns:
        A ``Div`` with one ``dcc.Link`` per step.
    """
    links = [
        dcc.Link(
            f"→ {label}",
            href=route,
            className="btn btn-outline-secondary btn-sm me-2",
        )
        for label, route in steps
    ]
    return html.Div(
        [html.Span("Next step: ", className="text-muted me-2"), *links],
        className="mb-2",
    )
