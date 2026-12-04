# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the pickers component of the scenario_analytics plugin.

It renders the mutually exclusive choices of the Scenario Creation screen
(ADR 0026 workflow, T-0136 follow-up): the order source of the Sales Area
as a dropdown with the three sources (orders from existing data, orders
of the state model, generated orders) plus the Order Generator placeholder
button, and the stopping criterion of the Simulation Configuration (time
limit vs. order count), plus a plain dropdown input used for the time
limit unit.

The picking rules live in ``utils/scenario_creation.py`` (pure functions);
this module only renders and stays free of domain logic.

Usage example:
    from ofact_ui.modules.scenario_analytics.components.pickers import (
        order_source_picker,
        stop_criterion_picker,
    )

    layout = html.Div([order_source_picker("sa-s1"), stop_criterion_picker("sa-s1")])
"""

import dash_bootstrap_components as dbc
from dash import dcc, html

from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
    STOP_CRITERIA_WITH_ORDERS,
    STOP_CRITERIA_WITH_TIME,
    STOP_CRITERION_ORDERS,
    STOP_CRITERION_TIME,
    STOP_CRITERION_TIME_OR_ORDERS,
)

__all__ = [
    "STOP_CRITERIA_WITH_ORDERS",
    "STOP_CRITERIA_WITH_TIME",
    "STOP_CRITERION_ORDERS",
    "STOP_CRITERION_TIME",
    "STOP_CRITERION_TIME_OR_ORDERS",
    "order_source_picker",
    "stop_criterion_picker",
    "unit_dropdown",
]

# Values of the order source dropdown (stable strings, consumed by
# utils/scenario_creation.py and the run simulation callback).
ORDER_SOURCE_EXISTING = "existing"
ORDER_SOURCE_GENERATOR = "generator"
ORDER_SOURCE_STATE_MODEL = "state_model"


def order_source_picker(pfx: str) -> html.Div:
    """The Sales Area order source choice (exactly one active option).

    A dropdown instead of radios (user, 2026-11-18): each source unlocks
    its own follow-up control — ``existing`` the order notifications
    dropdown, ``generator`` the Order Generator button (placeholder).

    Args:
        pfx: Scenario prefix (e.g. ``"sa-s1"``).

    Returns:
        A labelled ``dcc.Dropdown`` block with the three mutually
        exclusive order sources plus the Order Generator placeholder
        button (shown by the toggle callback for ``generator`` only).
    """
    return html.Div(
        [
            html.Label(
                "Order Pool Source",
                className="form-label small fw-semibold",
            ),
            dcc.Dropdown(
                id=f"{pfx}-order-source",
                options=[
                    {
                        "label": "Select orders from existing data",
                        "value": ORDER_SOURCE_EXISTING,
                    },
                    {
                        "label": "Use orders from state model",
                        "value": ORDER_SOURCE_STATE_MODEL,
                    },
                    {
                        "label": "Generate orders with generator",
                        "value": ORDER_SOURCE_GENERATOR,
                    },
                ],
                value=ORDER_SOURCE_GENERATOR,
                clearable=False,
                placeholder="Select order source...",
            ),
            html.Div(
                [
                    dbc.Button(
                        [
                            html.I(className="fas fa-gears me-2"),
                            "Order Generator",
                        ],
                        id=f"{pfx}-order-generator-btn",
                        color="outline-secondary",
                        size="sm",
                        className="mt-2",
                        n_clicks=0,
                        disabled=True,
                    )
                ],
                id=f"{pfx}-order-generator-btn-wrapper",
            ),
            html.Div(id=f"{pfx}-order-source-msg", className="small text-muted"),
        ]
    )


def stop_criterion_picker(pfx: str) -> html.Div:
    """The stopping criterion choice of the Simulation Configuration.

    Args:
        pfx: Scenario prefix (e.g. ``"sa-s1"``).

    A dropdown with three criteria (user, 2026-12-01): the time limit, the
    order count, or both — the run ends at the time limit and releases at
    most the order count.

    Returns:
        A labelled ``dcc.Dropdown`` block with the stopping criteria.
    """
    return html.Div(
        [
            html.Label(
                "Stopping Criterion",
                className="form-label small fw-semibold",
            ),
            dcc.Dropdown(
                id=f"{pfx}-stop-criterion",
                options=[
                    {"label": "Time Limit", "value": STOP_CRITERION_TIME},
                    {"label": "Order Count", "value": STOP_CRITERION_ORDERS},
                    {
                        "label": "Time Limit or Order Count",
                        "value": STOP_CRITERION_TIME_OR_ORDERS,
                    },
                ],
                value=STOP_CRITERION_TIME,
                clearable=False,
            ),
            html.Div(id=f"{pfx}-stop-criterion-msg", className="small text-muted"),
        ]
    )


def unit_dropdown(pfx: str, default: str = "h") -> dcc.Dropdown:
    """The time limit unit dropdown.

    Args:
        pfx: Scenario prefix (e.g. ``"sa-s1"``).
        default: Initially selected unit (``h``, ``min`` or ``s``).

    Returns:
        A ``dcc.Dropdown`` with the supported duration units.
    """
    return dcc.Dropdown(
        id=f"{pfx}-time-limit-unit",
        options=[
            {"label": "hours", "value": "h"},
            {"label": "minutes", "value": "min"},
            {"label": "seconds", "value": "s"},
        ],
        value=default,
        clearable=False,
    )
