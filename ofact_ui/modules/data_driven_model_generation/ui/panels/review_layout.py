# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Shared layout pieces of the review modals (value grouping, value extraction).

Numbered workflow steps (``step_header`` inside a ``STEP_BOX``), labelled
parameter inputs with a one-line hint (``param``) and the common DataTable
styling (``table_style``), so both modals look and read the same.
"""

from __future__ import annotations

from dash import html

from styles import ANTHRACITE, WHITE


def param(label: str, component, hint: str) -> html.Div:
    """One labelled parameter input with a one-line explanation.

    Args:
        label: Parameter name shown above the input.
        component: The Dash input component.
        hint: One-line explanation shown below the input.

    Returns:
        A Div holding label, input and hint.
    """
    return html.Div(
        style={"marginBottom": "8px"},
        children=[
            html.Label(
                label,
                className="mg-label",
                style={
                    "fontSize": "12px",
                    "fontWeight": "bold",
                    "marginBottom": "2px",
                },
            ),
            component,
            html.Div(hint, style={"fontSize": "11px", "color": "#7f8c8d"}),
        ],
    )


STEP_BOX = {
    "border": "1px solid #dfe6e9",
    "borderRadius": "8px",
    "padding": "12px 14px",
    "marginTop": "12px",
}


def step_header(number: str, title: str, hint: str) -> html.Div:
    """Numbered workflow step title with a one-line explanation.

    Args:
        number: Step number shown in the badge ("1", "2", "3").
        title: Step title.
        hint: One line on what to do in this step.

    Returns:
        A Div holding badge, title and hint.
    """
    return html.Div(
        style={"marginBottom": "8px"},
        children=[
            html.Span(
                number,
                style={
                    "display": "inline-block",
                    "minWidth": "26px",
                    "padding": "1px 6px",
                    "marginRight": "8px",
                    "borderRadius": "12px",
                    "backgroundColor": "#2980b9",
                    "color": WHITE,
                    "fontSize": "12px",
                    "fontWeight": "bold",
                    "textAlign": "center",
                },
            ),
            html.Span(
                title,
                style={"fontSize": "13px", "fontWeight": "bold", "color": "#2c3e50"},
            ),
            html.Div(
                hint,
                style={"fontSize": "11px", "color": "#7f8c8d", "marginTop": "2px"},
            ),
        ],
    )


def table_style() -> dict:
    """Shared DataTable styling of the workflow tables."""
    return {
        "style_cell": {
            "textAlign": "left",
            "padding": "3px 8px",
            "fontSize": "12px",
            "whiteSpace": "normal",
        },
        "style_header": {
            "backgroundColor": ANTHRACITE,
            "color": WHITE,
            "fontWeight": "bold",
            "fontSize": "12px",
        },
    }
