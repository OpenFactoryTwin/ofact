# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""Subtype review modal: correct the proposed subtype classes (ADR 0041).

One table per family (Process, Resource). Each row shows the name, the
computed subtype proposal and the reviewed class (dropdown); values that
deviate from the proposal become persisted overrides when "Approve" is
pressed. The modal opens from the pipeline panel button and automatically
when the SubtypeReview step becomes review-pending.
Callbacks live in ``subtype_review_callbacks``.

Usage example: ``ui/layout`` places ``subtype_review_modal()`` with the other
app-level modals.
"""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, dash_table, html

from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardClasses as C,
)
from styles import COL_NODE, MODAL_BACKDROP
from ..review_layout import MODAL_DIALOG_WIDE, STEP_BOX, table_style

_FAMILY_COLUMNS = ["name", "proposal", "class"]

# family key -> (section title, selectable class strings)
_FAMILIES: dict[str, tuple[str, list[str]]] = {
    "process": (
        "Processes",
        [C.PROCESS.string, C.VALUE_ADDED_PROCESS.string],
    ),
    "resource": (
        "Resources",
        [C.STATIONARY_RESOURCE.string, C.NON_STATIONARY_RESOURCE.string],
    ),
}


def _class_options(class_strings: list[str]) -> dict:
    """dash_table dropdown config of the reviewed-class column."""
    return {
        "class": {
            "options": [
                {"label": class_string, "value": class_string}
                for class_string in class_strings
            ],
            "clearable": False,
        }
    }


def _family_table(family: str) -> html.Div:
    """One family section: heading plus the editable class table."""
    title, class_strings = _FAMILIES[family]
    return html.Div(
        style=STEP_BOX,
        children=[
            html.Div(
                title,
                style={"fontWeight": "bold", "marginBottom": "6px"},
            ),
            dash_table.DataTable(
                id=f"mg-str-tbl-{family}",
                columns=[
                    {"name": "Name", "id": "name", "editable": False},
                    {"name": "Proposal", "id": "proposal", "editable": False},
                    {
                        "name": "Class",
                        "id": "class",
                        "presentation": "dropdown",
                        "editable": True,
                    },
                ],
                page_size=8,
                sort_action="native",
                filter_action="none",
                editable=True,
                dropdown=_class_options(class_strings),
                style_table={"maxHeight": "240px", "overflowY": "auto"},
                style_data_conditional=[
                    {
                        "if": {"column_id": "class"},
                        # make the dropdown column discoverable: it looks
                        # clickable and opens the dropdown on click
                        "backgroundColor": "#eef3fa",
                        "cursor": "pointer",
                    },
                ],
                **table_style(),
            ),
        ],
    )


def subtype_review_modal() -> list:
    """The subtype review modal (placed with the app modals)."""
    return [
        html.Div(
            id="mg-str-modal",
            style={"display": "none"},
            children=html.Div(
                style=MODAL_BACKDROP,
                children=html.Div(
                    style=MODAL_DIALOG_WIDE,
                    children=[
                        html.Label(
                            [
                                html.I(className="fas fa-clipboard-check me-2"),
                                "Review subtype classifications",
                            ],
                            className="mg-label",
                            style={
                                "fontSize": "14px",
                                "fontWeight": "bold",
                                "color": COL_NODE,
                            },
                        ),
                        html.Div(
                            id="mg-str-msg",
                            className="mg-status-msg",
                            style={"marginBottom": "10px"},
                        ),
                        html.Div(
                            "Click a Class cell to open the dropdown and correct "
                            "the proposal; only cells that deviate from the "
                            "proposal become persisted overrides. "
                            "NonStationaryResource' objects become "
                            "ActiveMovingResources in the StateModel (ADR 0040).",
                            style={"fontSize": "11px", "color": "#888"},
                        ),
                        _family_table("process"),
                        _family_table("resource"),
                        html.Div(
                            style={
                                "display": "flex",
                                "justifyContent": "flex-end",
                                "gap": "8px",
                                "marginTop": "18px",
                            },
                            children=[
                                dbc.Button(
                                    [
                                        html.I(className="fas fa-circle-check me-2"),
                                        "Approve",
                                    ],
                                    id="mg-btn-approve-subtype-review",
                                    n_clicks=0,
                                    color="success",
                                    size="sm",
                                ),
                                dbc.Button(
                                    [
                                        html.I(className="fas fa-times me-2"),
                                        "Close",
                                    ],
                                    id="mg-str-btn-close",
                                    n_clicks=0,
                                    color="secondary",
                                    size="sm",
                                ),
                            ],
                        ),
                    ],
                ),
            ),
        ),
        # families of the current draft — the approve callback submits
        # sections only for families that took part in the review
        dcc.Store(id="mg-str-store-families", storage_type="session"),
    ]
