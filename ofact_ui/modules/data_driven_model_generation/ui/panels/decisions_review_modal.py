# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""Automatic decisions review modal: one entry point for the pipeline's review
pause points (ADR 0041 subtype classification, ADR 0045 availability modes,
ADR 0048 process time models).

One modal, three tabs (user decision 2026-11-27):

* "Classification" — the subtype proposals of the families Process and
  Resource (ADR 0041), own Approve button.
* "Process Models" — section "Process Time Models": the proposed process time
  model per Process (model type, fitted parameters, evidence) from the
  serialized artifact (ADR 0048), own Approve button.
* "Resource Models" — section "Resource Availability": proposed availability
  modes per resource plus the blocks Gantt, both fed only by the serialized
  artifact (ADR 0045), own Approve button.

The approvals stay per review: the pipeline pauses at different points and the
reviewed decisions apply at different steps, so each tab keeps its own
Approve button (persisting only through the PipelineRun approve methods).
The modal opens from the pipeline panel button and automatically when any
review step reports review-pending — on the tab of the pending review.
Callbacks live in ``decisions_review_callbacks``.

Usage example: ``ui/layout`` places ``decisions_review_modal()`` with the other
app-level modals.
"""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, dash_table, html

from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardClasses as C,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model import (
    ProcessTimeModelUpdate,
)
from styles import COL_NODE, MODAL_BACKDROP
from ..review_layout import MODAL_DIALOG_WIDE, STEP_BOX, table_style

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

_MODE_OPTIONS = ["Week", "Single", "skipped"]

_MODE_DROPDOWN = {
    "mode": {
        "options": [{"label": mode, "value": mode} for mode in _MODE_OPTIONS],
        "clearable": False,
    }
}

_MODEL_TYPE_DROPDOWN = {
    "model_type": {
        "options": [
            {"label": model_type, "value": model_type}
            for model_type in ProcessTimeModelUpdate.DISTRIBUTION_TYPES
        ],
        "clearable": False,
    }
}

_TAB_CLASSIFICATION = "classification"
_TAB_PROCESS_MODELS = "process-models"
_TAB_RESOURCE_MODELS = "resource-models"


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
    """One family section of the Classification tab: heading plus class table."""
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


def _mode_table() -> html.Div:
    """The resource table of the Resource Availability section."""
    return html.Div(
        style=STEP_BOX,
        children=[
            html.Div(
                "Resource Availability",
                style={"fontWeight": "bold", "marginBottom": "6px"},
            ),
            dash_table.DataTable(
                id="mg-avr-tbl-modes",
                columns=[
                    {"name": "Name", "id": "name", "editable": False},
                    {"name": "Observed days", "id": "observed_days", "editable": False},
                    {"name": "Proposal", "id": "proposal", "editable": False},
                    {
                        "name": "Mode",
                        "id": "mode",
                        "presentation": "dropdown",
                        "editable": True,
                    },
                ],
                page_size=8,
                sort_action="native",
                filter_action="none",
                editable=True,
                dropdown=_MODE_DROPDOWN,
                style_table={"maxHeight": "240px", "overflowY": "auto"},
                style_data_conditional=[
                    {
                        "if": {"column_id": "mode"},
                        "backgroundColor": "#eef3fa",
                        "cursor": "pointer",
                    },
                ],
                **table_style(),
            ),
        ],
    )


def _approve_button(button_id: str) -> dbc.Button:
    """The tab-local Approve button of one review (approvals stay per review)."""
    return dbc.Button(
        [
            html.I(className="fas fa-circle-check me-2"),
            "Approve",
        ],
        id=button_id,
        n_clicks=0,
        color="success",
        size="sm",
    )


def _classification_tab() -> html.Div:
    """Classification tab: subtype proposals of the families Process and Resource."""
    return html.Div(
        children=[
            html.Div(
                id="mg-str-msg",
                className="mg-status-msg",
                style={"marginBottom": "10px"},
            ),
            html.Div(
                "Click a Class cell to open the dropdown and correct the "
                "proposal; only cells that deviate from the proposal become "
                "persisted overrides. NonStationaryResource' objects become "
                "ActiveMovingResources in the StateModel (ADR 0040).",
                style={"fontSize": "11px", "color": "#888", "marginBottom": "10px"},
            ),
            _family_table("process"),
            _family_table("resource"),
            html.Div(
                style={
                    "display": "flex",
                    "justifyContent": "flex-end",
                    "marginTop": "12px",
                },
                children=[_approve_button("mg-btn-approve-subtype-review")],
            ),
        ]
    )


def _model_table() -> html.Div:
    """The process table of the Process Time Models section."""
    return html.Div(
        style=STEP_BOX,
        children=[
            html.Div(
                "Process Time Models",
                style={"fontWeight": "bold", "marginBottom": "6px"},
            ),
            dash_table.DataTable(
                id="mg-ptm-tbl-models",
                columns=[
                    {"name": "Name", "id": "name", "editable": False},
                    {
                        "name": "Executions",
                        "id": "executions",
                        "editable": False,
                    },
                    {"name": "Mean [s]", "id": "mean", "editable": False},
                    {"name": "Std [s]", "id": "std", "editable": False},
                    {"name": "Proposal", "id": "proposal", "editable": False},
                    {
                        "name": "Model type",
                        "id": "model_type",
                        "presentation": "dropdown",
                        "editable": True,
                    },
                    {
                        "name": "Value",
                        "id": "value",
                        "type": "numeric",
                        "editable": True,
                    },
                    {
                        "name": "Mue",
                        "id": "mue",
                        "type": "numeric",
                        "editable": True,
                    },
                    {
                        "name": "Sigma",
                        "id": "sigma",
                        "type": "numeric",
                        "editable": True,
                    },
                ],
                page_size=8,
                sort_action="native",
                filter_action="none",
                editable=True,
                dropdown=_MODEL_TYPE_DROPDOWN,
                style_table={"maxHeight": "240px", "overflowY": "auto"},
                style_data_conditional=[
                    {
                        "if": {"column_id": ["model_type", "value", "mue", "sigma"]},
                        # make the editable cells discoverable: they look
                        # clickable and open the dropdown / editor on click
                        "backgroundColor": "#eef3fa",
                        "cursor": "pointer",
                    },
                ],
                **table_style(),
            ),
        ],
    )


def _process_models_tab() -> html.Div:
    """Process Models tab: the Process Time Models section (ADR 0048)."""
    return html.Div(
        children=[
            html.Div(
                id="mg-ptm-msg",
                className="mg-status-msg",
                style={"marginBottom": "10px"},
            ),
            _model_table(),
            html.Div(
                style={
                    "display": "flex",
                    "justifyContent": "flex-end",
                    "marginTop": "12px",
                },
                children=[_approve_button("mg-btn-approve-ptm-review")],
            ),
        ]
    )


def _resource_models_tab() -> html.Div:
    """Resource Models tab: the Resource Availability section (ADR 0045)."""
    return html.Div(
        children=[
            html.Div(
                id="mg-avr-msg",
                className="mg-status-msg",
                style={"marginBottom": "10px"},
            ),
            _mode_table(),
            html.Div(
                "Availability blocks",
                style={
                    "fontWeight": "bold",
                    "marginTop": "12px",
                    "marginBottom": "6px",
                },
            ),
            dcc.Graph(
                id="mg-avr-gantt",
                config={"displayModeBar": False},
                style={"height": "280px"},
            ),
            html.Div(
                style={
                    "display": "flex",
                    "justifyContent": "flex-end",
                    "marginTop": "12px",
                },
                children=[_approve_button("mg-btn-approve-availability-review")],
            ),
        ]
    )


def decisions_review_modal() -> list:
    """The automatic decisions review modal (placed with the app modals)."""
    return [
        html.Div(
            id="mg-adr-modal",
            style={"display": "none"},
            children=html.Div(
                style=MODAL_BACKDROP,
                children=html.Div(
                    style=MODAL_DIALOG_WIDE,
                    children=[
                        html.Label(
                            [
                                html.I(className="fas fa-clipboard-check me-2"),
                                "Automatic Decisions Review",
                            ],
                            className="mg-label",
                            style={
                                "fontSize": "14px",
                                "fontWeight": "bold",
                                "color": COL_NODE,
                            },
                        ),
                        dbc.Tabs(
                            id="mg-adr-tabs",
                            active_tab=_TAB_CLASSIFICATION,
                            children=[
                                dbc.Tab(
                                    label="Classification",
                                    tab_id=_TAB_CLASSIFICATION,
                                    children=_classification_tab(),
                                ),
                                dbc.Tab(
                                    label="Process Models",
                                    tab_id=_TAB_PROCESS_MODELS,
                                    children=_process_models_tab(),
                                ),
                                dbc.Tab(
                                    label="Resource Models",
                                    tab_id=_TAB_RESOURCE_MODELS,
                                    children=_resource_models_tab(),
                                ),
                            ],
                        ),
                        html.Div(
                            style={
                                "display": "flex",
                                "justifyContent": "flex-end",
                                "marginTop": "18px",
                            },
                            children=[
                                dbc.Button(
                                    [
                                        html.I(className="fas fa-times me-2"),
                                        "Close",
                                    ],
                                    id="mg-adr-btn-close",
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
        # families of the current subtype draft — the approve callback submits
        # sections only for families that took part in the review
        dcc.Store(id="mg-str-store-families", storage_type="session"),
    ]
