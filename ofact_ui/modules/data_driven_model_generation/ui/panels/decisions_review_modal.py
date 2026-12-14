# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""Automatic decisions review modal: one entry point for the pipeline's review
pause points (ADR 0041 subtype classification, ADR 0045 availability modes,
ADR 0048 process time models).

One modal, four tabs (user decisions 2026-11-27 and 2026-12-14):

* "Classification" — the subtype proposals of the families Process and
  Resource (ADR 0041), own Approve button.
* "Entities" — the recognized Resources, Parts (per entity type), Processes
  and Orders of the State Model once it is created; read-only, no Approve
  button (E-031 T-0332; tab name chosen by the user).
* "Process Models" — section "Process Time Models": the proposed process time
  model per Process (model type, fitted parameters, evidence) from the
  serialized artifact (ADR 0048), own Approve button; section "Transition
  Models": the proposed origins and destinations per Process, corrected by a
  multi-select of the Resources (ADR 0058), own Approve button; section
  "Resource Models": the Resource Groups per Process (Entity Types and main
  resource Entity Types), groups editable, addable and removable (ADR 0058),
  own Approve button. Both are shown only when the spec enables their review.
* "Resource Models" — section "Resource Availability": proposed availability
  modes per resource plus the blocks Gantt, both fed only by the serialized
  artifact (ADR 0045), own Approve button.

Every section is collapsed; only the section of the pending review opens.
Explanations sit in info icons next to the section titles, not as text blocks.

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
from ofact_ui.modules.shared.info_icon import info_icon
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
_TAB_DIGITAL_TWIN_OBJECTS = "digital-twin-objects"

# group key -> section title of the Digital Twin Objects tab
DIGITAL_TWIN_OBJECT_GROUPS: dict[str, str] = {
    "resources": "Resources",
    "parts": "Parts",
    "processes": "Processes",
    "orders": "Orders",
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


# sections of the modal; each is collapsed until its review is the current one
SECTION_KEYS = (
    "process",
    "resource",
    *(f"entities-{group}" for group in DIGITAL_TWIN_OBJECT_GROUPS),
    "ptm",
    "tmr",
    "rmr",
    "avr",
)

_SECTION_INFOS = {
    "process": "Click a class to correct the proposal. Only changed classes are "
    "saved as corrections.",
    "resource": "Click a class to correct the proposal. Only changed classes are "
    "saved as corrections. Moving resources become active moving resources in "
    "the model.",
    "ptm": "Click a model type or a value to correct the proposal. Only changed "
    "rows are saved as corrections.",
    "tmr": "Select a row and correct its origins and destinations below. "
    "Corrected cells are marked and saved as corrections.",
    "rmr": "One row per resource group. Select a row to correct its resource "
    "types and main resource types below, or add or remove a group. Corrected "
    "processes are marked and saved as corrections.",
    "avr": "Choose per resource how its working times are taken over. The chart "
    "shows the observed working times.",
}


def _collapsible(
    key: str,
    title: str,
    children: list,
    title_id: str | None = None,
    msg_id: str | None = None,
) -> html.Details:
    """A section that stays collapsed until its review is the current one.

    Args:
        key: Section key, part of the ``mg-adr-sec-<key>`` id.
        title: Visible section title.
        children: Section content.
        title_id: Id of the title span; defaults to ``mg-adr-title-<key>``.
        msg_id: Id of the review status line placed in the header, if any.

    Returns:
        The collapsed section.
    """
    heading = [html.Span(title, id=title_id or f"mg-adr-title-{key}")]
    if key in _SECTION_INFOS:
        heading.append(info_icon(f"mg-adr-info-{key}", _SECTION_INFOS[key]))
    if msg_id:
        heading.append(_status_msg(msg_id))
    return html.Details(
        id=f"mg-adr-sec-{key}",
        open=False,
        style=STEP_BOX,
        children=[
            html.Summary(heading, style={"fontWeight": "bold", "cursor": "pointer"}),
            html.Div(children, style={"marginTop": "6px"}),
        ],
    )


def _approve_row(*buttons) -> html.Div:
    """The button row at the end of a section."""
    return html.Div(
        style={
            "display": "flex",
            "justifyContent": "flex-end",
            "gap": "8px",
            "marginTop": "12px",
        },
        children=list(buttons),
    )


def _family_table(family: str) -> html.Details:
    """One family section of the Classification tab: class table."""
    title, class_strings = _FAMILIES[family]
    return _collapsible(
        family,
        title,
        msg_id="mg-str-msg" if family == "process" else f"mg-str-msg-{family}",
        children=[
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


def _mode_table() -> dash_table.DataTable:
    """The resource table of the Resource Availability section."""
    return dash_table.DataTable(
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
    )


def _approve_button(button_id: str) -> dbc.Button:
    """The section-local Approve button of one review (approvals stay per review)."""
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


def _status_msg(msg_id: str) -> html.Span:
    """The status line of one review, in its section header so it stays visible."""
    return html.Span(
        id=msg_id,
        className="mg-status-msg",
        style={"marginLeft": "12px", "fontWeight": "normal"},
    )


def _classification_tab() -> html.Div:
    """Classification tab: subtype proposals of the families Process and Resource."""
    families = [_family_table("process"), _family_table("resource")]
    return html.Div(
        children=[
            *families,
            _approve_row(_approve_button("mg-btn-approve-subtype-review")),
        ]
    )


def _model_table() -> dash_table.DataTable:
    """The process table of the Process Time Models section."""
    return dash_table.DataTable(
        id="mg-ptm-tbl-models",
        columns=[
            {"name": "Name", "id": "name", "editable": False},
            {"name": "Executions", "id": "executions", "editable": False},
            {"name": "Mean [s]", "id": "mean", "editable": False},
            {"name": "Std [s]", "id": "std", "editable": False},
            {"name": "Proposal", "id": "proposal", "editable": False},
            {
                "name": "Model type",
                "id": "model_type",
                "presentation": "dropdown",
                "editable": True,
            },
            {"name": "Value", "id": "value", "type": "numeric", "editable": True},
            {"name": "Mue", "id": "mue", "type": "numeric", "editable": True},
            {"name": "Sigma", "id": "sigma", "type": "numeric", "editable": True},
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
    )


def _process_time_model_section() -> html.Div:
    """The Process Time Models section."""
    return html.Div(
        children=[
            _collapsible(
                "ptm",
                "Process Time Models",
                msg_id="mg-ptm-msg",
                children=[
                    _model_table(),
                    _approve_row(_approve_button("mg-btn-approve-ptm-review")),
                ],
            ),
        ]
    )


def _labelled_multi_select(label: str, dropdown_id: str) -> html.Div:
    """A label above a multi-select dropdown of the editor row."""
    return html.Div(
        style={"flex": 1},
        children=[
            html.Label(label, style={"fontSize": "12px"}),
            dcc.Dropdown(id=dropdown_id, multi=True),
        ],
    )


def _transition_model_section() -> html.Div:
    """The Transition Models section; hidden until the review is on."""
    return html.Div(
        id="mg-tmr-section",
        style={"display": "none"},
        children=[
            _collapsible(
                "tmr",
                "Transition Models",
                msg_id="mg-tmr-msg",
                children=[
                    dash_table.DataTable(
                        id="mg-tmr-tbl",
                        columns=[
                            {"name": "Name", "id": "name"},
                            {"name": "Proposed origins", "id": "proposed_origins"},
                            {
                                "name": "Proposed destinations",
                                "id": "proposed_destinations",
                            },
                            {"name": "Origins", "id": "origins"},
                            {"name": "Destinations", "id": "destinations"},
                        ],
                        page_size=8,
                        sort_action="native",
                        editable=False,
                        style_table={"maxHeight": "240px", "overflowY": "auto"},
                        style_data={"whiteSpace": "normal", "height": "auto"},
                        **table_style(),
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "12px", "marginTop": "8px"},
                        children=[
                            _labelled_multi_select("Origins", "mg-tmr-dd-origins"),
                            _labelled_multi_select(
                                "Destinations", "mg-tmr-dd-destinations"
                            ),
                        ],
                    ),
                    _approve_row(_approve_button("mg-btn-approve-tmr-review")),
                ],
            ),
        ],
    )


def _resource_model_section() -> html.Div:
    """The Resource Models section; hidden until the review is on."""
    return html.Div(
        id="mg-rmr-section",
        style={"display": "none"},
        children=[
            dcc.Store(id="mg-rmr-store-proposal"),
            _collapsible(
                "rmr",
                "Resource Models",
                msg_id="mg-rmr-msg",
                children=[
                    dash_table.DataTable(
                        id="mg-rmr-tbl",
                        columns=[
                            {"name": "Process", "id": "process"},
                            {"name": "Resource types", "id": "resources_text"},
                            {"name": "Main resource types", "id": "main_text"},
                        ],
                        page_size=8,
                        sort_action="native",
                        editable=False,
                        style_table={"maxHeight": "240px", "overflowY": "auto"},
                        style_data={"whiteSpace": "normal", "height": "auto"},
                        **table_style(),
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "12px", "marginTop": "8px"},
                        children=[
                            _labelled_multi_select(
                                "Resource types", "mg-rmr-dd-resources"
                            ),
                            _labelled_multi_select(
                                "Main resource types", "mg-rmr-dd-main"
                            ),
                        ],
                    ),
                    _approve_row(
                        dbc.Button(
                            "Add group",
                            id="mg-rmr-btn-add",
                            n_clicks=0,
                            color="secondary",
                            size="sm",
                            outline=True,
                        ),
                        dbc.Button(
                            "Remove group",
                            id="mg-rmr-btn-remove",
                            n_clicks=0,
                            color="secondary",
                            size="sm",
                            outline=True,
                        ),
                        _approve_button("mg-btn-approve-rmr-review"),
                    ),
                ],
            ),
        ],
    )


def _process_models_tab() -> html.Div:
    """Process Models tab: process time, transition and resource models."""
    return html.Div(
        children=[
            _process_time_model_section(),
            _transition_model_section(),
            _resource_model_section(),
        ]
    )


def _resource_models_tab() -> html.Div:
    """Resource Models tab: the Resource Availability section."""
    return html.Div(
        children=[
            _collapsible(
                "avr",
                "Resource Availability",
                msg_id="mg-avr-msg",
                children=[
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
                    _approve_row(_approve_button("mg-btn-approve-availability-review")),
                ],
            ),
        ]
    )


def _digital_twin_object_table(group: str) -> html.Details:
    """One group section of the Entities tab (columns set on fill)."""
    return _collapsible(
        f"entities-{group}",
        DIGITAL_TWIN_OBJECT_GROUPS[group],
        [
            dash_table.DataTable(
                id=f"mg-dto-tbl-{group}",
                columns=[],
                data=[],
                page_size=8,
                sort_action="native",
                filter_action="native",
                editable=False,
                style_table={"maxHeight": "240px", "overflowY": "auto"},
                **table_style(),
            ),
        ],
        title_id=f"mg-dto-head-{group}",
    )


def _digital_twin_objects_tab() -> html.Div:
    """Entities tab: what the pipeline recognized (read-only)."""
    return html.Div(
        children=[
            html.Div(
                id="mg-dto-msg", className="mg-status-msg", style={"margin": "8px 0"}
            ),
            *[
                _digital_twin_object_table(group)
                for group in DIGITAL_TWIN_OBJECT_GROUPS
            ],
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
                                    label="Entities",
                                    tab_id=_TAB_DIGITAL_TWIN_OBJECTS,
                                    children=_digital_twin_objects_tab(),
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
