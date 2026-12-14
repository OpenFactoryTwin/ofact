# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""Automatic decisions review modal callbacks (ADR 0041 subtype, ADR 0045
availability, ADR 0048 process time models).

The modal (``mg-adr-*`` shell) opens automatically when any review step
becomes review-pending (detected via the exec-state store) — on the tab of the
pending review — or from the pipeline panel button. Each review keeps its own
Approve (the pipeline pauses at different points and the reviewed decisions
apply at different steps): rows that deviate from the proposal become persisted
overrides — through the ``PipelineRun`` approve methods, never by writing or
recomputing anything in the UI — closing the modal and resuming the paused run.

The Transition Models section of the Process Models tab shows the proposed
origins / destinations per Process (ADR 0058); a selected row is corrected
through two multi-selects of the Resources, corrected cells are marked. The
section stays hidden while the spec does not enable the review. The Resource
Models section below it shows one row per Resource Group of a Process; groups
are corrected, added and removed, the main resource types are chosen only from
the resource types of their group (ADR 0058).

The Digital Twin Objects tab lists the recognized Resources, Parts, Processes
and Orders of the State Model once it is created (read-only, E-031 T-0332).

The Gantt timeline renders only the serialized blocks of the artifact
(ADR 0041 UI contract; ADR 0045); the process time model table renders only
the serialized proposal and overrides (ADR 0048).
"""

from __future__ import annotations

import dash
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, html, no_update

from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model_review import (
    comparable_groups,
)

from . import execution_callbacks
from ..dash_app import app
from ..ui.components import ok
from ..ui.panels.decisions_review_modal import (
    DIGITAL_TWIN_OBJECT_GROUPS,
    SECTION_KEYS,
)
from ..utils import pipeline_runner, state_model_views

_HIDDEN = {"display": "none"}
_SHOWN = {"display": "block"}

_TAB_CLASSIFICATION = "classification"
_TAB_PROCESS_MODELS = "process-models"
_TAB_RESOURCE_MODELS = "resource-models"

_SUBTYPE_FAMILIES = ("process", "resource")

# parameter keys per reviewed model type (mirrors the backend setters)
_TYPE_PARAMETER_KEYS = {
    "SingleValue": ("value",),
    "NormalDistribution": ("mue", "sigma"),
    "AdvancedModel": ("value",),
}


# ── subtype helpers (Classification tab) ─────────────────────────────────────


def _subtype_rows(proposal: dict | None, overrides: dict | None) -> list[dict]:
    """Table rows of one subtype family: name, proposal and the reviewed class."""
    return [
        {
            "name": name,
            "proposal": class_string,
            "class": (overrides or {}).get(name) or class_string,
        }
        for name, class_string in sorted((proposal or {}).items())
    ]


def _subtype_families(review: dict) -> set[str]:
    """Families that took part in the current review draft."""
    proposal = review.get("proposal") or {}
    overrides = review.get("overrides") or {}
    return {
        family
        for family in _SUBTYPE_FAMILIES
        if proposal.get(family) or overrides.get(family)
    }


def _subtype_overrides_from_rows(rows: list[dict] | None) -> dict[str, str]:
    """Reviewed classes that deviate from the proposal (ADR 0041).

    The result is the COMPLETE override section of the family: reverting a
    row back to the proposal removes its override again.
    """
    return {
        row["name"]: row["class"]
        for row in rows or []
        if row.get("class") and row["class"] != row.get("proposal")
    }


def _subtype_msg_for(review: dict):
    """Status message of the Classification tab for the current draft."""
    status = review.get("status")
    if status == "pending":
        return html.Span(
            "⚠️ The subtype proposal changed since the last review — "
            "correct and approve.",
            style={"color": "#d4a017", "fontWeight": "bold"},
        )
    if status == "reviewed":
        reviewed_at = review.get("reviewed_at") or "unknown"
        return ok(
            f"Subtype assignments reviewed at {reviewed_at} — "
            "up to date, nothing to do."
        )
    if status == "none":
        return html.Span(
            "No subtype review artifact yet — run the pipeline first.",
            style={"color": "#7f8c8d"},
        )
    return html.Span(
        f"❌ {review.get('msg', 'Unknown error')}",
        style={"color": "#c0392b"},
    )


# ── availability helpers (Resource Models tab) ──────────────────────────────


def _availability_rows(review: dict) -> list[dict]:
    """Table rows per resource: name, evidence, proposal and reviewed mode."""
    proposal = review.get("proposal") or {}
    overrides = review.get("overrides") or {}
    characteristics = review.get("characteristics") or {}
    rows = []
    for name, entry in sorted(proposal.items()):
        proposed_mode = (entry or {}).get("mode") if isinstance(entry, dict) else entry
        evidence = characteristics.get(name) or {}
        rows.append(
            {
                "name": name,
                "observed_days": evidence.get("observed_days", ""),
                "proposal": proposed_mode,
                "mode": overrides.get(name) or proposed_mode,
            }
        )
    return rows


def _availability_overrides_from_rows(rows: list[dict] | None) -> dict[str, str]:
    """Reviewed modes that deviate from the proposal (ADR 0041 semantics).

    The result is the COMPLETE override section: reverting a row back to the
    proposal removes its override again.
    """
    return {
        row["name"]: row["mode"]
        for row in rows or []
        if row.get("mode") and row["mode"] != row.get("proposal")
    }


def _gantt_figure(blocks: dict) -> object:
    """The blocks timeline per resource — serialized data only, never recomputed."""
    records = [
        {
            "resource": resource_name,
            "start": pd.Timestamp(block["start"]),
            "end": pd.Timestamp(block["end"]),
            "operations": block["operations"],
        }
        for resource_name, resource_blocks in (blocks or {}).items()
        for block in resource_blocks
    ]
    if not records:
        figure = go.Figure()
        figure.add_annotation(
            text="No availability blocks in the artifact",
            showarrow=False,
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
        )
        return figure
    figure = px.timeline(
        pd.DataFrame(records),
        x_start="start",
        x_end="end",
        y="resource",
        color="resource",
    )
    figure.update_yaxes(autorange="reversed")
    figure.update_layout(showlegend=False, margin={"l": 10, "r": 10, "t": 10, "b": 10})
    return figure


def _availability_msg_for(review: dict):
    """Status message of the Resource Availability section for the draft."""
    status = review.get("status")
    if status == "pending":
        return html.Span(
            "⚠️ The proposed availability modes changed since the last "
            "review — correct and approve.",
            style={"color": "#d4a017", "fontWeight": "bold"},
        )
    if status == "reviewed":
        reviewed_at = review.get("reviewed_at") or "unknown"
        return ok(
            f"Availability modes reviewed at {reviewed_at} — up to date, nothing to do."
        )
    if status == "none":
        return html.Span(
            "No availability artifact yet — run the pipeline first.",
            style={"color": "#7f8c8d"},
        )
    return html.Span(
        f"❌ {review.get('msg', 'Unknown error')}",
        style={"color": "#c0392b"},
    )


# ── process time model helpers (Process Models tab) ─────────────────────────


def _ptm_rows(review: dict) -> list[dict]:
    """Table rows per process: evidence, proposal and the reviewed model."""
    proposal = review.get("proposal") or {}
    overrides = review.get("overrides") or {}
    rows = []
    for name, entry in sorted(proposal.items()):
        entry = entry or {}
        parameters = entry.get("parameters") or {}
        override = overrides.get(name) or {}
        row = {
            "name": name,
            "executions": (entry.get("evidence") or {}).get("executions", ""),
            "mean": (entry.get("evidence") or {}).get("mean", ""),
            "std": (entry.get("evidence") or {}).get("std", ""),
            "proposal": entry.get("model_type"),
            "model_type": override.get("model_type") or entry.get("model_type"),
            # hidden: fitted parameters of the proposal (deviation baseline)
            "proposal_parameters": dict(parameters),
        }
        for key in ("value", "mue", "sigma"):
            row[key] = (override.get("parameters") or parameters).get(key, "")
        rows.append(row)
    return rows


def _ptm_overrides_from_rows(rows: list[dict] | None) -> dict[str, dict]:
    """Reviewed models that deviate from the proposal (ADR 0041 semantics).

    The result is the COMPLETE override section: reverting a row back to the
    proposal removes its override again. Parameter cells that keep the fitted
    value are no deviation; a changed model type is, and its parameter cells
    are only persisted when filled (empty ones fall back to the fitted values).
    """
    overrides = {}
    for row in rows or []:
        name = row.get("name")
        proposal = row.get("proposal")
        if not name or not proposal:
            continue
        model_type = row.get("model_type") or proposal
        type_unchanged = model_type == proposal
        fitted = row.get("proposal_parameters") or {}
        parameters = {}
        for key in _TYPE_PARAMETER_KEYS.get(model_type, ()):
            raw = row.get(key)
            if raw in (None, ""):
                continue
            value = float(raw)
            if type_unchanged and key in fitted and value == fitted[key]:
                continue  # untouched prefill: no deviation
            parameters[key] = value
        if type_unchanged and not parameters:
            continue
        entry = {"model_type": model_type}
        if parameters:
            entry["parameters"] = parameters
        overrides[name] = entry
    return overrides


def _ptm_msg_for(review: dict):
    """Status message of the Process Time Models section for the draft."""
    status = review.get("status")
    if status == "pending":
        return html.Span(
            "⚠️ The proposed process time models changed since the last "
            "review — correct and approve.",
            style={"color": "#d4a017", "fontWeight": "bold"},
        )
    if status == "reviewed":
        reviewed_at = review.get("reviewed_at") or "unknown"
        return ok(
            f"Process time models reviewed at {reviewed_at} — "
            "up to date, nothing to do."
        )
    if status == "none":
        return html.Span(
            "No process time model artifact yet — run the pipeline first.",
            style={"color": "#7f8c8d"},
        )
    return html.Span(
        f"❌ {review.get('msg', 'Unknown error')}",
        style={"color": "#c0392b"},
    )


def _open_response(
    subtype_review: dict,
    availability_review: dict,
    process_time_model_review: dict,
    from_button: bool,
    transition_model_review: dict | None = None,
    resource_model_review: dict | None = None,
) -> tuple:
    """The open payload of the modal, or None when it must stay closed.

    The tab of a pending review wins the initial tab selection (the pipeline
    pauses at the first pending review, so only one is pending at a time); via
    button with nothing pending the modal opens on the Classification tab.
    """
    subtype_pending = subtype_review.get("status") == "pending"
    availability_pending = availability_review.get("status") == "pending"
    ptm_pending = process_time_model_review.get("status") == "pending"
    tm_pending = (transition_model_review or {}).get("status") == "pending"
    rm_pending = (resource_model_review or {}).get("status") == "pending"
    if not from_button and not (
        subtype_pending
        or availability_pending
        or ptm_pending
        or tm_pending
        or rm_pending
    ):
        return None

    if availability_pending and not subtype_pending:
        active_tab = _TAB_RESOURCE_MODELS
    elif (
        (ptm_pending or tm_pending or rm_pending)
        and not subtype_pending
        and not availability_pending
    ):
        active_tab = _TAB_PROCESS_MODELS
    else:
        active_tab = _TAB_CLASSIFICATION

    proposal = subtype_review.get("proposal") or {}
    overrides = subtype_review.get("overrides") or {}
    return (
        _SHOWN,
        active_tab,
        _subtype_msg_for(subtype_review),
        _subtype_rows(proposal.get("process"), overrides.get("process")),
        _subtype_rows(proposal.get("resource"), overrides.get("resource")),
        sorted(_subtype_families(subtype_review)),
        _availability_msg_for(availability_review),
        _availability_rows(availability_review),
        _gantt_figure(availability_review.get("blocks")),
        _ptm_msg_for(process_time_model_review),
        _ptm_rows(process_time_model_review),
    )


@app.callback(
    Output("mg-adr-modal", "style"),
    Output("mg-adr-tabs", "active_tab"),
    Output("mg-str-msg", "children"),
    Output("mg-str-tbl-process", "data"),
    Output("mg-str-tbl-resource", "data"),
    Output("mg-str-store-families", "data"),
    Output("mg-avr-msg", "children"),
    Output("mg-avr-tbl-modes", "data"),
    Output("mg-avr-gantt", "figure"),
    Output("mg-ptm-msg", "children"),
    Output("mg-ptm-tbl-models", "data"),
    Input("mg-store-exec-state", "data"),
    Input("mg-btn-open-decisions-review", "n_clicks"),
    prevent_initial_call=True,
)
def open_decisions_review(_exec_state, _clicks):
    """Open the modal (auto on a review-pending step, or via the panel button)."""
    from_button = dash.ctx.triggered_id == "mg-btn-open-decisions-review"
    response = _open_response(
        pipeline_runner.get_subtype_review(),
        pipeline_runner.get_availability_review(),
        pipeline_runner.get_process_time_model_review(),
        from_button,
        pipeline_runner.get_transition_model_review(),
        pipeline_runner.get_resource_model_review(),
    )
    if response is None:
        return (no_update,) * 11
    return response


@app.callback(
    Output("mg-adr-modal", "style", allow_duplicate=True),
    Output("mg-str-msg", "children", allow_duplicate=True),
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Input("mg-btn-approve-subtype-review", "n_clicks"),
    State("mg-str-tbl-process", "data"),
    State("mg-str-tbl-resource", "data"),
    State("mg-str-store-families", "data"),
    prevent_initial_call=True,
)
def approve_subtype_review(_, process_rows, resource_rows, families):
    """Persist the reviewed subclasses, close the modal and resume the run."""
    families = set(families or [])
    if pipeline_runner.get_subtype_review().get("status") != "pending":
        return (
            no_update,
            html.Span("⏭️ No subtype review is pending.", style={"color": "#7f8c8d"}),
            no_update,
            no_update,
        )

    result = pipeline_runner.approve_subtype_review(
        process_overrides=(
            _subtype_overrides_from_rows(process_rows)
            if "process" in families
            else None
        ),
        resource_overrides=(
            _subtype_overrides_from_rows(resource_rows)
            if "resource" in families
            else None
        ),
    )
    if result.get("status") == "done":
        # resume the paused run and re-enable the status poller
        execution_callbacks.launch_review_resume()
        return (
            _HIDDEN,
            ok("Subtype assignments approved — continuing the pipeline."),
            pipeline_runner.get_status(),
            False,
        )
    return (
        no_update,
        html.Span(
            f"❌ {result.get('msg', 'Approval failed.')}",
            style={"color": "#c0392b"},
        ),
        no_update,
        no_update,
    )


@app.callback(
    Output("mg-adr-modal", "style", allow_duplicate=True),
    Output("mg-avr-msg", "children", allow_duplicate=True),
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Input("mg-btn-approve-availability-review", "n_clicks"),
    State("mg-avr-tbl-modes", "data"),
    prevent_initial_call=True,
)
def approve_availability_review(_, rows):
    """Persist the reviewed modes, close the modal and resume the run."""
    if pipeline_runner.get_availability_review().get("status") != "pending":
        return (
            no_update,
            html.Span(
                "⏭️ No availability review is pending.", style={"color": "#7f8c8d"}
            ),
            no_update,
            no_update,
        )

    result = pipeline_runner.approve_availability_review(
        resources=_availability_overrides_from_rows(rows)
    )
    if result.get("status") == "done":
        # resume the paused run and re-enable the status poller
        execution_callbacks.launch_review_resume()
        return (
            _HIDDEN,
            ok("Availability modes approved — continuing the pipeline."),
            pipeline_runner.get_status(),
            False,
        )
    return (
        no_update,
        html.Span(
            f"❌ {result.get('msg', 'Approval failed.')}",
            style={"color": "#c0392b"},
        ),
        no_update,
        no_update,
    )


@app.callback(
    Output("mg-adr-modal", "style", allow_duplicate=True),
    Output("mg-ptm-msg", "children", allow_duplicate=True),
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Input("mg-btn-approve-ptm-review", "n_clicks"),
    State("mg-ptm-tbl-models", "data"),
    prevent_initial_call=True,
)
def approve_process_time_model_review(_, rows):
    """Persist the reviewed models, close the modal and resume the run."""
    if pipeline_runner.get_process_time_model_review().get("status") != "pending":
        return (
            no_update,
            html.Span(
                "⏭️ No process time model review pending.", style={"color": "#7f8c8d"}
            ),
            no_update,
            no_update,
        )

    result = pipeline_runner.approve_process_time_model_review(
        processes=_ptm_overrides_from_rows(rows)
    )
    if result.get("status") == "done":
        # resume the paused run and re-enable the status poller
        execution_callbacks.launch_review_resume()
        return (
            _HIDDEN,
            ok("Process time models approved — continuing the pipeline."),
            pipeline_runner.get_status(),
            False,
        )
    return (
        no_update,
        html.Span(
            f"❌ {result.get('msg', 'Approval failed.')}",
            style={"color": "#c0392b"},
        ),
        no_update,
        no_update,
    )


# ── transition model helpers (Process Models tab, ADR 0058) ─────────────────

_TRANSITION_KEYS = ("origins", "destinations")
_CHANGED_CELL = {"backgroundColor": "#fdf2d0", "fontWeight": "bold"}


def _tmr_row(name: str, proposal: dict, reviewed: dict) -> dict:
    """One table row; the lists stay hidden beside their display strings."""
    row = {"id": name, "name": name, "proposal": proposal, "reviewed": reviewed}
    for key in _TRANSITION_KEYS:
        row[f"proposed_{key}"] = ", ".join(proposal[key])
        row[key] = ", ".join(reviewed[key])
    return row


def _tmr_rows(review: dict) -> list[dict]:
    """Table rows per Process: the proposal and the reviewed origins / destinations."""
    overrides = review.get("overrides") or {}
    rows = []
    for name, entry in sorted((review.get("proposal") or {}).items()):
        proposal = {key: list((entry or {}).get(key) or []) for key in _TRANSITION_KEYS}
        override = overrides.get(name) or {}
        reviewed = {
            key: list(override.get(key, proposal[key])) for key in _TRANSITION_KEYS
        }
        rows.append(_tmr_row(name, proposal, reviewed))
    return rows


def _tmr_changed_keys(row: dict) -> list[str]:
    """The keys of a row whose reviewed Resources deviate from the proposal."""
    return [
        key
        for key in _TRANSITION_KEYS
        if set(row["reviewed"][key]) != set(row["proposal"][key])
    ]


def _tmr_styles(rows: list[dict] | None) -> list[dict]:
    """Conditional styles that mark the corrected cells as overrides."""
    styles = []
    for row in rows or []:
        name = str(row["name"]).replace('"', '\\"')
        for key in _tmr_changed_keys(row):
            styles.append(
                {
                    "if": {"filter_query": f'{{name}} = "{name}"', "column_id": key},
                    **_CHANGED_CELL,
                }
            )
    return styles


def _tmr_overrides_from_rows(rows: list[dict] | None) -> dict[str, dict]:
    """The COMPLETE override section: only the deviating keys per Process."""
    overrides = {}
    for row in rows or []:
        changed = _tmr_changed_keys(row)
        if changed:
            overrides[row["name"]] = {
                key: list(row["reviewed"][key]) for key in changed
            }
    return overrides


def _tmr_with_selection(
    rows: list[dict], name: str, origins: list | None, destinations: list | None
) -> list[dict]:
    """The rows with the multi-select values written into the row of ``name``."""
    updated = []
    for row in rows:
        if row["name"] == name:
            reviewed = {
                "origins": list(origins or []),
                "destinations": list(destinations or []),
            }
            row = _tmr_row(name, row["proposal"], reviewed)
        updated.append(row)
    return updated


def _tmr_msg_for(review: dict):
    """Status message of the Transition Models section."""
    status = review.get("status")
    if status == "pending":
        return html.Span(
            "⚠️ The proposed transition models changed since the last review "
            "— correct and approve.",
            style={"color": "#d4a017", "fontWeight": "bold"},
        )
    if status == "reviewed":
        reviewed_at = review.get("reviewed_at") or "unknown"
        return ok(
            f"Transition models reviewed at {reviewed_at} — up to date, nothing to do."
        )
    if status == "none":
        return html.Span(
            "No transition model artifact yet — run the pipeline first.",
            style={"color": "#7f8c8d"},
        )
    return html.Span(
        f"❌ {review.get('msg', 'Unknown error')}", style={"color": "#c0392b"}
    )


def _tmr_payload(review: dict) -> tuple:
    """Section style, message, rows, marked cells and Resource options."""
    if review.get("status") == "off":
        return (_HIDDEN, "", [], [], [], [])
    rows = _tmr_rows(review)
    options = [{"label": name, "value": name} for name in review.get("resources") or []]
    return (_SHOWN, _tmr_msg_for(review), rows, _tmr_styles(rows), options, options)


@app.callback(
    Output("mg-tmr-section", "style"),
    Output("mg-tmr-msg", "children"),
    Output("mg-tmr-tbl", "data"),
    Output("mg-tmr-tbl", "style_data_conditional"),
    Output("mg-tmr-dd-origins", "options"),
    Output("mg-tmr-dd-destinations", "options"),
    Input("mg-store-exec-state", "data"),
    Input("mg-btn-open-decisions-review", "n_clicks"),
    prevent_initial_call=True,
)
def fill_transition_models(_exec_state, _clicks):
    """Fill the section on open (button) or when its review becomes pending."""
    review = pipeline_runner.get_transition_model_review()
    from_button = dash.ctx.triggered_id == "mg-btn-open-decisions-review"
    if not from_button and review.get("status") != "pending":
        return (no_update,) * 6  # keeps in-progress corrections
    return _tmr_payload(review)


@app.callback(
    Output("mg-tmr-dd-origins", "value"),
    Output("mg-tmr-dd-destinations", "value"),
    Input("mg-tmr-tbl", "active_cell"),
    State("mg-tmr-tbl", "data"),
    prevent_initial_call=True,
)
def select_transition_row(active_cell, rows):
    """Load the reviewed Resources of the selected row into the multi-selects."""
    name = (active_cell or {}).get("row_id")
    row = next((row for row in rows or [] if row["name"] == name), None)
    if row is None:
        return no_update, no_update
    return row["reviewed"]["origins"], row["reviewed"]["destinations"]


@app.callback(
    Output("mg-tmr-tbl", "data", allow_duplicate=True),
    Output("mg-tmr-tbl", "style_data_conditional", allow_duplicate=True),
    Input("mg-tmr-dd-origins", "value"),
    Input("mg-tmr-dd-destinations", "value"),
    State("mg-tmr-tbl", "active_cell"),
    State("mg-tmr-tbl", "data"),
    prevent_initial_call=True,
)
def apply_transition_selection(origins, destinations, active_cell, rows):
    """Write the multi-select values into the selected row and mark the change."""
    name = (active_cell or {}).get("row_id")
    if name is None or not rows:
        return no_update, no_update
    rows = _tmr_with_selection(rows, name, origins, destinations)
    return rows, _tmr_styles(rows)


@app.callback(
    Output("mg-adr-modal", "style", allow_duplicate=True),
    Output("mg-tmr-msg", "children", allow_duplicate=True),
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Input("mg-btn-approve-tmr-review", "n_clicks"),
    State("mg-tmr-tbl", "data"),
    prevent_initial_call=True,
)
def approve_transition_model_review(_, rows):
    """Persist the reviewed transitions, close the modal and resume the run."""
    if pipeline_runner.get_transition_model_review().get("status") != "pending":
        return (
            no_update,
            html.Span(
                "⏭️ No transition model review pending.", style={"color": "#7f8c8d"}
            ),
            no_update,
            no_update,
        )
    result = pipeline_runner.approve_transition_model_review(
        processes=_tmr_overrides_from_rows(rows)
    )
    if result.get("status") == "done":
        execution_callbacks.launch_review_resume()
        return (
            _HIDDEN,
            ok("Transition models approved — continuing the pipeline."),
            pipeline_runner.get_status(),
            False,
        )
    return (
        no_update,
        html.Span(
            f"❌ {result.get('msg', 'Approval failed.')}", style={"color": "#c0392b"}
        ),
        no_update,
        no_update,
    )


# ── resource model helpers (Process Models tab, ADR 0058) ───────────────────


def _rmr_row(row_id: str, process: str, resources: list, main_resources: list) -> dict:
    """One table row per Resource Group; the lists stay beside their texts."""
    main_resources = [name for name in main_resources if name in resources]
    return {
        "id": row_id,
        "process": process,
        "resources": list(resources),
        "main_resources": main_resources,
        "resources_text": ", ".join(resources),
        "main_text": ", ".join(main_resources),
    }


def _rmr_rows(review: dict) -> list[dict]:
    """Rows of the reviewed groups (override, else proposal) per Process."""
    overrides = review.get("overrides") or {}
    rows = []
    for process, proposal in sorted((review.get("proposal") or {}).items()):
        for group in overrides.get(process) or proposal or []:
            rows.append(
                _rmr_row(
                    f"{process}#{len(rows)}",
                    process,
                    group.get("resources") or [],
                    group.get("main_resources") or [],
                )
            )
    return rows


def _rmr_groups_by_process(rows: list[dict] | None) -> dict[str, list[dict]]:
    groups = {}
    for row in rows or []:
        groups.setdefault(row["process"], []).append(
            {"resources": row["resources"], "main_resources": row["main_resources"]}
        )
    return groups


def _rmr_changed_processes(rows: list[dict] | None, proposal: dict | None) -> list:
    """The processes whose reviewed groups deviate from the proposal."""
    proposal = proposal or {}
    return sorted(
        process
        for process, groups in _rmr_groups_by_process(rows).items()
        if comparable_groups(groups) != comparable_groups(proposal.get(process))
    )


def _rmr_styles(rows: list[dict] | None, proposal: dict | None) -> list[dict]:
    """Conditional styles that mark the rows of corrected processes."""
    return [
        {
            "if": {
                "filter_query": '{process} = "%s"' % process.replace('"', chr(92) + '"')
            },
            **_CHANGED_CELL,
        }
        for process in _rmr_changed_processes(rows, proposal)
    ]


def _rmr_overrides_from_rows(rows: list[dict] | None, proposal: dict | None) -> dict:
    """The COMPLETE override section: all groups of each corrected Process."""
    groups = _rmr_groups_by_process(rows)
    return {
        process: groups[process] for process in _rmr_changed_processes(rows, proposal)
    }


def _rmr_with_selection(
    rows: list[dict], row_id: str, resources: list | None, main_resources: list | None
) -> list[dict]:
    """The rows with the multi-select values written into the row ``row_id``."""
    return [
        _rmr_row(row_id, row["process"], resources or [], main_resources or [])
        if row["id"] == row_id
        else row
        for row in rows
    ]


def _rmr_with_added_group(rows: list[dict], row_id: str) -> list[dict]:
    """The rows with an empty group added to the Process of ``row_id``."""
    updated = []
    next_index = 1 + max(int(row["id"].rsplit("#", 1)[1]) for row in rows)
    for row in rows:
        updated.append(row)
        if row["id"] == row_id:
            updated.append(
                _rmr_row(f"{row['process']}#{next_index}", row["process"], [], [])
            )
    return updated


def _rmr_without_group(rows: list[dict], row_id: str) -> list[dict]:
    """The rows without the group ``row_id``; the last group of a Process stays."""
    row = next((row for row in rows if row["id"] == row_id), None)
    if row is None or sum(r["process"] == row["process"] for r in rows) < 2:
        return rows
    return [r for r in rows if r["id"] != row_id]


def _rmr_msg_for(review: dict):
    """Status message of the Resource Models section."""
    status = review.get("status")
    if status == "pending":
        return html.Span(
            "⚠️ The proposed resource groups changed since the last review "
            "— correct and approve.",
            style={"color": "#d4a017", "fontWeight": "bold"},
        )
    if status == "reviewed":
        reviewed_at = review.get("reviewed_at") or "unknown"
        return ok(
            f"Resource models reviewed at {reviewed_at} — up to date, nothing to do."
        )
    if status == "none":
        return html.Span(
            "No resource model artifact yet — run the pipeline first.",
            style={"color": "#7f8c8d"},
        )
    return html.Span(
        f"❌ {review.get('msg', 'Unknown error')}", style={"color": "#c0392b"}
    )


def _rmr_payload(review: dict) -> tuple:
    """Section style, message, rows, marked rows, proposal and type options."""
    if review.get("status") == "off":
        return (_HIDDEN, "", [], [], {}, [])
    proposal = review.get("proposal") or {}
    rows = _rmr_rows(review)
    options = [{"label": n, "value": n} for n in review.get("entity_types") or []]
    return (
        _SHOWN,
        _rmr_msg_for(review),
        rows,
        _rmr_styles(rows, proposal),
        proposal,
        options,
    )


def _selected_row(active_cell: dict | None, rows: list[dict] | None) -> dict | None:
    row_id = (active_cell or {}).get("row_id")
    return next((row for row in rows or [] if row["id"] == row_id), None)


@app.callback(
    Output("mg-rmr-section", "style"),
    Output("mg-rmr-msg", "children"),
    Output("mg-rmr-tbl", "data"),
    Output("mg-rmr-tbl", "style_data_conditional"),
    Output("mg-rmr-store-proposal", "data"),
    Output("mg-rmr-dd-resources", "options"),
    Input("mg-store-exec-state", "data"),
    Input("mg-btn-open-decisions-review", "n_clicks"),
    prevent_initial_call=True,
)
def fill_resource_models(_exec_state, _clicks):
    """Fill the section on open (button) or when its review becomes pending."""
    review = pipeline_runner.get_resource_model_review()
    from_button = dash.ctx.triggered_id == "mg-btn-open-decisions-review"
    if not from_button and review.get("status") != "pending":
        return (no_update,) * 6  # keeps in-progress corrections
    return _rmr_payload(review)


@app.callback(
    Output("mg-rmr-dd-resources", "value"),
    Output("mg-rmr-dd-main", "value"),
    Output("mg-rmr-dd-main", "options"),
    Input("mg-rmr-tbl", "active_cell"),
    State("mg-rmr-tbl", "data"),
    prevent_initial_call=True,
)
def select_resource_group_row(active_cell, rows):
    """Load the selected group into the multi-selects."""
    row = _selected_row(active_cell, rows)
    if row is None:
        return no_update, no_update, no_update
    options = [{"label": n, "value": n} for n in row["resources"]]
    return row["resources"], row["main_resources"], options


@app.callback(
    Output("mg-rmr-tbl", "data", allow_duplicate=True),
    Output("mg-rmr-tbl", "style_data_conditional", allow_duplicate=True),
    Output("mg-rmr-dd-main", "options", allow_duplicate=True),
    Output("mg-rmr-dd-main", "value", allow_duplicate=True),
    Input("mg-rmr-dd-resources", "value"),
    Input("mg-rmr-dd-main", "value"),
    State("mg-rmr-tbl", "active_cell"),
    State("mg-rmr-tbl", "data"),
    State("mg-rmr-store-proposal", "data"),
    prevent_initial_call=True,
)
def apply_resource_group_selection(
    resources, main_resources, active_cell, rows, proposal
):
    """Write the selection into the group; main types stay within the group."""
    row = _selected_row(active_cell, rows)
    if row is None:
        return no_update, no_update, no_update, no_update
    rows = _rmr_with_selection(rows, row["id"], resources, main_resources)
    updated = next(r for r in rows if r["id"] == row["id"])
    options = [{"label": n, "value": n} for n in updated["resources"]]
    return rows, _rmr_styles(rows, proposal), options, updated["main_resources"]


@app.callback(
    Output("mg-rmr-tbl", "data", allow_duplicate=True),
    Output("mg-rmr-tbl", "style_data_conditional", allow_duplicate=True),
    Input("mg-rmr-btn-add", "n_clicks"),
    Input("mg-rmr-btn-remove", "n_clicks"),
    State("mg-rmr-tbl", "active_cell"),
    State("mg-rmr-tbl", "data"),
    State("mg-rmr-store-proposal", "data"),
    prevent_initial_call=True,
)
def edit_resource_groups(_add, _remove, active_cell, rows, proposal):
    """Add an empty group to, or remove the selected group from, its Process."""
    row = _selected_row(active_cell, rows)
    if row is None:
        return no_update, no_update
    if dash.ctx.triggered_id == "mg-rmr-btn-add":
        rows = _rmr_with_added_group(rows, row["id"])
    else:
        rows = _rmr_without_group(rows, row["id"])
    return rows, _rmr_styles(rows, proposal)


@app.callback(
    Output("mg-adr-modal", "style", allow_duplicate=True),
    Output("mg-rmr-msg", "children", allow_duplicate=True),
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Input("mg-btn-approve-rmr-review", "n_clicks"),
    State("mg-rmr-tbl", "data"),
    State("mg-rmr-store-proposal", "data"),
    prevent_initial_call=True,
)
def approve_resource_model_review(_, rows, proposal):
    """Persist the reviewed groups, close the modal and resume the run."""
    if pipeline_runner.get_resource_model_review().get("status") != "pending":
        return (
            no_update,
            html.Span(
                "⏭️ No resource model review pending.", style={"color": "#7f8c8d"}
            ),
            no_update,
            no_update,
        )
    result = pipeline_runner.approve_resource_model_review(
        processes=_rmr_overrides_from_rows(rows, proposal)
    )
    if result.get("status") == "done":
        execution_callbacks.launch_review_resume()
        return (
            _HIDDEN,
            ok("Resource models approved — continuing the pipeline."),
            pipeline_runner.get_status(),
            False,
        )
    return (
        no_update,
        html.Span(
            f"❌ {result.get('msg', 'Approval failed.')}", style={"color": "#c0392b"}
        ),
        no_update,
        no_update,
    )


# ── Digital Twin Objects tab (E-031 T-0332) ──────────────────────────────────

_DIGITAL_TWIN_OBJECT_VIEWS = {
    "resources": state_model_views.resources,
    "parts": state_model_views.parts,
    "processes": state_model_views.processes,
    "orders": state_model_views.orders,
}


def _digital_twin_objects_payload(state_model) -> tuple:
    """Message plus heading, rows and columns per group of the tab.

    Args:
        state_model: The created State Model, or None before its creation.

    Returns:
        ``(msg, head, rows, columns, ...)`` with one triple per group in the
        order of ``DIGITAL_TWIN_OBJECT_GROUPS``.
    """
    if state_model is None:
        payload = [
            html.Span("Available after State Model Creation.", style={"color": "#888"})
        ]
        for title in DIGITAL_TWIN_OBJECT_GROUPS.values():
            payload += [title, [], []]
        return tuple(payload)

    payload = [""]
    for group, title in DIGITAL_TWIN_OBJECT_GROUPS.items():
        table = _DIGITAL_TWIN_OBJECT_VIEWS[group](state_model)
        count = int(table["parts"].sum()) if group == "parts" else len(table)
        payload += [
            f"{title} ({count})",
            table.to_dict("records"),
            [{"name": column, "id": column} for column in table.columns],
        ]
    return tuple(payload)


_DIGITAL_TWIN_OBJECT_OUTPUTS = [Output("mg-dto-msg", "children")] + [
    Output(f"mg-dto-{part}-{group}", prop)
    for group in DIGITAL_TWIN_OBJECT_GROUPS
    for part, prop in (("head", "children"), ("tbl", "data"), ("tbl", "columns"))
]


@app.callback(
    *_DIGITAL_TWIN_OBJECT_OUTPUTS,
    Input("mg-store-exec-state", "data"),
    Input("mg-btn-open-decisions-review", "n_clicks"),
)
def fill_digital_twin_objects(_exec_state, _clicks):
    """Fill the Digital Twin Objects tab as soon as the State Model is created."""
    try:
        return _digital_twin_objects_payload(pipeline_runner.get_created_state_model())
    except Exception as exc:  # noqa: BLE001 — a view never breaks the modal
        payload = list(_digital_twin_objects_payload(None))
        payload[0] = html.Span(
            f"Entities could not be listed: {exc}",
            style={"color": "#c0392b"},
        )
        return tuple(payload)


# ── collapsed sections: only the current review opens ───────────────────────


def _open_sections(
    subtype_review: dict,
    availability_review: dict,
    process_time_model_review: dict,
    transition_model_review: dict,
    resource_model_review: dict,
) -> dict[str, bool] | None:
    """Which sections are open: those of the pending review, all others closed.

    Returns:
        ``{section key: open}`` for every section, or None when no review is
        pending.
    """
    open_keys = set()
    if subtype_review.get("status") == "pending":
        open_keys |= _subtype_families(subtype_review) or {"process", "resource"}
    pending = {
        "avr": availability_review,
        "ptm": process_time_model_review,
        "tmr": transition_model_review,
        "rmr": resource_model_review,
    }
    open_keys |= {
        key for key, review in pending.items() if review.get("status") == "pending"
    }
    if not open_keys:
        return None
    return {key: key in open_keys for key in SECTION_KEYS}


@app.callback(
    *[Output(f"mg-adr-sec-{key}", "open") for key in SECTION_KEYS],
    Input("mg-store-exec-state", "data"),
    Input("mg-btn-open-decisions-review", "n_clicks"),
    prevent_initial_call=True,
)
def expand_current_sections(_exec_state, _clicks):
    """Collapse every section except the one of the pending review."""
    sections = _open_sections(
        pipeline_runner.get_subtype_review(),
        pipeline_runner.get_availability_review(),
        pipeline_runner.get_process_time_model_review(),
        pipeline_runner.get_transition_model_review(),
        pipeline_runner.get_resource_model_review(),
    )
    if sections is None:
        if dash.ctx.triggered_id == "mg-btn-open-decisions-review":
            return (False,) * len(SECTION_KEYS)  # nothing pending: all collapsed
        return (no_update,) * len(SECTION_KEYS)  # keeps what the user opened
    return tuple(sections[key] for key in SECTION_KEYS)


@app.callback(
    Output("mg-adr-modal", "style", allow_duplicate=True),
    Input("mg-adr-btn-close", "n_clicks"),
    prevent_initial_call=True,
)
def close_decisions_review(_):
    """Close the modal without approving — pending reviews stay pending."""
    return _HIDDEN
