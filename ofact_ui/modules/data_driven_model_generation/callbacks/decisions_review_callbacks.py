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

from . import execution_callbacks
from ..dash_app import app
from ..ui.components import ok
from ..utils import pipeline_runner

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
) -> tuple:
    """The open payload of the modal, or None when it must stay closed.

    The tab of a pending review wins the initial tab selection (the pipeline
    pauses at the first pending review, so only one is pending at a time); via
    button with nothing pending the modal opens on the Classification tab.
    """
    subtype_pending = subtype_review.get("status") == "pending"
    availability_pending = availability_review.get("status") == "pending"
    ptm_pending = process_time_model_review.get("status") == "pending"
    if not from_button and not (subtype_pending or availability_pending or ptm_pending):
        return None

    if availability_pending and not subtype_pending:
        active_tab = _TAB_RESOURCE_MODELS
    elif ptm_pending and not subtype_pending and not availability_pending:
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


@app.callback(
    Output("mg-adr-modal", "style", allow_duplicate=True),
    Input("mg-adr-btn-close", "n_clicks"),
    prevent_initial_call=True,
)
def close_decisions_review(_):
    """Close the modal without approving — pending reviews stay pending."""
    return _HIDDEN
