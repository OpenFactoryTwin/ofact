# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# callbacks/subtype_review_callbacks.py
"""Subtype review modal callbacks (ADR 0041).

The modal opens automatically when the SubtypeReview step becomes
review-pending (detected via the exec-state store) or from the pipeline
panel button. "Approve" turns the rows that deviate from the proposal into
persisted overrides and closes the modal; the run continues via Run All.
"""

from __future__ import annotations

import dash
from dash import Input, Output, State, html, no_update

from . import execution_callbacks
from ..dash_app import app
from ..ui.components import ok
from ..utils import pipeline_runner

_HIDDEN = {"display": "none"}
_SHOWN = {"display": "block"}

_FAMILIES = ("process", "resource")


def _rows(proposal: dict | None, overrides: dict | None) -> list[dict]:
    """Table rows of one family: name, proposal and the reviewed class."""
    return [
        {
            "name": name,
            "proposal": class_string,
            "class": (overrides or {}).get(name) or class_string,
        }
        for name, class_string in sorted((proposal or {}).items())
    ]


def _families(review: dict) -> set[str]:
    """Families that took part in the current review draft."""
    proposal = review.get("proposal") or {}
    overrides = review.get("overrides") or {}
    return {
        family for family in _FAMILIES if proposal.get(family) or overrides.get(family)
    }


def _overrides_from_rows(rows: list[dict] | None) -> dict[str, str]:
    """Reviewed classes that deviate from the proposal (ADR 0041).

    The result is the COMPLETE override section of the family: reverting a
    row back to the proposal removes its override again.
    """
    return {
        row["name"]: row["class"]
        for row in rows or []
        if row.get("class") and row["class"] != row.get("proposal")
    }


def _msg_for(review: dict):
    """Status message of the review modal for the current draft."""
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


@app.callback(
    Output("mg-str-modal", "style"),
    Output("mg-str-tbl-process", "data"),
    Output("mg-str-tbl-resource", "data"),
    Output("mg-str-msg", "children"),
    Output("mg-str-store-families", "data"),
    Input("mg-store-exec-state", "data"),
    Input("mg-btn-open-subtype-review", "n_clicks"),
    prevent_initial_call=True,
)
def open_subtype_review(_exec_state, _clicks):
    """Open the modal (auto on review-pending, or via the panel button)."""
    from_button = dash.ctx.triggered_id == "mg-btn-open-subtype-review"
    review = pipeline_runner.get_subtype_review()
    status = review.get("status")
    if not from_button and status != "pending":
        return no_update, no_update, no_update, no_update, no_update

    proposal = review.get("proposal") or {}
    overrides = review.get("overrides") or {}
    return (
        _SHOWN,
        _rows(proposal.get("process"), overrides.get("process")),
        _rows(proposal.get("resource"), overrides.get("resource")),
        _msg_for(review),
        sorted(_families(review)),
    )


@app.callback(
    Output("mg-str-modal", "style", allow_duplicate=True),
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
            _overrides_from_rows(process_rows) if "process" in families else None
        ),
        resource_overrides=(
            _overrides_from_rows(resource_rows) if "resource" in families else None
        ),
    )
    if result.get("status") == "done":
        # resume the paused run and re-enable the status poller
        execution_callbacks.launch_subtype_resume()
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
    Output("mg-str-modal", "style", allow_duplicate=True),
    Input("mg-str-btn-close", "n_clicks"),
    prevent_initial_call=True,
)
def close_subtype_review(_):
    """Close the modal without approving — the review stays pending."""
    return _HIDDEN
