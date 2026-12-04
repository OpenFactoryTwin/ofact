# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the "New Resource" card of the Scenario Analytics page (ADR 0043).

A new resource is added with a template (= duplicate, as before) or without one
(Entity Type, Availability Plan, position, length and width entered by the user);
both build a ``NewResourceProposal``.

The "Duplicate resource" dialog of the Manually page moved here (user
decision, E-018): it belongs next to the Resource Area of the Scenario
Creation card. It works on the State Model selected in that scenario
column — loaded from disk and adapted in memory (duplications and the
edits of the failure / process panels). The "Save as variant" button
used to persist the edits here; since E-021 Step 2 the single "Save
scenario" button at the end of the Scenario Creation card owns that
persistence (the save callback reads the column model kept here). The
pure logic helpers (options, duplication bookkeeping, ``save_variant``
with its baselines) live in
``manual_model_generation.resource_duplication``.

Usage example:
    from ofact_ui.modules.scenario_analytics.layouts.resource_duplication import (
        duplication_panel,
    )

    layout = html.Div([duplication_panel("sa-s1")])
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import dash_bootstrap_components as dbc
from dash import Input, Output, State, dcc, html, no_update

from ofact.planning_services.scenario_generation.adaption_proposals import (
    NewResourceProposal,
)
from ofact.twin.repository_services.persistence import deserialize_state_model
from modules.shared.context import Ctx
from modules.shared.helpers import get_scenario_path

from .. import column_changes
from ...manual_model_generation.resource_duplication import (
    apply_new_resource,
    availability_plan_options,
    duplications_of,
    entity_type_options,
    entity_type_process_options,
    process_options,
    resource_options,
)

# ── Pure helpers ───────────────────────────────────────────────────────────────


def _static_xlsx(scenario_path: Path, factory_file: str) -> Optional[Path]:
    """The State Model file of the column (``models/state/<name>.xlsx``)."""
    name = str(factory_file or "").strip()
    if not name:
        return None
    if not name.endswith(".xlsx"):
        name = f"{name}.xlsx"
    path = scenario_path / "models" / "state" / name
    return path if path.is_file() else None


# Adapted models of the columns: one unsaved StateModel per scenario
# column (the State Model reloaded + this column's duplications).
_COLUMN_MODELS: dict[str, Any] = {}
# Columns whose model was adapted beyond duplications (e.g. failure models)
_ADAPTED: set[str] = set()
# Duplicated columns whose copied model survives their first State Model load
_KEEP_ON_LOAD: set[str] = set()


def column_model(pfx: str) -> Optional[Any]:
    """The (adapted) State Model of a column, loaded or duplicated."""
    return _COLUMN_MODELS.get(pfx)


def mark_adapted(pfx: str) -> None:
    """Record that the column model changed beyond duplications (saved as new model)."""
    _ADAPTED.add(pfx)


def is_adapted(pfx: str) -> bool:
    """True if the column model changed beyond duplications."""
    return pfx in _ADAPTED


def copy_column_model(source: str, target: str) -> bool:
    """Give a duplicated column an independent copy of the original's model (T-0271).

    The copy keeps the edit marks and the duplication bookkeeping and survives
    the first State Model load of the new column (the copy's factory file is
    set right after it is created).

    Args:
        source: Prefix of the original column.
        target: Prefix of the duplicate.

    Returns:
        True if the original had a column model to copy.
    """
    state_model = _COLUMN_MODELS.get(source)
    if state_model is None:
        return False
    from ofact_ui.modules.analytics.callbacks.simulation import copy_state_model

    copied = copy_state_model(state_model)
    _COLUMN_MODELS[target] = copied
    if is_adapted(source):
        _ADAPTED.add(target)
    else:
        _ADAPTED.discard(target)
    duplications_of(copied)[:] = list(duplications_of(state_model))
    _KEEP_ON_LOAD.add(target)
    return True


def take_kept_model(pfx: str) -> Optional[Any]:
    """Return a duplicate's copied model once, on its first State Model load.

    Args:
        pfx: Column prefix.

    Returns:
        The copied model if the column was just duplicated, else ``None``.
    """
    if pfx not in _KEEP_ON_LOAD:
        return None
    _KEEP_ON_LOAD.discard(pfx)
    return _COLUMN_MODELS.get(pfx)


def edited_column_model(pfx: Optional[str]) -> Optional[Any]:
    """Return the column model if the column carries unsaved edits (ADR 0050).

    Args:
        pfx: Column prefix (e.g. ``"sa-s1"``); ``None`` for no column.

    Returns:
        The column's State Model when it has duplications or other edits
        (failure models, process-model edits), else ``None``.
    """
    state_model = _COLUMN_MODELS.get(pfx) if pfx else None
    if state_model is None:
        return None
    if is_adapted(pfx) or duplications_of(state_model):
        return state_model
    return None


# ── Layout ────────────────────────────────────────────────────────────────────


def duplication_panel(pfx: str) -> html.Div:
    """The "New Resource" card of one scenario column (ADR 0043).

    Args:
        pfx: Scenario prefix (e.g. ``"sa-s1"``).

    Returns:
        The card: optional template, new name, the attributes of a resource
        without template, position, process checklist, message area. Saving is
        the "Save scenario" button at the end of the Scenario Creation card.
    """

    def number(key: str, placeholder: str) -> dbc.Col:
        return dbc.Col(
            dcc.Input(
                id=f"{pfx}-dup-{key}",
                type="number",
                placeholder=placeholder,
                className="w-100",
            ),
            md=3,
        )

    return html.Div(
        [
            html.Div(
                [html.I(className="fas fa-clone me-2"), "New Resource"],
                className="form-label small fw-semibold mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dcc.Dropdown(
                            id=f"{pfx}-dup-source",
                            placeholder="Template resource (optional)...",
                        ),
                        md=4,
                    ),
                    dbc.Col(
                        dcc.Input(id=f"{pfx}-dup-new-name", placeholder="New name"),
                        md=3,
                    ),
                    dbc.Col(
                        dbc.Button(
                            "Add Resource", id=f"{pfx}-dup-apply", color="primary"
                        ),
                        width="auto",
                    ),
                ],
                className="g-2 mb-2",
            ),
            html.Div("Without template:", className="small text-muted mb-1"),
            dbc.Row(
                [
                    dbc.Col(
                        dcc.Dropdown(
                            id=f"{pfx}-dup-entity-type", placeholder="Entity Type..."
                        ),
                        md=4,
                    ),
                    dbc.Col(
                        dcc.Dropdown(
                            id=f"{pfx}-dup-plan", placeholder="Availability Plan..."
                        ),
                        md=4,
                    ),
                ],
                className="g-2 mb-2",
            ),
            dbc.Row(
                [
                    number("pos-x", "Position x"),
                    number("pos-y", "Position y"),
                    number("length", "Length"),
                    number("width", "Width"),
                ],
                className="g-2 mb-2",
            ),
            dcc.Checklist(id=f"{pfx}-dup-processes", inline=True),
            html.Div(id=f"{pfx}-dup-msg", className="mt-2"),
        ],
        className="border rounded p-2",
    )


def new_resource_proposal(
    source: Optional[str],
    new_name: Optional[str],
    processes: Optional[list],
    entity_type: Optional[str],
    plan: Optional[str],
    position: tuple,
    length: Optional[float],
    width: Optional[float],
) -> NewResourceProposal:
    """The proposal of the card inputs; the position is optional with a template."""
    x, y = position
    point = (x, y) if x is not None and y is not None else None
    if source:
        return NewResourceProposal(
            name=(new_name or "").strip(),
            template=source,
            position=point,
            processes=processes,
        )
    return NewResourceProposal(
        name=(new_name or "").strip(),
        entity_type=entity_type,
        availability_plan=plan,
        position=point,
        length=length,
        width=width,
        processes=processes,
    )


# ── Callbacks ─────────────────────────────────────────────────────────────────


def register(ctx: Ctx):
    """Wire the duplication callbacks for every scenario column."""
    for prefix in ctx.prefixes:
        _register_column(ctx, prefix)


def _register_column(ctx: Ctx, pfx: str):

    @ctx.app.callback(
        Output(f"{pfx}-dup-source", "options"),
        Output(f"{pfx}-dup-entity-type", "options"),
        Output(f"{pfx}-dup-plan", "options"),
        Input(f"{pfx}-factory-file", "value"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=True,
    )
    def update_source_options(factory_file, settings_state, _ctx=ctx, _pfx=pfx):
        """List resources, Entity Types and Availability Plans of the State Model."""
        kept = take_kept_model(_pfx)
        if kept is not None:  # a duplicate keeps the copied model (T-0271)
            return (
                resource_options(kept),
                entity_type_options(kept),
                availability_plan_options(kept),
            )
        _COLUMN_MODELS.pop(_pfx, None)  # new State Model → fresh start
        _ADAPTED.discard(_pfx)
        column_changes.reset(_pfx)
        scenario_path = get_scenario_path(_ctx.projects_base, settings_state)
        static = _static_xlsx(scenario_path, factory_file) if scenario_path else None
        if static is None:
            return [], [], []
        state_model = _load(static, _ctx, _pfx)
        return (
            resource_options(state_model),
            entity_type_options(state_model),
            availability_plan_options(state_model),
        )

    @ctx.app.callback(
        Output(f"{pfx}-dup-processes", "options"),
        Output(f"{pfx}-dup-processes", "value"),
        Input(f"{pfx}-dup-source", "value"),
        Input(f"{pfx}-dup-entity-type", "value"),
        State(f"{pfx}-factory-file", "value"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=True,
    )
    def update_process_options(
        source, entity_type, factory_file, settings_state, _ctx=ctx, _pfx=pfx
    ):
        """Processes of the template, else of the Entity Type (main or further)."""
        if not source and not entity_type:
            return [], []
        state_model = column_model(_pfx)
        if state_model is None:
            scenario_path = get_scenario_path(_ctx.projects_base, settings_state)
            static = (
                _static_xlsx(scenario_path, factory_file) if scenario_path else None
            )
            state_model = _load(static, _ctx, _pfx) if static else None
        if state_model is None:
            return [], []
        options = (
            process_options(state_model, source)
            if source
            else entity_type_process_options(state_model, entity_type)
        )
        return options, [option["value"] for option in options]

    @ctx.app.callback(
        Output(f"{pfx}-dup-msg", "children"),
        Output(f"{pfx}-dup-source", "options", allow_duplicate=True),
        Input(f"{pfx}-dup-apply", "n_clicks"),
        State(f"{pfx}-dup-source", "value"),
        State(f"{pfx}-dup-new-name", "value"),
        State(f"{pfx}-dup-processes", "value"),
        State(f"{pfx}-dup-entity-type", "value"),
        State(f"{pfx}-dup-plan", "value"),
        State(f"{pfx}-dup-pos-x", "value"),
        State(f"{pfx}-dup-pos-y", "value"),
        State(f"{pfx}-dup-length", "value"),
        State(f"{pfx}-dup-width", "value"),
        State(f"{pfx}-factory-file", "value"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=True,
    )
    def apply_duplication(
        _,
        source,
        new_name,
        processes,
        entity_type,
        plan,
        pos_x,
        pos_y,
        length,
        width,
        factory_file,
        settings_state,
        _ctx=ctx,
        _pfx=pfx,
    ):
        """Add the new resource on the column's (possibly already adapted) model."""
        state_model = column_model(_pfx)
        if state_model is None:
            scenario_path = get_scenario_path(_ctx.projects_base, settings_state)
            static = (
                _static_xlsx(scenario_path, factory_file) if scenario_path else None
            )
            if static is None:
                return _alert("Load a State Model first.", "warning"), no_update
            state_model = _load(static, _ctx, _pfx)
        proposal = new_resource_proposal(
            source,
            new_name,
            processes,
            entity_type,
            plan,
            (pos_x, pos_y),
            length,
            width,
        )
        try:
            notes = proposal.warnings(state_model)  # non-blocking hints (E-025 F21)
            findings = apply_new_resource(state_model, proposal)
        except ValueError as error:
            return _alert(str(error), "danger"), no_update
        except Exception as error:  # noqa: BLE001 — user-facing message
            _ctx.logger.exception(f"[{_pfx}] Duplication error: {error}")
            return _alert(str(error), "danger"), no_update
        if findings:
            return _alert("; ".join(findings), "warning"), no_update
        if proposal.pool_peer is None:
            mark_adapted(_pfx)  # no agent pool to record: save as new model
        origin = f"from {source}" if source else "without template"
        column_changes.add(_pfx, f"Added resource {proposal.name} {origin}")
        text = f"Added {proposal.name} {origin} (unsaved)."
        if notes:
            text += " Note: " + "; ".join(notes)
        return (
            _alert(text, "warning" if notes else "success"),
            resource_options(state_model),
        )


def _load(static: Path, ctx: Ctx, pfx: str) -> Any:
    """Load the State Model xlsx and keep it as the column's model."""
    state_model = deserialize_state_model(
        source_file_path=static, deserialization_required=True
    )
    _COLUMN_MODELS[pfx] = state_model
    return state_model


def _alert(text: str, color: str) -> dbc.Alert:
    return dbc.Alert(text, color=color, className="py-1 mb-0")
