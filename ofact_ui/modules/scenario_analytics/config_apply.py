# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file applies the project config to all scenario columns.

Columns are not rebuilt on a config change (that would drop rendered
results and remove ids the analytics callbacks write to). A column keeps the
area structure copied from its Use Case Template at its creation (ADR 0038
§5, option C); adding or removing an element, KPI or chart of the template
shows or hides it (and its area header) at once.

Fires when the config changes (all active scenarios) and when a column
is built (new scenario picks up the current config).

Usage example:
    from ofact_ui.modules.scenario_analytics.config_apply import (
        register_config_apply,
    )

    register_config_apply(app)
"""

from __future__ import annotations

from dash import Dash, Input, Output, State
from dash.exceptions import PreventUpdate

from .config.catalog import building_blocks
from .utils.colors import MAX_SCENARIOS
from .utils.templates import area_shown, arrange_areas, element_visible

_PREFIXES = [f"sa-s{i}" for i in range(1, MAX_SCENARIOS + 1)]
_HIDE = {"display": "none"}


def register_config_apply(app: Dash) -> None:
    """Register the per-column visibility callbacks of the project config.

    Args:
        app: The Dash app.
    """
    for prefix in _PREFIXES:
        _register_use_case_apply(app, prefix)


# ── Version 2: Use Case Templates (ADR 0038 §5, option C) ────────────────────


def use_case_targets() -> list[str]:
    """Id suffixes toggled per column: input wrappers, panels, area headers.

    Example: use_case_targets()[0] -> "cfg-order-source"
    """
    blocks = building_blocks()
    return [
        *(f"cfg-{f}" for f in blocks.assignable("input")),
        *(f"panel-{p}" for p in blocks.assignable("panel")),
        *(f"area-{a}" for a in blocks.area_ids(assignable_only=True)),
        *(f"{k}-card" for k in blocks.assignable("kpi")),
        *(f"{c}-card" for c in blocks.assignable("chart")),
        "physical-model-wrap",
    ]


def result_styles(results: dict) -> dict[str, dict]:
    """Styles of the KPI cards, chart cards and process visualization launcher.

    Configured KPIs and charts are shown in template order (CSS ``order`` in
    the flex KPI row / results body); the others are hidden.

    Args:
        results: ``results`` of the Use Case Template.

    Returns:
        Id suffix -> style.
    """
    blocks = building_blocks()
    styles: dict[str, dict] = {}
    for kind, chosen in (
        ("kpi", results.get("kpis")),
        ("chart", results.get("charts")),
    ):
        order = {element: i + 1 for i, element in enumerate(chosen or [])}
        for element in blocks.assignable(kind):
            styles[f"{element}-card"] = (
                {"order": order[element]} if element in order else _HIDE
            )
    shown = results.get("process_visualization", True)
    styles["physical-model-wrap"] = {"display": "block"} if shown else _HIDE
    return styles


def use_case_styles(info: dict, use_case: dict) -> dict[str, dict]:
    """Styles of the toggled targets of one column.

    The column keeps the structure it was built with (``info["layout"]``);
    the current *use_case* decides what is visible, including its results.
    Areas without any element (structural placeholders, e.g. Agents Model
    Adaption) stay visible in Simulation — the same rule the builder applies.

    Args:
        info: The column's entry of ``sa-scenarios-state-store.created``.
        use_case: The current Use Case Template the column is bound to.

    Returns:
        Id suffix -> style (``{}`` visible, ``display: none`` hidden).
    """
    mode = info.get("mode", "simulation")
    placed = {
        e for ids in (use_case.get("scenario_creation") or {}).values() for e in ids
    }
    styles: dict[str, dict] = {}
    for area, elements in arrange_areas(info.get("layout") or {}):
        for element in elements:
            visible = element_visible(element, mode, placed)
            kind = building_blocks().elements[element].kind
            key = f"panel-{element}" if kind == "panel" else f"cfg-{element}"
            styles[key] = {} if visible else _HIDE
        styles[f"area-{area}"] = (
            {} if area_shown(area, elements, mode, placed) else _HIDE
        )
    return styles | result_styles(use_case.get("results") or {})


def _register_use_case_apply(app: Dash, prefix: str) -> None:
    from .config_picker import USE_CASE_STORE

    targets = use_case_targets()

    @app.callback(
        *[Output(f"{prefix}-{t}", "style", allow_duplicate=True) for t in targets],
        Input(USE_CASE_STORE, "data"),
        Input(f"{prefix}-col", "children"),
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def apply_use_case(store, col_children, state, _pfx=prefix, _targets=targets):
        info = (state or {}).get("created", {}).get(_pfx) or {}
        # Only columns built from a Use Case Template carry the toggled ids
        if not store or not col_children or "layout" not in info:
            raise PreventUpdate
        use_case = next(
            (u for u in store.get("use_cases") or [] if u["id"] == info["use_case"]),
            None,
        )
        if use_case is None:
            raise PreventUpdate
        styles = use_case_styles(info, use_case)
        return tuple(styles.get(t, _HIDE) for t in _targets)
