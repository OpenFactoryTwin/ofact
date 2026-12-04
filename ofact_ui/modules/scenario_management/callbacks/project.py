# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""project — project/scenario selection callbacks."""

from typing import Any, Dict, Optional, Tuple

from dash import Input, Output, State, html
from dash.exceptions import PreventUpdate

from ofact_ui.modules.shared.project_discovery import scan_project_options
from ofact_ui.modules.shared.context import Ctx
from ofact_ui.modules.shared.helpers import get_scenarios, validate_project_structure


def register(ctx: Ctx):
    _register_url_project_callback(ctx)
    _register_project_selector(ctx)
    _register_status_callback(ctx)


# ── Shared builder ────────────────────────────────────────────────────────────


def _parse_combined(value: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Split a combined ``project/scenarios/<scenario>`` value into parts.

    Returns ``(project, scenario)`` where ``scenario`` is ``None`` for
    standalone projects without a scenarios folder.
    """
    if not value:
        return None, None
    marker = "/scenarios/"
    if marker in value:
        project, scenario = value.split(marker, 1)
        return project, scenario
    return value, None


def _build_project_state(ctx: Ctx, combined_value: str) -> Dict[str, Any]:
    def _state(segments, subfolder, scen, enabled, missing):
        return {
            "path_segments": segments,
            "active_project": project,
            "active_subfolder": subfolder,
            "active_scenario": scen,
            "simulation_enabled": enabled,
            "missing_items": missing,
        }

    project, scenario = _parse_combined(combined_value)
    if not project:
        ctx.logger.warning("📁 No project in combined value")
        return _state([], None, None, False, ["No project selected"])

    base_resolved = ctx.projects_base.resolve()
    project_dir = (ctx.projects_base / project).resolve()
    if base_resolved not in project_dir.parents or not project_dir.is_dir():
        ctx.logger.warning(f"📁 Project folder not found: {project}")
        return _state([], None, None, False, [f"Project folder not found: {project}"])

    scenarios = get_scenarios(project, str(ctx.projects_base), ctx.logger)
    if not scenarios:
        # Scenario-less project (e.g. tk_uhde): the project root takes the
        # role of the scenario folder — Replay works on models from
        # <project>/data/, the structure check (main.py, models/state/...)
        # decides readiness like for a scenario.
        segments = [project]
        is_valid, missing = validate_project_structure(
            ctx.projects_base / project, ctx.config
        )
        ctx.logger.info(
            f"📁 Project → {' / '.join(segments)} | "
            f"Simulation: {'✅ Ready' if is_valid else f'❌ Missing: {missing}'}"
        )
        return _state(segments, None, None, is_valid, missing)

    scen = scenario if scenario in scenarios else scenarios[0]
    segments = [project, "scenarios", scen]
    is_valid, missing = validate_project_structure(
        ctx.projects_base / project / "scenarios" / scen, ctx.config
    )
    ctx.logger.info(
        f"📁 Project → {' / '.join(segments)} | "
        f"Simulation: {'✅ Ready' if is_valid else f'❌ Missing: {missing}'}"
    )
    return _state(segments, "scenarios", scen, is_valid, missing)


# ── URL → project ─────────────────────────────────────────────────────────────


def _register_url_project_callback(ctx: Ctx):
    from ofact_ui.modules.shared.project_url import get_param

    @ctx.app.callback(
        Output("sa-settings-state-store", "data"),
        Input("sa-url-location", "search"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=False,
    )
    def sync_project_from_url(search, current=None, _ctx=ctx):
        combined = get_param(search or "", "project")
        if not combined:
            _ctx.logger.info("🔗 No project in URL — project picker takes over")
            state = {
                "path_segments": [],
                "active_project": None,
                "active_subfolder": None,
                "active_scenario": None,
                "simulation_enabled": False,
                "missing_items": ["No project selected"],
            }
        else:
            state = _build_project_state(_ctx, combined)
        if state == current:
            # the same project again (the URL reports twice on a page switch):
            # an unchanged store must not re-run the chain behind it
            raise PreventUpdate
        return state


# ── Standalone project picker ─────────────────────────────────────────────────


def _register_project_selector(ctx: Ctx):
    from ofact_ui.modules.shared.project_url import get_param

    @ctx.app.callback(
        Output("sa-project-select", "options"),
        Output("sa-project-select", "value"),
        Output("sa-project-select-group", "style"),
        Input("sa-url-location", "search"),
        prevent_initial_call=False,
    )
    def fill_projects(search, _ctx=ctx):
        if get_param(search or "", "project"):
            return [], None, {"display": "none"}
        if not _ctx.standalone:
            return [], None, {"display": "none"}
        options = scan_project_options(_ctx.projects_base)
        _ctx.logger.info(f"🔎 Project picker — {len(options)} entries found")
        return (
            options,
            options[0]["value"] if options else None,
            {"display": "block"},
        )

    @ctx.app.callback(
        Output("sa-settings-state-store", "data", allow_duplicate=True),
        Input("sa-project-select", "value"),
        State("sa-settings-state-store", "data"),
        prevent_initial_call=True,
    )
    def apply_project(combined, settings_state, _ctx=ctx):
        if not combined:
            raise PreventUpdate
        proj, scen = _parse_combined(combined)
        s = settings_state or {}
        if s.get("active_project") == proj and s.get("active_scenario") == scen:
            raise PreventUpdate
        return _build_project_state(_ctx, combined)


# ── Status indicator ──────────────────────────────────────────────────────────


def _register_status_callback(ctx: Ctx):

    @ctx.app.callback(
        Output("sa-scenario-select-status", "children"),
        Input("sa-settings-state-store", "data"),
        # the valid Use Case Template joins the status (user, 2026-12-02)
        Input("sa-use-case-config-store", "data"),
    )
    def update_status(settings_state, use_case_config=None, _ctx=ctx):
        s = settings_state or {}
        if not s.get("path_segments"):
            return ""
        if s.get("simulation_enabled"):
            return html.Small(
                [
                    html.I(className="fas fa-check-circle me-1 text-success"),
                    "Ready and valid" if use_case_config else "Ready",
                ],
                className="text-success fw-semibold",
            )
        missing = ", ".join(s.get("missing_items") or []) or "incomplete"
        return html.Small(
            [
                html.I(className="fas fa-exclamation-triangle me-1 text-warning"),
                f"Not runnable — missing {missing}",
            ],
            className="text-warning",
        )
