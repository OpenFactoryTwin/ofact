# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the Use Case Template editor of the scenario_analytics plugin.

Opened by the pen button of the header config picker (ADR 0038). Tab "Project"
manages the Use Case Templates of the active project config: add a global one
as a copy (``based_on``), create one, rename, remove. Tab "Global templates"
manages the global store: create, rename, delete. The project tab also edits the
``analytics`` block (reference resource types, shown resources, relevant processes;
ADR 0039). Every action validates first
and writes only a valid result; a project change updates
``sa-use-case-config-store`` so open columns follow (option C). The id of a Use
Case Template is fixed after creation; rename changes the label.

Usage example:
    from ofact_ui.modules.scenario_analytics.config_form import (
        config_form_modal, register_config_form,
    )

    layout_children.append(config_form_modal())
    register_config_form(app)
"""

from __future__ import annotations

from pathlib import Path

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
from pydantic import ValidationError

from .config import use_case_config as ucc
from .config.catalog import building_blocks
from .config.use_case_config import (
    LIFECYCLE_PHASES,
    RESOURCE_TYPES,
    SCENARIO_TYPES,
    ProjectUseCaseConfig,
    UseCaseTemplate,
)
from .utils.templates import area_prefixes
from ofact_ui.modules.shared import unsaved
from ofact_ui.modules.shared.state.store import STORE_DIRTY, STORE_SAVE_REQUEST

_SCOPES = ("project", "global")
_SELECT_FIRST = (
    "Select a Use Case Template in the dropdown at the top, or create one under "
    "'New Use Case Template' first."
)


def _fid(name: str) -> str:
    return f"sa-cfgform-{name}"


def _store() -> Path:
    """Folder of the global Use Case Templates (module attribute, test seam)."""
    return ucc.TEMPLATE_STORE


# ── Actions (validate first, return the new state or raise) ──────────────────


def new_template(
    template_id: str, label: str, phases: list[str], types: list[str]
) -> UseCaseTemplate:
    """A new Use Case Template without areas and results.

    Args:
        template_id: File-safe id (fixed after creation).
        label: Display label.
        phases: Lifecycle Phases (≥ 1).
        types: Scenario Types (≥ 1).

    Returns:
        The validated template.
    """
    return UseCaseTemplate(
        id=(template_id or "").strip(),
        label=(label or "").strip(),
        lifecycle_phases=phases or [],
        scenario_types=types or [],
    )


def _with_use_cases(
    cfg: ProjectUseCaseConfig, use_cases: list[dict]
) -> ProjectUseCaseConfig:
    return ProjectUseCaseConfig.model_validate(
        cfg.model_dump() | {"use_cases": use_cases}
    )


def rename_in_project(
    cfg: ProjectUseCaseConfig, template_id: str, label: str
) -> ProjectUseCaseConfig:
    """Return *cfg* with a new label for one Use Case Template."""
    use_cases = [
        u | {"label": (label or "").strip()} if u["id"] == template_id else u
        for u in cfg.model_dump()["use_cases"]
    ]
    return _with_use_cases(cfg, use_cases)


def remove_from_project(
    cfg: ProjectUseCaseConfig, template_id: str
) -> ProjectUseCaseConfig:
    """Return *cfg* without one Use Case Template."""
    use_cases = [u for u in cfg.model_dump()["use_cases"] if u["id"] != template_id]
    return _with_use_cases(cfg, use_cases)


def add_new_to_project(
    cfg: ProjectUseCaseConfig, template: UseCaseTemplate
) -> ProjectUseCaseConfig:
    """Return *cfg* with a Use Case Template created in the project."""
    return _with_use_cases(cfg, [*cfg.model_dump()["use_cases"], template.model_dump()])


def create_global(template: UseCaseTemplate, store: Path) -> None:
    """Write a new global Use Case Template; an existing id is refused."""
    if template.id in ucc.list_templates(store):
        raise ValueError(f"Global Use Case Template exists: {template.id}")
    ucc.save_template(template, store)


def rename_global(template_id: str, label: str, store: Path) -> None:
    """Change the label of a global Use Case Template."""
    template = ucc.load_template(template_id, store)
    ucc.save_template(
        UseCaseTemplate.model_validate(
            template.model_dump() | {"label": (label or "").strip()}
        ),
        store,
    )


def area_options(chosen: dict[str, list[str]]) -> dict[str, list[dict]]:
    """Element options per area; an element placed in another area is left out.

    Args:
        chosen: Area id -> element ids currently selected there.

    Returns:
        Area id -> dropdown options (inputs and panels, catalog order).
    """
    blocks = building_blocks()
    placeable = blocks.assignable("input") + blocks.assignable("panel")
    return {
        area: [
            {"label": blocks.elements[e].label, "value": e}
            for e in placeable
            if not any(e in (ids or []) for a, ids in chosen.items() if a != area)
        ]
        for area in blocks.area_ids(assignable_only=True)
    }


def template_with_details(
    template: dict,
    phases: list[str],
    types: list[str],
    areas: dict[str, list[str]],
    kpis: list[str],
    charts: list[str],
    process_visualization: bool,
) -> UseCaseTemplate:
    """*template* with the details of the editor, validated.

    Args:
        template: The Use Case Template as dict (id, label, based_on are kept).
        phases: Lifecycle Phases.
        types: Scenario Types.
        areas: Area id -> element ids in display order; empty areas are dropped.
        kpis: KPI ids in display order.
        charts: Chart ids in display order.
        process_visualization: Whether the launcher is shown.

    Returns:
        The validated template.
    """
    return UseCaseTemplate.model_validate(
        template
        | {
            "lifecycle_phases": phases or [],
            "scenario_types": types or [],
            "scenario_creation": {a: ids for a, ids in areas.items() if ids},
            "results": {
                "kpis": kpis or [],
                "charts": charts or [],
                "process_visualization": bool(process_visualization),
            },
        }
    )


def replace_in_project(
    cfg: ProjectUseCaseConfig, template: UseCaseTemplate
) -> ProjectUseCaseConfig:
    """Return *cfg* with the Use Case Template of the same id replaced."""
    use_cases = [
        template.model_dump() if u["id"] == template.id else u
        for u in cfg.model_dump()["use_cases"]
    ]
    return _with_use_cases(cfg, use_cases)


def details_of(template: dict) -> tuple:
    """Editor values of one Use Case Template, in ``_DETAIL_FIELDS`` order."""
    results = template.get("results") or {}
    creation = template.get("scenario_creation") or {}
    return (
        template["lifecycle_phases"],
        template["scenario_types"],
        *(creation.get(a, []) for a in building_blocks().area_ids(True)),
        results.get("kpis") or [],
        results.get("charts") or [],
        results.get("process_visualization", True),
    )


def _detail_fields() -> list[tuple[str, str]]:
    """``(field suffix, property)`` of the details form, in ``details_of`` order."""
    return [
        ("phases", "value"),
        ("types", "value"),
        *((f"area-{a}", "value") for a in building_blocks().area_ids(True)),
        ("kpis", "value"),
        ("charts", "value"),
        ("viz", "value"),
    ]


# ── Layout ───────────────────────────────────────────────────────────────────


def _label(text: str) -> html.Label:
    return html.Label(text, className="form-label small fw-semibold mb-0")


def _names(ids: list[str]) -> str:
    elements = building_blocks().elements
    return ", ".join(elements[i].label if i in elements else i for i in ids) or "—"


def use_case_summary(use_case: dict) -> dbc.Card:
    """Read-only summary of one Use Case Template.

    Args:
        use_case: The Use Case Template as dict.

    Returns:
        A card listing phases, Scenario Types, areas and results.
    """
    areas = {a.id: a.label for a in building_blocks().areas}
    results = use_case.get("results") or {}
    rows = [
        ("Lifecycle Phases", ", ".join(use_case["lifecycle_phases"])),
        ("Scenario Types", ", ".join(use_case["scenario_types"])),
        *(
            (areas.get(area, area), _names(ids))
            for area, ids in (use_case.get("scenario_creation") or {}).items()
        ),
        ("KPIs", _names(results.get("kpis") or [])),
        ("Charts", _names(results.get("charts") or [])),
        (
            "Process Visualization",
            "on" if results.get("process_visualization", True) else "off",
        ),
    ]
    based_on = use_case.get("based_on")
    title = f"{use_case['label']} ({use_case['id']})"
    if based_on:
        title += f" — based on {based_on}"
    return dbc.Card(
        [
            dbc.CardHeader(html.Strong(title), className="py-1"),
            dbc.CardBody(
                html.Table(
                    [
                        html.Tr([html.Td(n, className="text-muted pe-3"), html.Td(v)])
                        for n, v in rows
                    ],
                    className="small",
                ),
                className="py-2",
            ),
        ],
        className="mb-2",
    )


def _details(scope: str) -> html.Div:
    """Details of the selected Use Case Template (T-0176); Base Models fixed."""

    def f(name: str) -> str:
        return _fid(f"{scope}-{name}")

    blocks = building_blocks()

    def multi(name: str, options: list[dict]) -> dcc.Dropdown:
        # A multi dropdown keeps the selection order: the display order
        return dcc.Dropdown(id=f(name), options=options, value=[], multi=True)

    def kind_options(kind: str) -> list[dict]:
        return [
            {"label": blocks.elements[e].label, "value": e}
            for e in blocks.assignable(kind)
        ]

    def checklist(name: str, values: tuple[str, ...]) -> dbc.Checklist:
        options = [{"label": f" {v}", "value": v} for v in values]
        return dbc.Checklist(id=f(name), options=options, value=[], inline=True)

    areas = [a for a in blocks.areas if a.assignable]
    prefixes = area_prefixes(blocks.areas)
    return html.Div(
        [
            html.H6("Details of the selected template", className="text-muted"),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            _label("Lifecycle Phases"),
                            checklist("phases", LIFECYCLE_PHASES),
                        ],
                        md=6,
                    ),
                    dbc.Col(
                        [_label("Scenario Types"), checklist("types", SCENARIO_TYPES)],
                        md=6,
                    ),
                ],
                className="g-2",
            ),
            html.Small(
                "Base Models follow the Scenario Type and are not editable.",
                className="text-muted d-block mt-2",
            ),
            *(
                html.Div(
                    [
                        _label(f"{prefixes.get(a.id, '')} {a.label}".strip()),
                        multi(f"area-{a.id}", []),
                    ],
                    className="mt-2",
                )
                for a in areas
            ),
            html.Div(
                [_label("KPIs"), multi("kpis", kind_options("kpi"))], className="mt-2"
            ),
            html.Div(
                [_label("Charts"), multi("charts", kind_options("chart"))],
                className="mt-2",
            ),
            dbc.Switch(
                id=f("viz"), label="Process Visualization", value=True, className="mt-2"
            ),
            dbc.Button(
                [html.I(className="fas fa-save me-1"), "Save details"],
                id=f("save"),
                size="sm",
                color="primary",
                n_clicks=0,
                className="mt-2",
            ),
            html.Div(id=f("details-msg"), className="small mt-2"),
            html.Hr(),
        ],
        className="mb-2",
    )


def _lines(values: list[str] | None) -> str:
    return "\n".join(values or [])


def _split_lines(text: str | None) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def analytics_with(
    cfg: ProjectUseCaseConfig,
    reference_resource_types: list[str] | None,
    shown_resources: str | None,
    relevant_processes: str | None,
) -> ProjectUseCaseConfig:
    """*cfg* with the analytics block of the editor, validated (ADR 0039 §2).

    Args:
        cfg: The project config.
        reference_resource_types: Selected resource types.
        shown_resources: Resource names, one per line.
        relevant_processes: Process names, one per line.

    Returns:
        A new validated config.
    """
    analytics = {
        "reference_resource_types": reference_resource_types or [],
        "shown_resources": _split_lines(shown_resources),
        "relevant_processes": _split_lines(relevant_processes),
    }
    return ProjectUseCaseConfig.model_validate(
        cfg.model_dump() | {"analytics": analytics}
    )


def _analytics_block() -> html.Div:
    """Project specifics of schedule and KPIs (ADR 0039 §2)."""

    def f(name: str) -> str:
        return _fid(f"project-analytics-{name}")

    def textarea(name: str, placeholder: str) -> dbc.Textarea:
        return dbc.Textarea(
            id=f(name), placeholder=placeholder, rows=4, className="small"
        )

    return html.Div(
        [
            html.H6("Analytics (schedule and KPIs)", className="text-muted"),
            html.Small(
                "Empty fields, or entries the loaded model does not contain, take the "
                "defaults: WorkStations (else StationaryResources), all resources, "
                "all value-added processes.",
                className="text-muted d-block mb-2",
            ),
            _label("Reference resource types"),
            dcc.Dropdown(
                id=f("types"),
                options=[{"label": r, "value": r} for r in RESOURCE_TYPES],
                value=[],
                multi=True,
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            _label("Shown resources (one per line)"),
                            textarea("resources", "all resources"),
                        ],
                        md=6,
                    ),
                    dbc.Col(
                        [
                            _label("Relevant processes (one per line)"),
                            textarea("processes", "all value-added processes"),
                        ],
                        md=6,
                    ),
                ],
                className="g-2 mt-1",
            ),
            dbc.Button(
                [html.I(className="fas fa-save me-1"), "Save analytics"],
                id=f("save"),
                size="sm",
                color="primary",
                n_clicks=0,
                className="mt-2",
            ),
            html.Div(id=f("msg"), className="small mt-2"),
            html.Hr(),
        ],
        className="mb-2",
    )


def _register_analytics(app: Dash, use_case_store: str) -> None:
    """Load and save of the analytics block of the project tab.

    The analytics block is a guard surface (ADR 0049) with the snapshot
    comparison opt-in: only values that differ from the last loaded / saved
    state are an edit.
    """

    def f(name: str) -> str:
        return _fid(f"project-analytics-{name}")

    @app.callback(
        Output(f("types"), "value"),
        Output(f("resources"), "value"),
        Output(f("processes"), "value"),
        Output(_fid("project-analytics-snapshot"), "data"),
        Input(use_case_store, "data"),
    )
    def load_analytics(store):
        """Show the analytics block of the active config and snapshot it."""
        analytics = (store or {}).get("analytics") or {}
        values = [
            analytics.get("reference_resource_types") or [],
            _lines(analytics.get("shown_resources")),
            _lines(analytics.get("relevant_processes")),
        ]
        return values[0], values[1], values[2], values

    @app.callback(
        Output(use_case_store, "data", allow_duplicate=True),
        Output(f("msg"), "children"),
        Output(_fid("project-analytics-snapshot"), "data", allow_duplicate=True),
        Output(STORE_DIRTY, "data", allow_duplicate=True),
        Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
        Input(f("save"), "n_clicks"),
        # ADR 0049: the popup's "Save" requests this flow
        Input(STORE_SAVE_REQUEST, "data"),
        State(f("types"), "value"),
        State(f("resources"), "value"),
        State(f("processes"), "value"),
        State(use_case_store, "data"),
        State(STORE_DIRTY, "data"),
        prevent_initial_call=True,
    )
    def save_analytics(_, request, types, resources, processes, store, dirty):
        """Validate, write the project config and publish it.

        On success (ADR 0049) the surface is clean again, the snapshot
        follows the saved values and the request is acknowledged.
        """
        dirty_key = f("save")
        # ADR 0049: idle on a renderer page-mount (no click, no popup request)
        if unsaved.is_mount_fire(_, request):
            raise PreventUpdate
        if ctx.triggered_id == STORE_SAVE_REQUEST and (
            dirty_key not in unsaved.requested_keys(request)
        ):
            raise PreventUpdate
        values = [types or [], resources or "", processes or ""]
        if not store:
            raise PreventUpdate
        try:
            cfg = ProjectUseCaseConfig.model_validate(
                {k: v for k, v in store.items() if k != "path"}
            )
            cfg = analytics_with(cfg, types, resources, processes)
            ucc.save_project_config(store["path"], cfg)
        except (ValidationError, ValueError, OSError) as exc:
            return no_update, _error(exc), no_update, no_update, no_update
        return (
            {"path": store["path"], **cfg.model_dump()},
            _ok("saved"),
            values,
            unsaved.mark_clean(dirty, dirty_key),
            unsaved.request_done(request, dirty_key),
        )

    @app.callback(
        Output(STORE_DIRTY, "data", allow_duplicate=True),
        Input(f("types"), "value"),
        Input(f("resources"), "value"),
        Input(f("processes"), "value"),
        State(_fid("project-analytics-snapshot"), "data"),
        State(STORE_DIRTY, "data"),
        prevent_initial_call=True,
    )
    def watch_analytics(types, resources, processes, snapshot, dirty):
        """Snapshot comparison (ADR 0049 opt-in): dirty is what differs.

        A renderer page-mount (several inputs appear at once) and a
        population write (several fields change at once) are no user
        edit — ``unsaved.single_trigger`` keeps the watch idle for them.
        """
        if not unsaved.single_trigger():
            raise PreventUpdate
        values = [types or [], resources or "", processes or ""]
        if values == snapshot:
            return unsaved.mark_clean(dirty, f("save"))
        return unsaved.mark_dirty(dirty, f("save"))


def _scope_tab(scope: str) -> html.Div:
    """Controls of one tab: select + rename / remove, new form, summaries."""

    def f(name: str) -> str:
        return _fid(f"{scope}-{name}")

    remove = "Remove" if scope == "project" else "Delete"
    rows = [
        dbc.Row(
            [
                dbc.Col(
                    [
                        _label("Use Case Template"),
                        dcc.Dropdown(id=f("select"), options=[], value=None),
                    ],
                    md=5,
                ),
                dbc.Col(
                    [_label("Label"), dbc.Input(id=f("rename-label"), size="sm")],
                    md=4,
                ),
                dbc.Col(
                    [
                        dbc.Button("Rename", id=f("rename"), size="sm", n_clicks=0),
                        dbc.Button(
                            remove,
                            id=f("remove"),
                            size="sm",
                            color="danger",
                            outline=True,
                            n_clicks=0,
                            className="ms-1",
                        ),
                    ],
                    md=3,
                    className="d-flex align-items-end",
                ),
            ],
            className="g-2 mb-3",
        )
    ]
    if scope == "project":
        rows.append(
            dbc.Row(
                [
                    dbc.Col(
                        [
                            _label("Add from global template"),
                            dcc.Dropdown(id=f("global"), options=[], value=None),
                        ],
                        md=9,
                    ),
                    dbc.Col(
                        dbc.Button("Add", id=f("add"), size="sm", n_clicks=0),
                        md=3,
                        className="d-flex align-items-end",
                    ),
                ],
                className="g-2 mb-3",
            )
        )
    rows += [
        html.H6("New Use Case Template", className="text-muted mt-2"),
        dbc.Row(
            [
                dbc.Col([_label("Id"), dbc.Input(id=f("new-id"), size="sm")], md=4),
                dbc.Col(
                    [_label("Label"), dbc.Input(id=f("new-label"), size="sm")], md=5
                ),
            ],
            className="g-2",
        ),
        dbc.Row(
            [
                dbc.Col(
                    [
                        _label("Lifecycle Phases"),
                        dbc.Checklist(
                            id=f("new-phases"),
                            options=[
                                {"label": f" {p}", "value": p} for p in LIFECYCLE_PHASES
                            ],
                            value=[],
                            inline=True,
                        ),
                    ],
                    md=6,
                ),
                dbc.Col(
                    [
                        _label("Scenario Types"),
                        dbc.Checklist(
                            id=f("new-types"),
                            options=[
                                {"label": f" {t}", "value": t} for t in SCENARIO_TYPES
                            ],
                            value=[],
                            inline=True,
                        ),
                    ],
                    md=6,
                ),
            ],
            className="g-2 mt-1",
        ),
        dbc.Button("Create", id=f("create"), size="sm", n_clicks=0, className="mt-2"),
        html.Div(id=f("msg"), className="small mt-2"),
        html.Hr(),
        # Details of the selected (or just created) template
        _details(scope),
        *([_analytics_block()] if scope == "project" else []),
        html.Div(id=f("list")),
    ]
    return html.Div(rows, className="pt-3")


def _snapshot_stores() -> list[dcc.Store]:
    """The ADR 0049 snapshot stores of the config editor surfaces.

    Each store holds the field values of its surface at the last load or
    save; the watchdog compares against them (snapshot comparison, ADR 0049
    opt-in) — merely opening the dialog or selecting a template is not an
    edit. The rename label is excluded: the "Rename" button persists it
    immediately, so it is not part of the "Save details" surface.
    """
    return [dcc.Store(id=_fid(f"{scope}-details-snapshot")) for scope in _SCOPES] + [
        dcc.Store(id=_fid("project-analytics-snapshot"))
    ]


def config_form_modal() -> dbc.Modal:
    """The Use Case Template editor."""
    return dbc.Modal(
        [
            *_snapshot_stores(),
            dbc.ModalHeader(
                dbc.ModalTitle(
                    [
                        html.I(className="fas fa-sliders-h me-2"),
                        html.Span("Config", id=_fid("title")),
                    ]
                )
            ),
            dbc.ModalBody(
                dbc.Tabs(
                    [
                        dbc.Tab(_scope_tab("project"), label="Project"),
                        dbc.Tab(_scope_tab("global"), label="Global templates"),
                    ]
                )
            ),
            dbc.ModalFooter(
                dbc.Button(
                    "Close", id=_fid("cancel"), color="light", size="sm", n_clicks=0
                )
            ),
        ],
        id=_fid("modal"),
        size="lg",
        is_open=False,
    )


# ── Callbacks ────────────────────────────────────────────────────────────────


def _options(use_cases: list[dict]) -> list[dict]:
    return [{"label": f"{u['label']} ({u['id']})", "value": u["id"]} for u in use_cases]


def _ok(text: str) -> html.Span:
    return html.Span(f"✅ {text}", style={"color": "#198754"})


def _error(exc: Exception) -> html.Span:
    return html.Span(f"❌ {exc}", style={"color": "#c0392b"})


def _global_use_cases() -> list[dict]:
    store = _store()
    return [ucc.load_template(i, store).model_dump() for i in ucc.list_templates(store)]


def register_config_form(app: Dash) -> None:
    """Register the editor callbacks.

    Args:
        app: The Dash app.
    """
    from .config_picker import USE_CASE_STORE

    @app.callback(
        Output(_fid("modal"), "is_open"),
        Output(_fid("title"), "children"),
        Input("sa-config-edit-btn", "n_clicks"),
        Input(_fid("cancel"), "n_clicks"),
        State(USE_CASE_STORE, "data"),
        prevent_initial_call=True,
    )
    def toggle_form(_, __, store):
        """Open for the active config; Close closes."""
        if ctx.triggered_id == _fid("cancel") or not store:
            return False, no_update
        return True, Path(store["path"]).name

    @app.callback(
        Output(USE_CASE_STORE, "data", allow_duplicate=True),
        Output(_fid("project-msg"), "children"),
        # Options and value together: the new / added template becomes selected
        Output(_fid("project-select"), "options", allow_duplicate=True),
        Output(_fid("project-select"), "value"),
        Input(_fid("project-rename"), "n_clicks"),
        Input(_fid("project-remove"), "n_clicks"),
        Input(_fid("project-add"), "n_clicks"),
        Input(_fid("project-create"), "n_clicks"),
        State(_fid("project-select"), "value"),
        State(_fid("project-rename-label"), "value"),
        State(_fid("project-global"), "value"),
        State(_fid("project-new-id"), "value"),
        State(_fid("project-new-label"), "value"),
        State(_fid("project-new-phases"), "value"),
        State(_fid("project-new-types"), "value"),
        State(USE_CASE_STORE, "data"),
        prevent_initial_call=True,
    )
    def project_action(
        _r,
        _d,
        _a,
        _c,
        selected,
        label,
        global_id,
        new_id,
        new_label,
        phases,
        types,
        store,
    ):
        """Apply one project action; write and publish only a valid config."""
        if not store:
            raise PreventUpdate
        cfg = ProjectUseCaseConfig.model_validate(
            {k: v for k, v in store.items() if k != "path"}
        )
        trigger = ctx.triggered_id
        try:
            if (
                trigger in (_fid("project-rename"), _fid("project-remove"))
                and not selected
            ):
                raise ValueError(_SELECT_FIRST)
            if trigger == _fid("project-rename"):
                cfg, done = rename_in_project(cfg, selected, label), "renamed"
            elif trigger == _fid("project-remove"):
                cfg, done = remove_from_project(cfg, selected), "removed"
                selected = None
            elif trigger == _fid("project-add"):
                if not global_id:
                    raise ValueError("Select a global Use Case Template first.")
                cfg = ucc.add_template(cfg, ucc.load_template(global_id, _store()))
                done, selected = "added", global_id
            else:
                template = new_template(new_id, new_label, phases, types)
                cfg, done = add_new_to_project(cfg, template), "created"
                selected = template.id
            ucc.save_project_config(store["path"], cfg)
        except (ValidationError, ValueError, OSError) as exc:
            return no_update, _error(exc), no_update, no_update
        data = {"path": store["path"], **cfg.model_dump()}
        return data, _ok(done), _options(data["use_cases"]), selected

    @app.callback(
        Output(_fid("global-msg"), "children"),
        Output(_fid("global-select"), "options"),
        Output(_fid("global-select"), "value"),
        Output(_fid("project-global"), "options"),
        Output(_fid("global-list"), "children"),
        Input(_fid("global-rename"), "n_clicks"),
        Input(_fid("global-remove"), "n_clicks"),
        Input(_fid("global-create"), "n_clicks"),
        Input(_fid("modal"), "is_open"),
        State(_fid("global-select"), "value"),
        State(_fid("global-rename-label"), "value"),
        State(_fid("global-new-id"), "value"),
        State(_fid("global-new-label"), "value"),
        State(_fid("global-new-phases"), "value"),
        State(_fid("global-new-types"), "value"),
        prevent_initial_call=True,
    )
    def global_action(
        _r, _d, _c, is_open, selected, label, new_id, new_label, phases, types
    ):
        """Apply one global action; list the global store afterwards."""
        trigger = ctx.triggered_id
        msg = ""
        value = no_update
        try:
            if (
                trigger in (_fid("global-rename"), _fid("global-remove"))
                and not selected
            ):
                raise ValueError(_SELECT_FIRST)
            if trigger == _fid("global-rename"):
                rename_global(selected, label, _store())
                msg = _ok("renamed")
            elif trigger == _fid("global-remove"):
                ucc.delete_template(selected, _store())
                msg, value = _ok("deleted (project copies are kept)"), None
            elif trigger == _fid("global-create"):
                template = new_template(new_id, new_label, phases, types)
                create_global(template, _store())
                msg, value = _ok("created"), template.id
        except (ValidationError, ValueError, OSError) as exc:
            msg = _error(exc)
        use_cases = _global_use_cases()
        options = _options(use_cases)
        summaries = [use_case_summary(u) for u in use_cases] or html.P(
            "No global Use Case Templates yet.", className="text-muted small"
        )
        return msg, options, value, options, summaries

    @app.callback(
        Output(_fid("project-select"), "options"),
        Output(_fid("project-list"), "children"),
        Input(USE_CASE_STORE, "data"),
    )
    def list_project(store):
        """List the project's Use Case Templates."""
        use_cases = (store or {}).get("use_cases") or []
        summaries = [use_case_summary(u) for u in use_cases] or html.P(
            "No Use Case Templates in this config yet.", className="text-muted small"
        )
        return _options(use_cases), summaries

    for scope in _SCOPES:
        _register_details(app, scope, USE_CASE_STORE)
    _register_analytics(app, USE_CASE_STORE)


def _register_details(app: Dash, scope: str, use_case_store: str) -> None:
    """Load, option filter and save of the details form of one tab."""

    def f(name: str) -> str:
        return _fid(f"{scope}-{name}")

    fields = _detail_fields()
    areas = building_blocks().area_ids(True)

    def selected_template(selected: str, store: dict | None) -> dict:
        if scope == "global":
            return ucc.load_template(selected, _store()).model_dump()
        use_cases = (store or {}).get("use_cases") or []
        return next(u for u in use_cases if u["id"] == selected)

    @app.callback(
        *[Output(f(name), prop) for name, prop in fields],
        Output(f("rename-label"), "value"),
        Output(f("details-snapshot"), "data"),
        Input(f("select"), "value"),
        State(use_case_store, "data"),
        prevent_initial_call=True,
    )
    def load_details(selected, store):
        """Show the details of the selected Use Case Template (and snapshot)."""
        if not selected:
            raise PreventUpdate
        try:
            template = selected_template(selected, store)
        except (StopIteration, ValueError, OSError):
            raise PreventUpdate
        values = details_of(template)
        return *values, template["label"], list(values)

    @app.callback(
        *[Output(f(f"area-{a}"), "options") for a in areas],
        *[Input(f(f"area-{a}"), "value") for a in areas],
    )
    def filter_area_options(*chosen):
        """Offer an element only in one area of the template."""
        options = area_options(dict(zip(areas, chosen)))
        return tuple(options[a] for a in areas)

    def edited(selected, values, store) -> UseCaseTemplate:
        if not selected:
            raise ValueError(_SELECT_FIRST)
        phases, types, *rest = values
        area_values, (kpis, charts, viz) = rest[: len(areas)], rest[len(areas) :]
        return template_with_details(
            selected_template(selected, store),
            phases,
            types,
            dict(zip(areas, area_values)),
            kpis,
            charts,
            viz,
        )

    states = [State(f(name), prop) for name, prop in fields]

    if scope == "project":

        @app.callback(
            Output(use_case_store, "data", allow_duplicate=True),
            Output(f("details-msg"), "children"),
            Output(f("details-snapshot"), "data", allow_duplicate=True),
            Output(STORE_DIRTY, "data", allow_duplicate=True),
            Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
            Input(f("save"), "n_clicks"),
            # ADR 0049: the popup's "Save" requests this flow
            Input(STORE_SAVE_REQUEST, "data"),
            State(f("select"), "value"),
            *states,
            State(use_case_store, "data"),
            State(STORE_DIRTY, "data"),
            prevent_initial_call=True,
        )
        def save_project_details(_, request, selected, *rest):
            """Validate, write the project config and publish it.

            On success (ADR 0049) the surface is clean again, the snapshot
            follows the saved values and the request is acknowledged.
            """
            *values, store, dirty = rest
            dirty_key = f("save")
            # ADR 0049: idle on a renderer page-mount (no click, no popup request)
            if unsaved.is_mount_fire(_, request):
                raise PreventUpdate
            if ctx.triggered_id == STORE_SAVE_REQUEST and (
                dirty_key not in unsaved.requested_keys(request)
            ):
                raise PreventUpdate
            if not store:
                raise PreventUpdate
            try:
                cfg = ProjectUseCaseConfig.model_validate(
                    {k: v for k, v in store.items() if k != "path"}
                )
                cfg = replace_in_project(cfg, edited(selected, values, store))
                ucc.save_project_config(store["path"], cfg)
            except (ValidationError, ValueError, OSError) as exc:
                return no_update, _error(exc), no_update, no_update, no_update
            return (
                {"path": store["path"], **cfg.model_dump()},
                _ok("saved"),
                list(values),
                unsaved.mark_clean(dirty, dirty_key),
                unsaved.request_done(request, dirty_key),
            )

    else:

        @app.callback(
            Output(f("details-msg"), "children"),
            Output(f("list"), "children", allow_duplicate=True),
            Output(f("details-snapshot"), "data", allow_duplicate=True),
            Output(STORE_DIRTY, "data", allow_duplicate=True),
            Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
            Input(f("save"), "n_clicks"),
            # ADR 0049: the popup's "Save" requests this flow
            Input(STORE_SAVE_REQUEST, "data"),
            State(f("select"), "value"),
            *states,
            State(STORE_DIRTY, "data"),
            prevent_initial_call=True,
        )
        def save_global_details(_, request, selected, *rest):
            """Validate and write the global Use Case Template.

            On success (ADR 0049) the surface is clean again, the snapshot
            follows the saved values and the request is acknowledged.
            """
            *values, dirty = rest
            dirty_key = f("save")
            # ADR 0049: idle on a renderer page-mount (no click, no popup request)
            if unsaved.is_mount_fire(_, request):
                raise PreventUpdate
            if ctx.triggered_id == STORE_SAVE_REQUEST and (
                dirty_key not in unsaved.requested_keys(request)
            ):
                raise PreventUpdate
            try:
                ucc.save_template(edited(selected, values, None), _store())
            except (ValidationError, ValueError, OSError) as exc:
                return _error(exc), no_update, no_update, no_update, no_update
            summaries = [use_case_summary(u) for u in _global_use_cases()]
            return (
                _ok("saved"),
                summaries,
                list(values),
                unsaved.mark_clean(dirty, dirty_key),
                unsaved.request_done(request, dirty_key),
            )

    @app.callback(
        Output(STORE_DIRTY, "data", allow_duplicate=True),
        *[Input(f(name), prop) for name, prop in fields],
        State(f("details-snapshot"), "data"),
        State(STORE_DIRTY, "data"),
        prevent_initial_call=True,
    )
    def watch_details(*args):
        """Snapshot comparison (ADR 0049 opt-in): dirty is what differs.

        A renderer page-mount (several inputs appear at once) and a
        population write (several fields change at once) are no user
        edit — ``unsaved.single_trigger`` keeps the watch idle for them.
        """
        if not unsaved.single_trigger():
            raise PreventUpdate
        values, snapshot, dirty = list(args[:-2]), args[-2], args[-1]
        if values == snapshot:
            return unsaved.mark_clean(dirty, f("save"))
        return unsaved.mark_dirty(dirty, f("save"))
