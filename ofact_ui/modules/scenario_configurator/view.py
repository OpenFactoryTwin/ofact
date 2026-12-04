# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the layout and the callbacks of the scenario configurator (T-0115):

The generic editor core for the v2 scenario YAML (ADR 0021): one form per
section (parameters with rollover tooltips), a ResourceAgent table, loading
an existing YAML file, validation through ``ScenarioConfig`` and the YAML
download — mounted on the standalone page with plain ``sc-*`` ids, or per
scenario with a prefix.

The adaption surface of the Agent Model (Control tab of Data-Driven Model
Generation and the "agent-control" panel of every Scenario Analytics
scenario column, ADR 0039) lives in
``ofact_ui.modules.agent_model_adaption`` and reuses this editor core via
``register_editors`` / ``create_layout``.

Example:
    app.layout = create_layout()               # standalone page
    register_editors(app, ["sa-s1"])           # generic editor, all sections
"""

import base64
from pathlib import Path
from typing import Any, Optional

import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, ctx, dash_table, dcc, html, no_update
from dash.exceptions import PreventUpdate

from ofact.twin.agent_control_v2.config.scenario_config import (
    ScenarioConfigError,
)
from ofact_ui.modules.scenario_configurator import logic
from ofact_ui.modules.shared import current_agent_model, current_state_model, unsaved
from ofact_ui.modules.shared.state.store import STORE_DIRTY, STORE_SAVE_REQUEST

_FIELD = "sc-field"
_INFO = "sc-field-info"
_LABEL = "sc-field-label"


def _fid(prefix: str, suffix: str) -> str:
    """Full component id: ``sc-{suffix}``, prefixed when mounted per scenario."""
    return f"{prefix}-sc-{suffix}" if prefix else f"sc-{suffix}"


def _fid_uploader(url: str, prefix: str, suffix: str) -> str:
    """Id of an Upload component (outlined for readability)."""
    return _fid(prefix, suffix)


def get_stores() -> list:
    """Module-local stores (the data last loaded into the forms)."""
    return [dcc.Store(id=_fid("", "store-loaded"), data=logic.default_scenario())]


def create_layout(
    standalone: bool = True,
    prefix: str = "",
    sections=None,
    save_to_scenario: bool = True,
    save_agent_model: bool = False,
    stacked: bool = False,
) -> html.Div:
    """Scenario editor fragment: toolbar and the section forms.

    Args:
        standalone: Wrap in padding (standalone page).
        prefix: Scenario prefix (e.g. ``"sa-s1"``); empty leaves the
            plain ``sc-*`` ids of the standalone page.
        sections: Subset of :data:`logic.FORM_SECTIONS` to mount;
            ``None`` mounts all. The adaption module (ADR 0039) passes
            all sections except ``scenario`` — the scenario section
            lives in the scenario files (``models/scenarios/``,
            ADR 0035 §4).
        save_to_scenario: Mount the "Save to scenario" button; False on
            adaption mounts (agent model adaption editing only, ADR
            0039 — their "Save" writes the agent model file or downloads
            the YAML; scenario files are written by the Scenario
            Analytics columns).
        save_agent_model: The toolbar "Save" button writes
            ``models/agents/<name>_agents_v2.yaml`` (T-0146 Part A —
            the Control-tab mount) instead of downloading the YAML.
        stacked: One bordered parameter box per section instead of
            section tabs (the uniform box design of the Scenario
            Creation card; the adaption mounts use it, the standalone
            page keeps tabs).

    Returns:
        The editor fragment: toolbar (Load / Derive / Validate / Save /
        Save to scenario), messages, section tabs.
    """
    default = logic.default_scenario()
    if sections is not None:
        # Only mounted sections are visible; the hidden ones keep their
        # defaults (the Save flow fills them in via normalize).
        for section in logic.FORM_SECTIONS:
            if section not in sections and section in default:
                default[section] = logic.default_scenario()[section]
    toolbar = dbc.Row(
        [
            dbc.Col(
                dcc.Upload(
                    dbc.Button("Load model from disk", color="primary"),
                    id=_fid(prefix, "upload"),
                    accept=".yaml,.yml",
                ),
                width="auto",
            ),
            dbc.Col(
                dbc.Button(
                    "Derive from current model",
                    id=_fid(prefix, "derive"),
                    color="primary",
                ),
                width="auto",
            ),
            dbc.Col(
                dbc.Button("Validate", id=_fid(prefix, "validate"), color="secondary"),
                width="auto",
            ),
            dbc.Col(
                dbc.Button("Save", id=_fid(prefix, "download-button"), color="success"),
                width="auto",
            ),
            # "Save to scenario" only on editor mounts that own scenario
            # files (standalone page); the Control tab of Data-Driven
            # Model Generation is base-model editing only (ADR 0035 §4) —
            # its "Save" downloads the YAML.
            *(
                [
                    dbc.Col(
                        dbc.Button(
                            "Save to scenario",
                            id=_fid(prefix, "save"),
                            color="success",
                        ),
                        width="auto",
                    )
                ]
                if save_to_scenario
                else []
            ),
            dcc.Download(id=_fid(prefix, "download")),
        ],
        className="g-2 mb-3",
    )
    return html.Div(
        [
            dcc.Store(
                id=_fid(prefix, "store-loaded"),
                data=logic.default_scenario() if sections is None else default,
            ),
            # the data the forms were last loaded from (upload, derive): the
            # baseline of the column change list and of runs (ADR 0050)
            dcc.Store(
                id=_fid(prefix, "store-baseline"),
                data=logic.default_scenario() if sections is None else default,
            ),
            toolbar,
            html.Div(id=_fid(prefix, "messages")),
            dbc.Row(
                [
                    dbc.Col(
                        html.Div(
                            id=_fid(prefix, "forms"),
                            children=build_forms(
                                prefix, default, sections, stacked=stacked
                            ),
                        ),
                        md=12,
                    )
                ]
            ),
        ],
        className="p-3" if standalone else None,
    )


def save_scenario_button(prefix: str = "") -> dbc.Button:
    """The "Save scenario" button of one Scenario Creation card (ADR 0035 §4).

    One button per scenario column, mounted before "Start Simulation" in
    the Run Simulation card (T-0280, user 2026-12-01: save first, then
    run): its save writes the scenario column as the scenario YAML to
    ``models/scenarios/<name>.yaml`` — plus, for a column with unsaved
    model edits, the thin variant backing them. The button's message
    area (``<prefix>-sc-messages``) is no part of the fragment: the Run
    Simulation card places it above both buttons — one compact line
    instead of stacked alerts (user, 2026-11-30).

    Args:
        prefix: Scenario prefix (e.g. ``"sa-s1"``); empty for a single
            mount with plain ``sc-*`` ids.

    Returns:
        The save button alone (id ``<prefix>-sc-save``).
    """
    return dbc.Button(
        "Save scenario",
        id=_fid(prefix, "save"),
        color="success",
    )


# One bordered box per section in stacked mode — the same parameter-box
# design the Scenario Creation card uses for every other parameter.
_SECTION_BOX_CLASSES = "border rounded p-2"


# The areas of the stacked (adaption) editor — the "C." sub-areas of the
# Agents Model Adaption area of the Scenario Creation card (user,
# 2026-11-19): the mounted form sections grouped under lettered headers,
# each of them collapsible, collapsed by default. Each group entry is a
# section key, or a tuple of keys of which the first names the box:
# ("release", "system") folds the system fields into the Release box.
# The agents-area pieces ride inside their role boxes (see
# :func:`_stacked_extras`) — there is no separate agents box.
_STACKED_AREAS = (
    (
        "C.1 Agent Specification",
        "fa-user-gear",
        (("release", "system"), "order_agent", "resource_agent"),
    ),
    ("C.2 Simulation Execution", "fa-gears", ("engine",)),
    ("C.3 Technical Staff", "fa-screwdriver-wrench", ("runtime",)),
)

# The sub-area header style of the Scenario Creation card, black like
# "B.1 …" (builder.py owns the canonical style; mirrored here so the
# configurator core does not import the analytics layout; user, 2026-12-02)
_AREA_HEADER_CLASSES = "small fw-bold"


# The header row above the agent areas (not a section box)
_AGENT_HEADER_CLASSES = "border rounded p-2 bg-light"


def _agent_header(prefix: str, data: dict) -> html.Div:
    """The header above the agent areas: Agent Template and Agent Variants.

    The Agent Template control is the ``profile`` field itself, so
    :func:`collect` reads it like every other field (ADR 0048).

    Args:
        prefix: Editor prefix.
        data: Scenario data as the panel shows it.

    Returns:
        One row: the template dropdown with the count of its preset fields,
        then one variant dropdown per agent type (only ``Default`` today).
    """
    profile = str(data.get("profile") or "")
    total = sum(len(area.parameters) for area in logic.PARAMETER_AREAS)
    preset = len(logic.TEMPLATE_PRESETS.get(profile, {}))
    label = [
        dbc.Label(
            "Agent Template",
            className="small fw-semibold mb-0",
            id={"type": _LABEL, "path": "profile", "pfx": prefix},
        )
    ]
    info_text = logic.field_info("profile")
    if info_text:
        label.append(_info_icon({"type": _INFO, "path": "profile", "pfx": prefix}))
    template = dbc.Col(
        [
            html.Div(
                label, className="d-flex align-items-center", style={"gap": "2px"}
            ),
            _field_control(prefix, "profile", profile),
            html.Small(
                f"{preset} / {total}",
                id=_fid(prefix, "template-count"),
                className="text-muted",
            ),
        ]
        + (
            [
                dbc.Tooltip(
                    info_text,
                    target={"type": _INFO, "path": "profile", "pfx": prefix},
                    placement="right",
                )
            ]
            if info_text
            else []
        ),
        md=3,
    )
    # the Agent Variants sit in the box of their agent (user, 2026-12-02)
    return html.Div(
        dbc.Row([template], className="g-2"),
        id=_fid(prefix, "agent-header"),
        className=_AGENT_HEADER_CLASSES,
    )


def _agent_variant(prefix: str, agent: str) -> html.Div:
    """The Agent Variant dropdown of one agent (only ``Default`` today, ADR 0048).

    Args:
        prefix: Editor prefix.
        agent: Agent type key (``release_agent``, ``order_agent``, ...).

    Returns:
        The labelled dropdown that heads the agent's box.
    """
    # bold label, the dropdown on the same line (user, 2026-12-02)
    return html.Div(
        [
            dbc.Label("Agent Variant", className="small fw-bold mb-0 text-nowrap"),
            dbc.Select(
                id=_fid(prefix, f"variant-{agent}"),
                options=[{"label": "Default", "value": "Default"}],
                value="Default",
                size="sm",
                style={"maxWidth": "240px"},
            ),
        ],
        className="d-flex align-items-center gap-2 mb-2",
    )


def _stacked_area(title: str, icon: str, idx: int, boxes: list) -> html.Details:
    """One collapsible area: its lettered header toggles the boxes below.

    Default collapsed (user, 2026-11-19). The native ``<details>`` /
    ``<summary>`` pair needs no callback and no stylesheet — the header
    carries the graded title colour (styles.py TITLE_COLOR, user
    2026-11-19: dark slate blue, like the sub-areas of the Scenario
    Creation card) with the area icon, and the browser's own disclosure
    marker shows the open/closed state.
    """
    return html.Details(
        [
            html.Summary(
                html.Span(
                    [html.I(className=f"fas {icon} me-2"), title],
                    className=_AREA_HEADER_CLASSES,
                ),
                style={
                    # black like the Scenario Creation headers (user, 2026-12-01)
                    "color": "#212529",
                    "borderTop": "1px solid #e9ecef" if idx else "none",
                    "marginTop": "12px" if idx else "0",
                    "paddingTop": "8px" if idx else "0",
                    "marginBottom": "2px",
                },
            ),
        ]
        + boxes,
        className="sc-area",
    )


def _agent_box(title: str, body) -> html.Details:
    """One bordered, collapsible agent box (collapsed by default, user 2026-12-02)."""
    return html.Details(
        [
            html.Summary(
                title,
                className="form-label small fw-semibold mb-0",
                style={"cursor": "pointer"},
            ),
            html.Div(body, className="mt-2"),
        ],
        className=_SECTION_BOX_CLASSES,
    )


def _section_box(title: str, body) -> html.Div:
    """One bordered parameter box: section title on top, the fields below."""
    return html.Div(
        [
            html.Div(title, className="form-label small fw-semibold mb-2"),
            body,
        ],
        className=_SECTION_BOX_CLASSES,
    )


def _field_control(
    prefix: str, path: str, text: str, options=None, disabled: bool = False
):
    """The input of one field: a dropdown where the domain defines a fixed
    value list, a free-text input otherwise.

    Args:
        prefix: Editor prefix ("", "sa-s1", ...).
        path: Dotted field path (e.g. ``"release.criterion.type"``).
        text: The field's current value text.
        options: Pre-computed options override (tests); ``None`` derives
            them from :func:`logic.field_options`.
        disabled: Read-only control (a fixed field, ADR 0048); its value is
            still collected.

    Returns:
        The control carrying the pattern id
        ``{"type": _FIELD, "path": path, "pfx": prefix}``; locked options
        (concepts only, not implemented) render disabled.
    """
    field_id = {"type": _FIELD, "path": path, "pfx": prefix}
    if options is None:
        options = logic.field_options(path, text)
    if options is None:
        return dbc.Input(
            id=field_id, value=text, size="sm", debounce=True, disabled=disabled
        )
    return dbc.Select(
        id=field_id,
        options=[
            {"label": option.value, "value": option.value, "disabled": option.locked}
            for option in options
        ],
        value=text,
        size="sm",
        disabled=disabled,
    )


def _field_row(
    prefix: str,
    path: str,
    text: str,
    layer: Optional[str] = None,
    disabled: bool = False,
    hidden: bool = False,
) -> list:
    """One field row: label (with layer mark), info icon, control, tooltip.

    Args:
        prefix: Editor prefix.
        path: Dotted field path.
        text: The field's current value text.
        layer: Layer key of the field (ADR 0048); draws a small mark in the
            layer colour before the label. ``None`` draws none.
        disabled: Read-only control (fixed fields).
        hidden: Hide the row (a dependent field whose gate does not match);
            it stays mounted, so :func:`collect` reads it.

    Returns:
        The row, followed by its tooltip when the field has help text.
    """
    label_text = path.split(".", 1)[-1]
    options = logic.field_options(path, text)
    info_text = logic.field_info(path, options)
    # Label + info icon in one flex line: the icon hugs the text; no
    # nested col-width on the label (that pushed the icon mid-word).
    label = []
    if layer is not None:
        label.append(
            html.Span(
                title=dict(logic.PARAMETER_LAYERS)[layer],
                className="me-1",
                style={
                    "display": "inline-block",
                    "width": "9px",
                    "height": "9px",
                    "borderRadius": "2px",
                    "background": _LAYER_COLORS[layer],
                },
            )
        )
    label.append(
        dbc.Label(
            label_text,
            html_for=None,
            className="small",
            id={"type": _LABEL, "path": path, "pfx": prefix},
        )
    )
    if info_text:
        label.append(_info_icon({"type": _INFO, "path": path, "pfx": prefix}))
    row_kwargs = {}
    if path in logic.FIELD_CONDITIONS:
        # dependent fields get a row id: the visibility callback toggles it
        row_kwargs["id"] = {"type": _ROW, "path": path, "pfx": prefix}
        row_kwargs["style"] = _HIDDEN if hidden else {}
    rows = [
        dbc.Row(
            [
                dbc.Col(
                    label,
                    width=5,
                    className="small d-flex align-items-center flex-wrap",
                    style={"gap": "2px"},
                ),
                dbc.Col(
                    _field_control(
                        prefix, path, text, options=options, disabled=disabled
                    ),
                    width=7,
                ),
            ],
            className="mb-1",
            **row_kwargs,
        )
    ]
    if info_text:
        rows.append(
            dbc.Tooltip(
                info_text,
                target={"type": _INFO, "path": path, "pfx": prefix},
                placement="right",
            )
        )
    return rows


def _section_form(prefix: str, data: dict, section: str) -> html.Div:
    """One section's field rows: labels, inputs, info icons + tooltips."""
    rows = []
    for path, text in logic.section_fields(data, section):
        rows += _field_row(prefix, path, text)
    return html.Div(rows, className="pt-2")


# Layer colours of the field marks (ADR 0048; the colours of the schema)
_LAYER_COLORS = {
    "procedure": "#3d5a9e",
    "sizing": "#b7791f",
    "run_limits": "#2f7d6d",
    "fixed": "#a7afb8",
}
_HIDDEN = {"display": "none"}
_ROW = "sc-field-row"
_LAYER_ORDER = {key: index for index, (key, _) in enumerate(logic.PARAMETER_LAYERS)}

# Agent box (first section of the box) -> agent of the parameter areas and
# the sections whose fields the areas show (ADR 0048)
_AGENT_BOXES = {
    "release": ("release_agent", ("release", "system")),
    "order_agent": ("order_agent", ("order_agent",)),
    "resource_agent": ("resource_agent", ("resource_agent",)),
}


def dependent_row_styles(values: list, ids: list, row_ids: list) -> list:
    """Return the style of every dependent field row for the current values.

    Args:
        values: Current texts of the panel fields.
        ids: Pattern ids of the panel fields, in the order of ``values``.
        row_ids: Pattern ids of the dependent field rows.

    Returns:
        ``{}`` (shown) or ``{"display": "none"}`` per row, in row order.
    """
    texts = {
        field_id.get("path"): (value if value is None else str(value))
        for field_id, value in zip(ids or [], values or [])
    }
    styles = []
    for row_id in row_ids or []:
        gate, gate_values, shown_when_in = logic.FIELD_CONDITIONS[row_id["path"]]
        shown = (texts.get(gate) in gate_values) == shown_when_in
        styles.append({} if shown else dict(_HIDDEN))
    return styles


def _agent_areas_form(prefix: str, data: dict, agent: str, sections) -> html.Div:
    """The parameter areas of one agent box (ADR 0048).

    Each area is a collapsible block (collapsed by default) with its fields
    ordered procedure, sizing, run limits; fixed fields sit read-only in a
    collapsed "Fixed" row. Dependent fields whose gate does not match are
    hidden but mounted. Fields of the sections that no area lists are shown
    in a last "Further" block, so nothing is dropped.

    Args:
        prefix: Editor prefix.
        data: Scenario data as the panel shows it.
        agent: ``release_agent``, ``order_agent`` or ``resource_agent``.
        sections: The sections whose fields the box shows.

    Returns:
        The areas of the agent, in schema order.
    """
    texts = {
        path: text
        for section in sections
        for path, text in logic.section_fields(data, section)
    }
    visible = logic.visible_fields(data)
    blocks = []
    listed = set()
    for area in logic.PARAMETER_AREAS:
        if area.agent != agent:
            continue
        present = [(path, layer) for path, layer in area.parameters if path in texts]
        listed |= {path for path, _ in area.parameters}
        if not present:
            continue
        ordered = sorted(present, key=lambda item: _LAYER_ORDER[item[1]])
        rows = []
        fixed = []
        for path, layer in ordered:
            row = _field_row(
                prefix,
                path,
                texts[path],
                layer=layer,
                disabled=layer == "fixed",
                hidden=path not in visible,
            )
            (fixed if layer == "fixed" else rows).extend(row)
        if fixed:
            rows.append(
                html.Details(
                    [html.Summary("Fixed", className="small text-muted"), *fixed],
                    className="mt-1",
                )
            )
        blocks.append(
            html.Details(
                [
                    html.Summary(
                        [
                            html.Span(f"{area.number} {area.title}"),
                            html.Small(f" {len(present)}", className="text-muted"),
                        ],
                        className="small fw-semibold",
                    ),
                    html.Div(rows, className="pt-1"),
                ],
                id=_fid(prefix, f"area-{area.number}"),
                className="mb-1",
            )
        )
    further = [path for path in texts if path not in listed]
    if further:
        rows = []
        for path in further:
            rows += _field_row(prefix, path, texts[path])
        blocks.append(
            html.Details(
                [html.Summary("Further", className="small fw-semibold"), *rows],
                className="mb-1",
            )
        )
    return html.Div(blocks, className="pt-2")


def _info_icon(icon_id):
    """The rollover info icon of one help target."""
    return html.I(
        className="fa-solid fa-circle-info ms-1",
        style={
            "fontSize": "0.7em",
            "color": "#6c757d",
            "cursor": "help",
        },
        id=icon_id,
    )


# The illustrations of the agent overview live in ``ofact_ui/assets`` —
# the single served assets folder of every entry point (user,
# 2026-11-19: single point of truth) — so the cards reference them as
# plain asset URLs; no copying, no data URIs (which once rode the
# layout because the old served folder differed between the apps).
_AGENTS_ASSETS = Path(__file__).resolve().parents[2] / "assets"


def _agent_image_url(filename: str) -> Optional[str]:
    """The asset URL of one illustration (None if the file is missing)."""
    if (_AGENTS_ASSETS / filename).exists():
        return f"/assets/{filename}"
    return None


def _agent_card(agent: dict) -> html.Div:
    """One agent role card: illustration thumbnail with the role text beside it.

    Compact form (user, 2026-11-19: about a quarter of the former size,
    right under the section title): the illustration shrinks to a
    thumbnail, the role name, description and goals sit next to it —
    the goals as bordered chips, replacing the former on-image overlays
    (not legible at thumbnail size).
    """
    color = agent["color"]
    illustration_src = _agent_image_url(agent["image"])
    illustration = (
        html.Img(
            src=illustration_src,
            style={"width": "100%", "display": "block", "borderRadius": "6px"},
        )
        if illustration_src
        # aspect-ratio placeholder while the SVGs are missing
        else html.Div(style={"paddingTop": "75%", "background": "#f7f9fc"})
    )
    chips = [
        html.Span(
            text,
            style={
                "border": f"1.5px solid {color}",
                "borderRadius": "10px",
                "padding": "0 6px",
                "fontSize": "0.75em",
                "whiteSpace": "nowrap",
                "color": color,
                "backgroundColor": "rgba(255,255,255,0.65)",
            },
        )
        for text, _, _ in agent["goals"]
    ]
    return html.Div(
        [
            html.Div(
                illustration,
                style={"flex": "0 0 25%", "minWidth": "72px", "maxWidth": "140px"},
            ),
            html.Div(
                [
                    html.Div(
                        agent["name"],
                        style={
                            "color": color,
                            "fontWeight": "bold",
                            "margin": "0 0 4px",
                        },
                    ),
                    html.P(
                        agent["description"],
                        style={
                            "margin": "0 0 4px",
                            "color": "#444",
                            "fontSize": "0.8em",
                        },
                    ),
                    html.Div(
                        chips,
                        style={"display": "flex", "gap": "6px", "flexWrap": "wrap"},
                    ),
                ],
                style={"flex": "1 1 auto", "minWidth": "140px"},
            ),
        ],
        style={
            "display": "flex",
            "gap": "10px",
            "alignItems": "center",
            "background": "white",
            "borderRadius": "8px",
            "boxShadow": "0 1px 4px rgba(0,0,0,0.08)",
            "padding": "6px",
        },
    )


def _agent_overview() -> html.Div:
    """The three agent role cards above the agents table (user, 2026-11-19)."""
    return html.Div(
        [_agent_card(agent) for agent in logic.AGENT_OVERVIEW],
        style={
            "display": "flex",
            "gap": "10px",
            "flexWrap": "wrap",
            "marginBottom": "10px",
        },
    )


def _agent_card_for(section: str):
    """The overview card of the agent role that belongs to ``section``.

    ``logic.AGENT_OVERVIEW`` carries the section each card belongs to
    (the Release box shows the Order Pool card, and so on); ``None``
    for sections without a card.
    """
    for agent in logic.AGENT_OVERVIEW:
        if agent["section"] == section:
            return _agent_card(agent)
    return None


def _agent_pool_field(prefix: str, order_pool: str) -> list:
    """The order pool agent field: label row, input, rollover help.

    Owns the ``{prefix}-sc-order-pool`` input id — on stacked mounts it
    rides inside the Release box (user, 2026-11-19), on tab mounts in
    the agents tab; collect() reads it wherever it sits.
    """
    pool_info = _fid(prefix, "order-pool-info")
    return [
        dbc.Row(
            [
                dbc.Col(
                    html.Span(
                        [
                            dbc.Label("order pool agent", className="small"),
                            _info_icon(pool_info),
                        ],
                        className="small d-flex align-items-center",
                        style={"gap": "2px"},
                    ),
                    width=5,
                ),
                dbc.Col(
                    dbc.Input(
                        id=_fid(prefix, "order-pool"),
                        value=order_pool,
                        size="sm",
                        debounce=True,
                    ),
                    width=7,
                ),
            ],
            className="my-2",
        ),
        dbc.Tooltip(
            logic.AGENTS_HELP["order_pool"],
            target=pool_info,
            placement="right",
        ),
    ]


def _agents_table(prefix: str, data: dict) -> list:
    """The ResourceAgent table with its add button and column caption.

    Owns the ``{prefix}-sc-agents`` table and ``{prefix}-sc-add-agent``
    button ids — on stacked mounts the block rides inside the Resource
    Agent box (user, 2026-11-19), on tab mounts in the agents tab.
    """
    add_info = _fid(prefix, "add-agent-info")
    return [
        dash_table.DataTable(
            id=_fid(prefix, "agents"),
            columns=[{"name": c, "id": c} for c in logic.AGENT_COLUMNS],
            data=logic.agent_rows(data),
            editable=True,
            row_deletable=True,
            style_cell={"fontSize": "0.85rem", "textAlign": "left"},
        ),
        html.Span(
            [
                dbc.Button(
                    [html.I(className="fas fa-user-plus me-2"), "Add ResourceAgent"],
                    id=_fid(prefix, "add-agent"),
                    color="primary",
                    outline=True,
                    size="sm",
                    className="mt-2",
                ),
                _info_icon(add_info),
            ],
            className="d-inline-flex align-items-center",
        ),
        dbc.Tooltip(
            logic.AGENTS_HELP["add_agent"],
            target=add_info,
            placement="right",
        ),
        html.P(logic.AGENTS_HELP["columns"], className="small text-muted mt-1"),
    ]


def _agents_form(prefix: str, data: dict) -> html.Div:
    """The agents tab: agent role cards, order pool agent, table, infoboxes."""
    order_pool = ((data.get("agents") or {}).get("order_pool") or {}).get("name", "")
    return html.Div(
        [_agent_overview()]
        + _agent_pool_field(prefix, order_pool)
        + _agents_table(prefix, data)
    )


def _stacked_extras(prefix: str, data: dict, section: str, order_pool: str) -> list:
    """Agents-area pieces that ride at the end of their role section box.

    The former Agents tab/box splits across its role sections (user,
    2026-11-19): the order pool field rides at the end of the Release
    Agent box, the ResourceAgent table with its add button at the end
    of the Resource Agent box. The ids stay the ones of the agents
    area — :func:`collect` and the add-agent callback read them
    wherever they sit, every save flow keeps working. The role cards
    are not part of this helper: they sit directly under their box
    title (:func:`build_forms` prepends them).
    """
    if section == "release":
        return _agent_pool_field(prefix, order_pool)
    if section == "resource_agent":
        return _agents_table(prefix, data)
    return []


def build_forms(prefix: str, data: dict, sections=None, stacked: bool = False):
    """The section forms: one tab per section or one box per section.

    Args:
        prefix: Editor prefix ("", "sa-s1", ...).
        data: Scenario data (loaded or defaults).
        sections: Subset of :data:`logic.FORM_SECTIONS` to mount;
            ``None`` mounts all (the standalone editor default).
        stacked: Render the mounted sections as one bordered parameter
            box per section, grouped into the collapsible areas of the
            Scenario Creation card (``C.1 Agent Specification`` …
            ``C.3 Technical Staff``; collapsed by default; the system
            fields ride inside the Release box, the agents-area pieces
            inside their role boxes) instead of tabs. The ids of the
            fields stay the same, so :func:`collect` and every save
            flow are unaffected.
    """
    mounted = tuple(sections) if sections is not None else logic.FORM_SECTIONS
    if stacked:
        mounted_set = set(mounted)
        grouped = {
            key
            for _, _, groups in _STACKED_AREAS
            for group in groups
            for key in (group if isinstance(group, tuple) else (group,))
        }
        order_pool = ((data.get("agents") or {}).get("order_pool") or {}).get(
            "name", ""
        )
        nodes: list = []
        for idx, (title, icon, groups) in enumerate(_STACKED_AREAS):
            boxes = []
            for group in groups:
                keys = [
                    key
                    for key in (group if isinstance(group, tuple) else (group,))
                    if key in mounted_set
                ]
                if not keys:
                    continue
                # the role card sits directly under the box title (user,
                # 2026-11-19), the section fields follow
                agent_box = _AGENT_BOXES.get(keys[0])
                if agent_box is not None:
                    # the agent boxes show their parameter areas (ADR 0048)
                    agent, agent_sections = agent_box
                    form = html.Div(
                        [
                            _agent_variant(prefix, agent),
                            _agent_areas_form(
                                prefix,
                                data,
                                agent,
                                [key for key in agent_sections if key in mounted_set],
                            ),
                        ]
                    )
                    tail = [key for key in keys[1:] if key not in agent_sections]
                else:
                    form = _section_form(prefix, data, keys[0])
                    tail = keys[1:]
                parts = [
                    piece
                    for piece in (_agent_card_for(keys[0]), form)
                    if piece is not None
                ]
                # the tail sections ride inside the box of the first,
                # each behind a subtle divider
                parts += [
                    html.Div(
                        _section_form(prefix, data, key),
                        className="mt-2 pt-2 border-top",
                    )
                    for key in tail
                ]
                # agents-area pieces at the end of their role box (user,
                # 2026-11-19): the order pool field in the Release Agent
                # box, the ResourceAgent table + add button in the
                # Resource Agent box
                extras = _stacked_extras(prefix, data, keys[0], order_pool)
                if extras:
                    parts.append(html.Div(extras, className="mt-2 pt-2 border-top"))
                body = parts[0] if len(parts) == 1 else html.Div(parts)
                box = _agent_box if agent_box is not None else _section_box
                boxes.append(box(logic.section_label(keys[0]), body))
            nodes.append(_stacked_area(title, icon, idx, boxes))
        if not ({"release", "resource_agent"} & mounted_set):
            # a stacked mount without the Release and Resource Agent
            # sections would lose the order pool field and the agents
            # table — their ids must exist for collect(); mount the
            # compound agents box as a fallback (cannot happen on the
            # adaption mounts, which mount every section except scenario)
            nodes.append(
                _section_box(logic.section_label("agents"), _agents_form(prefix, data))
            )
        if "profile" in mounted_set:
            # the Agent Template heads the agent areas (ADR 0048)
            nodes.insert(0, _agent_header(prefix, data))
            grouped.add("profile")
        for section in (s for s in mounted if s not in grouped):
            # not part of any area (e.g. a stacked scenario section):
            # still rendered, headerless, so nothing is silently dropped
            nodes.append(
                _section_box(
                    logic.section_label(section), _section_form(prefix, data, section)
                )
            )
        return html.Div(nodes, className="d-grid gap-2")
    tabs = [
        dbc.Tab(
            _section_form(prefix, data, section),
            label=logic.section_label(section),
            tab_id=section,
        )
        for section in mounted
    ]
    tabs.append(
        dbc.Tab(
            _agents_form(prefix, data),
            label=logic.section_label("agents"),
            tab_id="agents",
        )
    )
    return dbc.Tabs(tabs, active_tab=mounted[0] if mounted else "agents")


def collect(
    prefix: str, loaded: dict, ids: list, values: list, pool: str, rows: list
) -> dict:
    """Scenario data from the loaded data and this editor's form values.

    Only the pattern-matching fields of *this* prefix count (the ALL
    matcher sees every mounted editor's inputs; ``pfx`` separates them).
    """
    fields = {
        field_id["path"]: value
        for field_id, value in zip(ids, values)
        if field_id.get("pfx", "") == prefix
    }
    data = logic.apply_fields(loaded or {}, fields)
    return logic.apply_agents(data, pool, rows or [])


def register_callbacks(app, standalone: bool = True, prefixes=None) -> None:
    """Wire the editor callbacks for the scenario editor mounts.

    Args:
        app: The Dash app.
        standalone: Kept for the ADR 0003 signature; styling only.
        prefixes: Scenario prefixes with an editor mount (e.g.
            ``["sa-s1", "sa-s2"]``). ``None`` registers the un-prefixed
            standalone editor (``[""]``). The adaption surface (Control
            tab, agent-control panels) lives in
            ``ofact_ui.modules.agent_model_adaption`` (ADR 0039).
    """
    register_editors(app, [""] if prefixes is None else prefixes)


def register_editors(
    app,
    prefixes: list,
    sections=None,
    save_to_scenario: bool = True,
    save_agent_model: bool = False,
    stacked: bool = False,
) -> None:
    """Wire the editor callbacks for the given mounts (generic editor core).

    Args:
        app: The Dash app.
        prefixes: Editor prefixes (``[""]`` for the standalone page,
            ``["sa-s1"]`` for a scenario editor, ``["mg-ctl"]`` or
            ``["sa-s1-ctl"]`` from the adaption module, ...).
        sections: Mounted sections; ``None`` mounts all — the scenario
            editor default.
        save_to_scenario: Wire the "Save to scenario" button — only for
            editor mounts that own scenario files (the adaption surface
            passes False, ADR 0039).
        save_agent_model: The "Save" button writes the agent model file
            next to the Static State Model (T-0146 Part A — the
            Control-tab mount) instead of downloading the YAML.
        stacked: Re-render the forms as one bordered parameter box per
            section (must match the mount's ``create_layout`` call —
            the store→forms callback replaces the initial DOM).
    """
    _register_scenario_editor_callbacks(
        app,
        prefixes,
        sections=sections,
        save_to_scenario=save_to_scenario,
        save_agent_model=save_agent_model,
        stacked=stacked,
    )


# ── "Save scenario" button (Run Simulation card, per prefix) ───────────────────
#
# Registered by the Scenario Analytics module
# (analytics.callbacks.simulation._register_save_scenario): the button
# writes the *column* — the base models and parameters selected in that
# scenario column — not the current in-memory StateModel. Its message
# area (``<prefix>-sc-messages``, written by save and run) is placed by
# the card header directly under the Scenario picker
# (builder._scenario_pick_row), no longer in this fragment.


# ── Scenario editor (per prefix) ───────────────────────────────────────────────


def _is_bare_agent_model(data: Any) -> bool:
    """Whether loaded YAML is a bare agent model (ADR 0035 split form).

    A split agent model file carries only ``order_pool`` and
    ``resource_agents``; a scenario YAML carries ``scenario`` (and more).
    """
    if not isinstance(data, dict) or not data:
        return False
    return set(data) <= {"order_pool", "resource_agents"} and "resource_agents" in data


def _register_scenario_editor_callbacks(
    app,
    prefixes: list,
    sections=None,
    save_to_scenario: bool = True,
    save_agent_model: bool = False,
    stacked: bool = False,
) -> None:
    for prefix in prefixes:

        @app.callback(
            Output(_fid(prefix, "store-loaded"), "data"),
            Output(_fid(prefix, "store-baseline"), "data", allow_duplicate=True),
            Output(_fid(prefix, "messages"), "children", allow_duplicate=True),
            Input(_fid(prefix, "upload"), "contents"),
            State(_fid(prefix, "upload"), "filename"),
            prevent_initial_call=True,
        )
        def load_file(contents, filename, _pfx=prefix, _sections=sections):
            try:
                text = base64.b64decode(contents.split(",", 1)[1]).decode("utf-8")
                data = logic.load_yaml(text)
                if _is_bare_agent_model(data):
                    # bare agent model file (ADR 0035 split form): wrap
                    # it so the agents table and validate see it
                    data = {"agents": data}
                data = logic.normalize(data)
            except (ValueError, UnicodeDecodeError) as error:
                return (
                    no_update,
                    no_update,
                    dbc.Alert(f"{filename}: {error}", color="danger"),
                )
            if _sections is not None:
                for section in logic.FORM_SECTIONS:
                    if section not in _sections:
                        data.pop(section, None)
            return (
                data,
                data,
                dbc.Alert(f"Loaded {filename}", color="info", duration=4000),
            )

        @app.callback(
            Output(_fid(prefix, "forms"), "children"),
            Input(_fid(prefix, "store-loaded"), "data"),
        )
        def render_forms(data, _pfx=prefix, _sections=sections, _stacked=stacked):
            return build_forms(
                _pfx, data or logic.default_scenario(), _sections, stacked=_stacked
            )

        # Criterion fields follow the type dropdown (b5): collect the
        # current form values, switch the criterion and re-normalize;
        # the existing store→forms callback re-renders the fields.
        @app.callback(
            Output(_fid(prefix, "store-loaded"), "data", allow_duplicate=True),
            Input(
                {"type": _FIELD, "path": "release.criterion.type", "pfx": prefix},
                "value",
            ),
            State({"type": _FIELD, "path": ALL, "pfx": prefix}, "value"),
            State({"type": _FIELD, "path": ALL, "pfx": prefix}, "id"),
            State(_fid(prefix, "order-pool"), "value"),
            State(_fid(prefix, "agents"), "data"),
            State(_fid(prefix, "store-loaded"), "data"),
            prevent_initial_call=True,
        )
        def switch_criterion(new_type, values, ids, pool, rows, loaded, _pfx=prefix):
            if not new_type:
                return no_update
            data = collect(_pfx, loaded, ids, values, pool, rows)
            return logic.switch_criterion_type(data, new_type)

        if stacked:
            # dependent fields follow their gate without a re-render (ADR 0048)
            @app.callback(
                Output({"type": _ROW, "path": ALL, "pfx": prefix}, "style"),
                Input({"type": _FIELD, "path": ALL, "pfx": prefix}, "value"),
                State({"type": _FIELD, "path": ALL, "pfx": prefix}, "id"),
                State({"type": _ROW, "path": ALL, "pfx": prefix}, "id"),
                prevent_initial_call=True,
            )
            def follow_gates(values, ids, row_ids):
                return dependent_row_styles(values, ids, row_ids)

            # Agent Template switch (ADR 0048): the preset fields of the new
            # template are written, every other field keeps its value; the
            # store→forms callback re-renders, the baseline stays (T-0273)
            @app.callback(
                Output(_fid(prefix, "store-loaded"), "data", allow_duplicate=True),
                Input({"type": _FIELD, "path": "profile", "pfx": prefix}, "value"),
                State({"type": _FIELD, "path": ALL, "pfx": prefix}, "value"),
                State({"type": _FIELD, "path": ALL, "pfx": prefix}, "id"),
                State(_fid(prefix, "order-pool"), "value"),
                State(_fid(prefix, "agents"), "data"),
                State(_fid(prefix, "store-loaded"), "data"),
                prevent_initial_call=True,
            )
            def switch_template(name, values, ids, pool, rows, loaded, _pfx=prefix):
                if not name or name == (loaded or {}).get("profile"):
                    return no_update
                data = collect(_pfx, loaded, ids, values, pool, rows)
                try:
                    return logic.apply_template(data, name)
                except ValueError:
                    return no_update

        @app.callback(
            Output(_fid(prefix, "agents"), "data"),
            Input(_fid(prefix, "add-agent"), "n_clicks"),
            State(_fid(prefix, "agents"), "data"),
            prevent_initial_call=True,
        )
        def add_agent(_, rows):
            return (rows or []) + [{column: "" for column in logic.AGENT_COLUMNS}]

        @app.callback(
            Output(_fid(prefix, "messages"), "children"),
            Output(_fid(prefix, "download"), "data"),
            Output(STORE_DIRTY, "data", allow_duplicate=True),
            Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
            Input(_fid(prefix, "validate"), "n_clicks"),
            Input(_fid(prefix, "download-button"), "n_clicks"),
            # ADR 0049: the popup's "Save" requests this flow when the
            # Control-tab surface (save_agent_model) is the dirty one
            Input(STORE_SAVE_REQUEST, "data"),
            State({"type": _FIELD, "path": ALL, "pfx": prefix}, "value"),
            State({"type": _FIELD, "path": ALL, "pfx": prefix}, "id"),
            State(_fid(prefix, "order-pool"), "value"),
            State(_fid(prefix, "agents"), "data"),
            State(_fid(prefix, "store-loaded"), "data"),
            State(STORE_DIRTY, "data"),
            prevent_initial_call=True,
        )
        def validate_or_download(
            _,
            __,
            request,
            values,
            ids,
            pool,
            rows,
            loaded,
            dirty,
            _pfx=prefix,
            _save=save_agent_model,
        ):
            dirty_key = _fid(_pfx, "download-button")
            # ADR 0049: idle on a renderer page-mount (no click, no popup request)
            if _ is None and __ is None and not unsaved.requested_keys(request):
                raise PreventUpdate
            if ctx.triggered_id == STORE_SAVE_REQUEST and (
                not _save or dirty_key not in unsaved.requested_keys(request)
            ):
                raise PreventUpdate
            data = collect(_pfx, loaded, ids, values, pool, rows)
            errors = logic.validate(data)
            if errors:
                return (
                    [dbc.Alert(e, color="danger") for e in errors],
                    no_update,
                    no_update,
                    no_update,
                )
            if ctx.triggered_id in (
                _fid(_pfx, "download-button"),
                STORE_SAVE_REQUEST,
            ):
                if _save:
                    message = save_agent_model_current(data)
                    if message.color == "success":
                        # ADR 0049: saved — the surface is clean again and the
                        # consumed request is acknowledged
                        return (
                            message,
                            no_update,
                            unsaved.mark_clean(dirty, dirty_key),
                            unsaved.request_done(request, dirty_key),
                        )
                    return message, no_update, no_update, no_update
                name = (data.get("scenario") or {}).get("name") or "scenario"
                return (
                    no_update,
                    dcc.send_string(logic.dump_yaml(data), f"{name}.yaml"),
                    no_update,
                    no_update,
                )
            return (
                dbc.Alert("Valid scenario", color="success", duration=4000),
                no_update,
                no_update,
                no_update,
            )

        @app.callback(
            Output(_fid(prefix, "store-loaded"), "data", allow_duplicate=True),
            Output(_fid(prefix, "store-baseline"), "data", allow_duplicate=True),
            Output(_fid(prefix, "messages"), "children", allow_duplicate=True),
            Input(_fid(prefix, "derive"), "n_clicks"),
            prevent_initial_call=True,
        )
        def derive(_, _save=save_agent_model):
            data, messages = derive_current()
            if _save and isinstance(data, dict):
                register_agent_model_current(data)
            return data, data, messages

        if save_to_scenario:

            @app.callback(
                Output(_fid(prefix, "messages"), "children", allow_duplicate=True),
                Output(STORE_DIRTY, "data", allow_duplicate=True),
                Output(STORE_SAVE_REQUEST, "data", allow_duplicate=True),
                Input(_fid(prefix, "save"), "n_clicks"),
                # ADR 0049: the popup's "Save" requests this flow when the
                # standalone page's "Save to scenario" surface is the dirty one
                Input(STORE_SAVE_REQUEST, "data"),
                State({"type": _FIELD, "path": ALL, "pfx": prefix}, "value"),
                State({"type": _FIELD, "path": ALL, "pfx": prefix}, "id"),
                State(_fid(prefix, "order-pool"), "value"),
                State(_fid(prefix, "agents"), "data"),
                State(_fid(prefix, "store-loaded"), "data"),
                State(STORE_DIRTY, "data"),
                prevent_initial_call=True,
            )
            def save(_, request, values, ids, pool, rows, loaded, dirty, _pfx=prefix):
                dirty_key = _fid(_pfx, "save")
                # ADR 0049: idle on a renderer page-mount (no click, no
                # popup request)
                if unsaved.is_mount_fire(_, request):
                    raise PreventUpdate
                if ctx.triggered_id == STORE_SAVE_REQUEST and (
                    dirty_key not in unsaved.requested_keys(request)
                ):
                    raise PreventUpdate
                message = save_current(collect(_pfx, loaded, ids, values, pool, rows))
                if message.color == "success":
                    # ADR 0049: saved — the surface is clean again, the
                    # consumed request is acknowledged (a download via the
                    # toolbar "Save" does not clean this surface: it writes
                    # no file of the app)
                    return (
                        message,
                        unsaved.mark_clean(dirty, dirty_key),
                        unsaved.request_done(request, dirty_key),
                    )
                return message, no_update, no_update

        if save_to_scenario or save_agent_model:
            # ADR 0049: this mount owns files, so it is a guard surface. The
            # adaption-panel mounts (neither flag) are not — their fields are
            # watched by their column's "Save scenario" watchdog (T-0244).
            _dirty_key = (
                _fid(prefix, "save")
                if save_to_scenario
                else _fid(prefix, "download-button")
            )

            @app.callback(
                Output(STORE_DIRTY, "data", allow_duplicate=True),
                # "Derive from current model" produces new unsaved content;
                # the field edits, the pool choice and the agents table are
                # the editable state of the surface. A file upload is NOT
                # watched: it shows fresh on-disk content, not an edit.
                Input({"type": _FIELD, "path": ALL, "pfx": prefix}, "value"),
                Input(_fid(prefix, "order-pool"), "value"),
                Input(_fid(prefix, "agents"), "data"),
                Input(_fid(prefix, "derive"), "n_clicks"),
                State(STORE_DIRTY, "data"),
                prevent_initial_call=True,
            )
            def mark_editor_dirty(_, __, ___, ____, dirty, _key=_dirty_key):
                """Mark the editor surface dirty on a real user interaction.

                A renderer page-mount (all inputs appear at once) is no user
                edit — ``unsaved.single_trigger`` keeps the watch idle.
                """
                if not unsaved.single_trigger():
                    raise PreventUpdate
                return unsaved.mark_dirty(dirty, _key)


# ── Agent model editor (Control tab) ──────────────────────────────────────────


# ── Derive / save of the current StateModel (shared) ──────────────────────────


def derive_current() -> tuple:
    """Derive the default scenario from the current StateModel (ADR 0026 rule 2).

    Returns:
        ``(scenario data or no_update, messages)``.
    """
    ref = current_state_model.get_current_ref()
    state_model = current_state_model.get_current(ref)
    if state_model is None:
        return no_update, dbc.Alert(
            "No current model: run a pipeline or load a StateModel first.",
            color="warning",
        )
    info = current_state_model.describe(ref)
    name = info.source_path.stem if info.source_path else _scenario_name(info.label)
    try:
        data, warnings = logic.derive_from_state_model(
            state_model, name, info.source_path
        )
    except (ScenarioConfigError, ValueError) as error:
        return no_update, dbc.Alert(str(error), color="danger")
    messages = [
        dbc.Alert(f"Derived from current model {info.label}", color="info"),
        *[dbc.Alert(warning, color="warning") for warning in warnings],
    ]
    return data, messages


def register_agent_model_current(
    data: dict, source_path: Optional[Path] = None
) -> None:
    """Make the agents section of *data* the current Agent Model.

    Args:
        data: Scenario data; its ``agents`` section is registered.
        source_path: The written agent model file, if saved.
    """
    info = current_state_model.describe(current_state_model.get_current_ref())
    if info is not None and info.source_path is not None:
        static = logic.static_state_model_file(info.source_path)
        label = static.stem if static else _scenario_name(info.label)
    else:
        label = "current model"
    current_agent_model.set_current(
        data.get("agents"), label=label, source_path=source_path
    )


def save_agent_model_current(data: dict):
    """Save the agents section next to the Static State Model (T-0146 A).

    Args:
        data: Scenario data; its ``agents`` section is written to
            ``models/agents/<name>_agents_v2.yaml`` and registered as
            the current Agent Model.

    Returns:
        A message naming the written agent model file.
    """
    try:
        target = logic.save_agent_model_of_current(data.get("agents"))
    except (ScenarioConfigError, ValueError, OSError) as error:
        return dbc.Alert(str(error), color="danger")
    label = target.stem.removesuffix("_agents_v2") or target.stem
    current_agent_model.set_current(data.get("agents"), label=label, source_path=target)
    return dbc.Alert(f"Saved agent model {target}", color="success")


def save_current(data: dict):
    """Save the scenario YAML (ADR 0035: ``models/scenarios/<name>.yaml``).

    Returns:
        A message naming the scenario file and — when written — the agent
        model file next to the static model.
    """
    info = current_state_model.describe(current_state_model.get_current_ref())
    source_path = info.source_path if info else None
    try:
        target = logic.save_scenario(data, source_path)
    except ScenarioConfigError as error:
        return dbc.Alert(str(error), color="danger")
    static_file = logic.static_state_model_file(source_path)
    if static_file is not None and "agents" in (data or {}):
        agents_target = (
            static_file.parent.parent / "agents" / f"{static_file.stem}_agents_v2.yaml"
        )
        return dbc.Alert(f"Saved {target} and {agents_target}", color="success")
    return dbc.Alert(f"Saved {target}", color="success")


def _scenario_name(label: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in label).strip("_") or "scenario"
