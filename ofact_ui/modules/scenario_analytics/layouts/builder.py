# This file was developed with AI assistance.
"""
Layout Builder — builds the complete Dash page structure.

Reads dashboard_config.yaml and assembles all components, sections,
modals, and stores. No callback logic lives here — just layout.

Key design decisions:
- Scenario column containers are created empty at startup (IDs in the DOM)
- Column children are built on demand by the mode-layout callback
- Colors come entirely from the state store — nothing is hardcoded here
"""

import copy
import dash_bootstrap_components as dbc
from dash import dcc, html
from typing import Dict, List, Optional, Tuple
from ..components import ComponentFactory
from ..utils.colors import MAX_SCENARIOS, build_initial_scenario_state
from ..utils.templates import (
    TEMPLATE,
    PAIRED_STEPS,
    step_numbers,
    MODE_ACCENT,
    MODE_ICON,
    MODE_LABEL,
    BASE_MODEL_FIELDS,
    area_prefixes,
    area_shown,
    arrange_areas,
    config_fields,
    element_visible,
)
from ofact_ui.styles import BG_PLOT, BORDER
from ofact_ui.modules.factory_visualization.layout import (
    create_layout as fv_create_layout,
)
from ofact_ui.modules.shared.info_icon import info_icon
from ofact_ui.modules.scenario_analytics.utils.parameter_info import PARAMETER_INFO
from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
    STOP_CRITERIA_WITH_ORDERS,
    STOP_CRITERIA_WITH_TIME,
    STOP_CRITERION_TIME,
)

# In-view twin of the sidebar SA sub-items: one button per Use Case Template
# of the active project config (ADR 0038 §7), filled by
# scenario_management/callbacks/scenarios.py
SA_USE_CASE_BTN_STYLE = {
    "cursor": "pointer",
    "backgroundColor": BG_PLOT,
    "color": "#495057",
    "border": f"1px solid {BORDER}",
    "borderRadius": "8px",
    "padding": "6px 14px",
    "marginRight": "8px",
    "marginBottom": "6px",
    "fontSize": "13px",
    "fontWeight": "500",
    "transition": "background 0.15s, border-color 0.15s",
}
SA_USE_CASE_CARD_STYLE = {
    "display": "flex",
    "alignItems": "center",
    "flexWrap": "wrap",
    "padding": "10px 2px 4px",
}


def use_case_button(use_case: dict) -> html.Button:
    """One in-view button of a Use Case Template (label + Lifecycle Phases).

    Args:
        use_case: The Use Case Template as dict.

    Returns:
        A button with the pattern id ``{"type": "sa-use-case-btn", "index": id}``.
    """
    phases = ", ".join(use_case.get("lifecycle_phases") or [])
    return html.Button(
        [
            use_case["label"],
            html.Small(f"  {phases}", className="text-muted") if phases else None,
        ],
        id={"type": "sa-use-case-btn", "index": use_case["id"]},
        type="button",
        n_clicks=0,
        style=SA_USE_CASE_BTN_STYLE,
    )


# One style per hierarchy level of the Scenario Creation card (graded so
# the levels read as a hierarchy, user 2026-11-19): top-level areas bold
# in normal case, the sub-areas below a grouping area bold in the title
# colour (they clear the small muted parameter-box labels), not upper
# case (user, 2026-11-18).
_TOP_LEVEL_HEADER_CLASSES = "small fw-bold text-body"
_SUB_LEVEL_HEADER_CLASSES = "small fw-bold"

# Colour of the sub-area headers: black like the top-level areas
# (user, 2026-12-01: "Headers sollten auch alle schwarz sein")
_SUB_AREA_HEADER_COLOR = "#212529"

# Icon per section prefix letter: "A. Base Models", "B. State Model
# Adaption", its sub-areas "B.1 …" to "B.3 …", the Agents Model Adaption
# "C." and the Simulation Configuration "D.".
_SECTION_ICONS = {
    "A": "fa-cubes",  # Base Models
    "B": "fa-sitemap",  # State Model Adaption
    "B.1": "fa-cart-shopping",  # Sales Area
    "B.2": "fa-screwdriver-wrench",  # Resource Area
    "B.3": "fa-cogs",  # Process Area
    "C": "fa-user-gear",  # Agents Model Adaption
    "D": "fa-gears",  # Simulation Configuration
}

# Every parameter of the Scenario Creation card sits in one of these
# bordered boxes (fields and panels alike — the uniform layout).
_PARAMETER_BOX_CLASSES = "border rounded p-2"


def _session_store(store_id: str, data=None) -> dcc.Store:
    """A module store that survives page navigation (user, 2026-11-19).

    ``dcc.Store`` defaults to memory, which dies with the page layout on
    every navigation (index.py swaps ``page-content.children``);
    ``sessionStorage`` keeps the data until the browser tab closes, so
    switching between Scenario Analytics and Model Generation and back
    restores the state instead of wiping it.
    """
    return dcc.Store(id=store_id, data=data, storage_type="session")


def _order_notifications_area(pfx: str) -> html.Div:
    """The Order Notifications File block inside the Order Pool Source box.

    Renders only for the order source ``existing`` — files.py toggles the
    wrapper style. The block rides inside the Order Pool Source box, so
    the Sales Area keeps one box per parameter (user, 2026-11-18); this
    is its only mount, the ``order-notification-file`` column itself
    stays empty (a placement marker).

    Args:
        pfx: Scenario prefix (e.g. ``"sa-s1"``).

    Returns:
        The block with the ``{pfx}-order-notifications-area`` id.
    """
    return html.Div(
        [
            html.Label(
                "Order Notifications File",
                className="form-label small fw-semibold mb-1",
            ),
            html.Div(
                id=f"{pfx}-avisierungen-wrapper",
                style={},
                children=dcc.Dropdown(
                    id=f"{pfx}-avisierungen-dropdown",
                    options=[],
                    value=None,
                    placeholder="Select order notifications file...",
                    clearable=False,
                ),
            ),
            html.Div(id=f"upload-{pfx}-avisierungen-status", className="mt-1 small"),
            dbc.Button(
                [html.I(className="fas fa-table me-2"), "View Order Pool Data"],
                id=f"{pfx}-view-order-pool-btn",
                color="outline-info",
                size="sm",
                className="mt-1",
                n_clicks=0,
                disabled=True,
            ),
        ],
        id=f"{pfx}-order-notifications-area",
        style={"display": "none"},
        className="mt-2 pt-2 border-top",
    )


def _reset_orders_area(pfx: str) -> html.Div:
    """The reset orders toggle inside the Order Pool Source box.

    Renders only for the order sources ``existing`` and ``state_model``
    — files.py toggles the wrapper style. Historically completed Orders
    (``delivery_date_actual`` set, executed ProcessExecutions) would be
    skipped by the Order Pool Agent; checking the toggle rolls them back to
    a fresh start in the column model — a model change saved with the
    scenario's model variant (T-0289).

    Args:
        pfx: Scenario prefix (e.g. ``"sa-s1"``).

    Returns:
        The block with the ``{pfx}-reset-orders-area`` id.
    """
    return html.Div(
        [
            html.Div(
                [
                    dcc.Checklist(
                        id=f"{pfx}-reset-orders",
                        options=[{"label": "Reset orders", "value": "reset"}],
                        value=[],
                        className="small",
                        inputClassName="me-1",
                        labelClassName="form-check-label",
                    ),
                    info_icon(
                        f"{pfx}-reset-orders-info", PARAMETER_INFO["reset-orders"]
                    ),
                ],
                className="d-flex align-items-center",
            ),
            # outcome of the reset on the column model (T-0289)
            html.Div(id=f"{pfx}-reset-orders-msg", className="small text-muted"),
        ],
        id=f"{pfx}-reset-orders-area",
        style={"display": "none"},
        className="mt-2 pt-2 border-top",
    )


CRITERION_FIELDS = ("time-limit", "time-limit-unit", "order-amount")
"""Fields shown per stopping criterion (the boxes after the criterion)."""


def criterion_field_class(field: str, criterion: Optional[str]) -> str:
    """CSS class of a criterion field box: hidden unless the criterion uses it.

    Hidden boxes leave no gap; the visible ones follow the criterion in order.

    Args:
        field: One of :data:`CRITERION_FIELDS`.
        criterion: The selected stopping criterion.

    Returns:
        ``"d-none"`` for a hidden box, ``""`` otherwise.
    """
    used = (
        STOP_CRITERIA_WITH_ORDERS
        if field == "order-amount"
        else STOP_CRITERIA_WITH_TIME
    )
    return "" if criterion in used else "d-none"


def with_info(col, pfx: str, element: str):
    """Put the info icon of *element* at the top right of its parameter box.

    Every parameter of the Scenario Creation card explains itself in a short
    tooltip instead of a text block (user, 2026-12-01); elements without a
    text stay as they are.

    Args:
        col: The ``dbc.Col`` holding the parameter box.
        pfx: Scenario prefix (e.g. ``"sa-s1"``).
        element: Field or panel id (e.g. ``"stop-criterion"``).

    Returns:
        The column, its content wrapped with the icon.
    """
    text = PARAMETER_INFO.get(element)
    if not text or not pfx:
        return col
    col.children = html.Div(
        [
            col.children,
            html.Div(
                info_icon(f"{pfx}-info-{element}", text),
                style={"position": "absolute", "top": "6px", "right": "10px"},
            ),
        ],
        style={"position": "relative"},
    )
    return col


def _icon_title(title: str) -> list:
    """Children of a section title: its prefix icon in front of the text."""
    prefix = str(title).strip().split(" ")[0].rstrip(".")
    icon = _SECTION_ICONS.get(prefix)
    if not icon:
        return [str(title)]
    return [html.I(className=f"fas {icon} me-2"), str(title)]


def _section_header(title: str, idx: int, top_level: bool = False) -> html.Div:
    """One overline section header of the Scenario Creation card.

    Headers of one hierarchy level share their formatting: top-level areas
    (``A. Base Models`` … ``D. Simulation Configuration``) are bold and in
    normal case, the sub-areas below a grouping area carry their graded
    style (see ``_sub_area_details``). Every title carries its section
    prefix icon.

    Args:
        title: Section title (e.g. ``"B.1 Sales Area"``).
        idx: Zero-based section index; the first header carries no border.
        top_level: True renders the unified top-level style.

    Returns:
        The title row separating the sections.
    """
    classes = _TOP_LEVEL_HEADER_CLASSES if top_level else _SUB_LEVEL_HEADER_CLASSES
    return html.Div(
        html.Span(_icon_title(title), className=classes),
        style={
            "borderTop": "1px solid #e9ecef" if idx else "none",
            "marginTop": "12px" if idx else "0",
            "paddingTop": "8px" if idx else "0",
            "marginBottom": "4px" if top_level else "2px",
        },
    )


def _sub_area_details(
    title: str,
    idx: int,
    children: List,
    sub_id: Optional[str] = None,
    shown: bool = True,
) -> html.Details:
    """One collapsible sub-area (``B.1 Sales Area``) of the card.

    Native ``<details>/<summary>`` — the same behaviour as the adaption
    areas of the Scenario Configurator (user, 2026-11-19): collapsed at
    first, toggled by the browser, no callback. The graded header rides
    inside the summary: bold, in the title colour, with its prefix icon.

    Args:
        title: Sub-area title (e.g. ``"B.1 Sales Area"``).
        idx: Zero-based section index; the first summary carries no border.
        children: The blocks of the sub-area (its fields row).
        sub_id: Optional component id of the wrapper (config_apply toggles
            its style).
        shown: False hides the whole sub-area; hidden elements still ride
            in the DOM inside the closed ``<details>``.

    Returns:
        The collapsible sub-area wrapper.
    """
    wrapper_kwargs: Dict[str, object] = {"style": {} if shown else {"display": "none"}}
    if sub_id is not None:
        # Dash rejects id=None, so the id rides only when it is set
        wrapper_kwargs["id"] = sub_id
    return html.Details(
        [
            html.Summary(
                html.Span(_icon_title(title), className=_SUB_LEVEL_HEADER_CLASSES),
                style={
                    "color": _SUB_AREA_HEADER_COLOR,
                    "cursor": "pointer",
                    "borderTop": "1px solid #e9ecef" if idx else "none",
                    "marginTop": "12px" if idx else "0",
                    "paddingTop": "8px" if idx else "0",
                },
            ),
            *children,
        ],
        **wrapper_kwargs,
    )


# Fields of the Scenario Creation card grouped into its sections, with the
# section letters mirroring the ``use_case_catalog`` areas. ``fields`` is
# None for a pure grouping header; it renders as soon as one of its
# sections below shows visible fields. The order inside a section follows
# the config order. (Legacy fallback for columns without a Use Case
# Template layout — the template path builds the same structure from the
# catalog.)
CONFIG_SECTIONS: list[tuple[str, tuple[str, ...] | None, str | None]] = [
    ("A. Base Models", ("factory-file", "agents-file"), None),
    ("B. State Model Adaption", None, None),
    (
        "B.1 Sales Area",
        ("order-source", "order-notification-file"),
        "B. State Model Adaption",
    ),
    (
        "B.2 Resource Area",
        ("availability-plan",),
        "B. State Model Adaption",
    ),
    (
        "D. Simulation Configuration",
        (
            "start-datetime",
            "stop-criterion",
            "time-limit",
            "time-limit-unit",
            "order-amount",
        ),
        None,
    ),
]


def scenario_pills_row_style(shown: bool) -> dict:
    """Style of the scenario pills row: its frame only while a pill shows.

    Args:
        shown: At least one scenario pill is visible.

    Returns:
        The framed style, or hidden.
    """
    if not shown:
        return {"display": "none"}
    return {
        "backgroundColor": BG_PLOT,
        "borderRadius": "8px",
        "border": "1px solid #e9ecef",
    }


def slot_header_controls(slot_num: int, shown: bool = True) -> html.Div:
    """The header of one slot in one row: label, scenario dropdown, Rename, Duplicate, Delete.

    The dropdown lists the open columns and the saved scenarios / models
    (``scenario_management.slot_header.slot_options``). "Duplicate" opens the
    name field of the copy, "+ New scenario" in the dropdown the name field of
    a new scenario — two separate fields, so "Create" never mixes them up
    (ADR 0052). "Delete" removes the shown column after a confirm dialog.

    Args:
        slot_num: 1 or 2.
        shown: Render visible (hidden only in tests of the bare fragment).

    Returns:
        The header with ids ``sa-slot<n>-scenario``, ``-rename-btn`` /
        ``-rename-panel`` / ``-rename-name`` / ``-rename-create``, ``-duplicate-btn``,
        ``-remove-confirm`` / ``-remove-btn``, ``-duplicate-panel`` /
        ``-duplicate-name`` / ``-duplicate-create``, ``-new-panel`` /
        ``-new-name`` / ``-new-create`` and ``-slot-msg``.
    """
    sid = f"sa-slot{slot_num}"

    def name_panel(kind: str, placeholder: str, button: str) -> html.Div:
        return html.Div(
            [
                dcc.Input(
                    id=f"{sid}-{kind}-name",
                    type="text",
                    placeholder=placeholder,
                    style={"width": "220px", "fontSize": "13px"},
                ),
                dbc.Button(button, id=f"{sid}-{kind}-create", size="sm", n_clicks=0),
            ],
            id=f"{sid}-{kind}-panel",
            className="mt-1",
            style={"display": "none"},
        )

    return html.Div(
        [
            html.Div(
                [
                    html.Span(
                        [html.I(className="fas fa-columns me-1"), f"SLOT {slot_num}"],
                        style={
                            "fontSize": "10px",
                            "fontWeight": "700",
                            "letterSpacing": "0.8px",
                            "textTransform": "uppercase",
                            "whiteSpace": "nowrap",
                        },
                    ),
                    dcc.Dropdown(
                        id=f"{sid}-scenario",
                        options=[],
                        value=None,
                        clearable=False,
                        placeholder="Select or open a scenario...",
                        style={"flex": "1", "minWidth": "0", "fontSize": "13px"},
                    ),
                    # icons only; the name shows on hover (user, 2026-12-02)
                    dbc.Button(
                        html.I(className="fas fa-pen"),
                        id=f"{sid}-rename-btn",
                        color="secondary",
                        outline=True,
                        size="sm",
                        n_clicks=0,
                    ),
                    dbc.Tooltip("Rename", target=f"{sid}-rename-btn"),
                    dbc.Button(
                        html.I(className="fas fa-clone"),
                        id=f"{sid}-duplicate-btn",
                        color="secondary",
                        outline=True,
                        size="sm",
                        n_clicks=0,
                    ),
                    dbc.Tooltip("Duplicate", target=f"{sid}-duplicate-btn"),
                    dcc.ConfirmDialogProvider(
                        dbc.Button(
                            html.I(className="fas fa-trash-alt"),
                            id=f"{sid}-remove-btn",
                            color="danger",
                            outline=True,
                            size="sm",
                            n_clicks=0,
                        ),
                        id=f"{sid}-remove-confirm",
                        message=(
                            "Delete this scenario column? Its unsaved changes "
                            "and results are lost; saved files stay."
                        ),
                    ),
                    dbc.Tooltip("Delete", target=f"{sid}-remove-btn"),
                ],
                className="d-flex align-items-center gap-2",
            ),
            name_panel("rename", "new name of the scenario", "Rename"),
            name_panel("duplicate", "name of the copy", "Create copy"),
            name_panel("new", "name of the new scenario", "Create"),
            html.Div(id=f"{sid}-slot-msg", className="small text-danger"),
        ],
        id=f"{sid}-slot-header-controls",
        style={} if shown else {"display": "none"},
    )


def _save_before_run(pfx: str, mode: str | None, components: list) -> list:
    """ "Save scenario" and its message line before "Start Simulation" (T-0280).

    A simulation column saves its changes first: the start stays disabled
    while the column has unsaved changes (``simulation.py``). The message
    line of save and run (``<pfx>-sc-messages``) sits above both buttons.
    The load modes and shared mounts have nothing to save here.

    Args:
        pfx: Scenario prefix (e.g. ``"sa-s1"``); empty on shared mounts.
        mode: Scenario Type of the column; None counts as simulation.
        components: The rendered components of the card (the run button).

    Returns:
        The card's children before the status and progress placeholders.
    """
    from ofact_ui.modules.scenario_configurator import save_scenario_button

    if not pfx:
        return list(components)
    # the load modes keep hidden ids: the save and run callbacks address them
    simulation = (mode or "simulation") == "simulation"
    hidden = {} if simulation else {"display": "none"}
    # "Save scenario" looks like "Start Simulation": same size and width,
    # an arrow between them shows the order (user, 2026-12-01)
    save = save_scenario_button(prefix=pfx)
    save.children = [html.I(className="fas fa-floppy-disk me-2"), "Save scenario"]
    save.size = "lg"
    save.className = "w-100"
    # the column's model changes on hover (T-0287), filled by a callback
    changes_info = html.Div(
        [
            html.I(
                className="fas fa-circle-info text-secondary",
                id=f"{pfx}-changes-info",
                style={"fontSize": "18px", "cursor": "help"},
            ),
            dbc.Tooltip(
                html.Div("No model changes", id=f"{pfx}-changes-list"),
                target=f"{pfx}-changes-info",
                placement="top",
            ),
        ]
    )
    return [
        html.Div(id=f"{pfx}-sc-messages", className="mb-2"),
        dbc.Row(
            [
                dbc.Col(
                    changes_info,
                    width="auto",
                    className="d-flex align-items-center",
                    style={"height": "48px", **hidden},
                ),
                dbc.Col(save, style=hidden),
                dbc.Col(
                    html.I(className="fas fa-arrow-right fa-lg text-secondary"),
                    width="auto",
                    className="d-flex align-items-center",
                    style={"height": "48px", **hidden},
                ),
                dbc.Col(list(components)),
            ],
            className="g-2 align-items-start",
        ),
    ]


def _scenario_pick_row(mode: str | None) -> html.Div:
    """Scenario picker, message line and "Save scenario" of a shared mount.

    A scenario column has no such row: the slot header opens, copies and
    deletes its scenarios (ADR 0052) and "Save scenario" rides before
    "Start Simulation" (T-0280). The shared mount (no column prefix) keeps
    picker and save button in one row.

    Args:
        mode: Scenario Type; None counts as simulation. The load modes have
            nothing to save, their row stays hidden.

    Returns:
        The row with the ids ``sa-scenario-pick``, ``sc-messages`` and the
        save button of the plain ``sc-*`` mount.
    """
    from ofact_ui.modules.scenario_configurator import save_scenario_button

    simulation = (mode or "simulation") == "simulation"
    return dbc.Row(
        [
            dbc.Col(
                html.Label(
                    [
                        html.I(className="fas fa-file-import me-2 text-secondary"),
                        "Scenario",
                    ],
                    className="form-label small fw-semibold mb-0",
                ),
                width="auto",
                className="d-flex align-items-center",
            ),
            dbc.Col(
                [
                    dcc.Dropdown(
                        id="sa-scenario-pick",
                        options=[],
                        value=None,
                        clearable=True,
                        placeholder="Start empty — or select a saved scenario...",
                    ),
                    html.Div(id="sc-messages"),
                ],
                className="flex-grow-1",
            ),
            dbc.Col(
                save_scenario_button(prefix=""),
                width="auto",
                className="d-flex align-items-center",
            ),
        ],
        id="sa-save-scenario",
        className="g-2",
        style={} if simulation else {"display": "none"},
    )


class LayoutBuilder:
    def __init__(
        self,
        config: Dict,
        project_functions: Dict,
        standalone: bool = True,
    ):
        self.config = config
        self.project_functions = project_functions
        self.standalone = standalone

    @property
    def _scenario_prefixes(self) -> List[str]:
        """
        Generates sa-s1 through sa-s15 (or whatever MAX_SCENARIOS is).
        Must exactly match factory.py's _scenario_prefixes — both use this
        same logic so they're always in sync.
        """
        return [f"sa-s{i}" for i in range(1, MAX_SCENARIOS + 1)]

    # ── MAIN BUILD ────────────────────────────────────────────────────────────

    def build(self) -> dbc.Container:
        from ofact_ui.modules import factotum

        # One shared physical-model popup hosts the React
        # factory_visualization fragment (see _create_physical_model_modal);
        # every launcher button (combined and SA standalone) opens it.
        physical_modal = [self._create_physical_model_modal()]

        return dbc.Container(
            [
                dcc.Location(id="sa-url-location", refresh=False),
                *self._create_stores(),
                _session_store("sa-data-viewer-current-prefix"),
                _session_store("sa-order-pool-viewer-current-prefix"),
                _session_store("sa-settings-state-store"),
                *self._create_dummies(),
                dcc.Interval(
                    id="sa-simulation-poll-interval",
                    interval=3000,
                    n_intervals=0,
                    disabled=False,
                ),
                # live progress of a running simulation in its banner (T-0208)
                dcc.Interval(
                    id="sa-simulation-progress-interval",
                    interval=5000,
                    n_intervals=0,
                    disabled=False,
                ),
                self._create_central_modal(),
                self._create_order_pool_viewer_modal(),
                self._create_data_viewer_modal(),
                self._create_scenario_type_modal(),
                self._create_duplicate_scenario_modal(),
                *physical_modal,
                self._create_header(),
                html.Hr(style={"marginBottom": "0"}),
                self._create_sub_area_card(),
                self._create_scenario_pills_row(),
                self._create_slot_header_row(),
                *self._create_shared_sections(),
                html.Div(id="sa-scenario-empty-hint", className="mb-3"),
                self._create_scenario_layout(),
                # ── Factotum: fixed bottom-right launcher + chat window ─────
                factotum.launcher(),
                factotum.chat_window(),
            ],
            fluid=True,
            className="px-4",
        )

    def _create_sub_area_card(self) -> html.Div:
        """In-view Use Case Template selector — twin of the sidebar sub-items.

        The buttons are filled from the active project config; a click
        preselects the template in the new-scenario dialog and opens it.
        Visible while no scenario exists.
        """
        return html.Div(
            [
                html.Span(
                    "Use Case:",
                    style={
                        "fontSize": "13px",
                        "fontWeight": "600",
                        "color": "#6c757d",
                        "marginRight": "12px",
                    },
                ),
                html.Div(id="sa-use-case-buttons", style={"display": "contents"}),
            ],
            id="sa-sub-area-card",
            style=SA_USE_CASE_CARD_STYLE,
        )

    def _create_duplicate_scenario_modal(self) -> dbc.Modal:
        """The "Duplicate Scenario" dialog of the page header (T-0286).

        Choose any simulation scenario — an open column or a saved file — and
        the name of the copy; the copy opens next to the original.
        """
        return dbc.Modal(
            [
                dbc.ModalHeader(
                    dbc.ModalTitle(
                        [html.I(className="fas fa-clone me-2"), "Duplicate Scenario"]
                    ),
                    close_button=True,
                ),
                dbc.ModalBody(
                    [
                        dbc.Label("Scenario", className="small fw-semibold mb-1"),
                        dcc.Dropdown(
                            id="sa-duplicate-source",
                            options=[],
                            value=None,
                            clearable=False,
                            placeholder="Select a scenario...",
                        ),
                        dbc.Label(
                            "Name of the copy", className="small fw-semibold mt-3 mb-1"
                        ),
                        dbc.Input(id="sa-duplicate-modal-name", type="text", size="sm"),
                        html.Div(
                            id="sa-duplicate-modal-msg",
                            className="small text-danger mt-2",
                        ),
                    ]
                ),
                dbc.ModalFooter(
                    [
                        dbc.Button(
                            [html.I(className="fas fa-times me-1"), "Cancel"],
                            id="sa-duplicate-modal-cancel",
                            color="light",
                            size="sm",
                            n_clicks=0,
                        ),
                        dbc.Button(
                            [html.I(className="fas fa-clone me-1"), "Create copy"],
                            id="sa-duplicate-modal-create",
                            color="success",
                            size="sm",
                            n_clicks=0,
                        ),
                    ]
                ),
            ],
            id="sa-duplicate-scenario-modal",
            is_open=False,
            centered=True,
        )

    def _create_scenario_type_modal(self) -> dbc.Modal:
        """
        Pre-scenario mode picker — shown when '+ Add Scenario' is clicked.

        Two choices:
        - Simulation: configure parameters and run
        - Replay:     select a saved result file

        The chosen mode is written into scenarios-state-store by factory.py.
        """

        def _card(border_color):
            return {
                "border": f"2px solid {border_color}",
                "borderRadius": "8px",
                "cursor": "pointer",
            }

        return dbc.Modal(
            [
                dbc.ModalHeader(
                    dbc.ModalTitle(
                        [
                            html.I(className="fas fa-plus-circle me-2"),
                            "Select Scenario Type",
                        ]
                    ),
                    close_button=True,
                ),
                dbc.ModalBody(
                    [
                        # Use Case Template of the new column (ADR 0038 §5); its
                        # Scenario Types decide which cards below are offered
                        html.Label(
                            "Use Case Template",
                            className="form-label small fw-semibold",
                        ),
                        dcc.Dropdown(
                            id="sa-use-case-select",
                            options=[],
                            value=None,
                            clearable=False,
                            placeholder="Select use case template...",
                        ),
                        html.Div(
                            id="sa-use-case-hint", className="small text-danger mt-1"
                        ),
                        html.P(
                            "How do you want to add this comparison?",
                            className="text-center text-muted small mt-3 mb-4",
                        ),
                        dbc.Row(
                            [
                                # ── Replay ────────────────────────────────────────────────────
                                dbc.Col(
                                    html.Div(
                                        dbc.Card(
                                            [
                                                dbc.CardBody(
                                                    [
                                                        html.Div(
                                                            html.I(
                                                                className="fas fa-history",
                                                                style={
                                                                    "fontSize": "2rem",
                                                                    "color": "#6f42c1",
                                                                },
                                                            ),
                                                            className="text-center mb-2",
                                                        ),
                                                        html.H6(
                                                            "Replay",
                                                            className="text-center fw-bold mb-1",
                                                        ),
                                                        html.P(
                                                            "Replay historical event data or previous simulation runs "
                                                            "to analyze process behavior.",
                                                            className="text-muted text-center mb-3",
                                                            style={"fontSize": "12px"},
                                                        ),
                                                    ],
                                                    className="p-3",
                                                )
                                            ],
                                            className="shadow-sm h-100",
                                            style=_card("#e2d9f3"),
                                        ),
                                        id="sa-mode-replay-btn",
                                        n_clicks=0,
                                        style={"cursor": "pointer", "height": "100%"},
                                    ),
                                    md=4,
                                ),
                                # ── Simulation ────────────────────────────────────────────────
                                dbc.Col(
                                    html.Div(
                                        dbc.Card(
                                            [
                                                dbc.CardBody(
                                                    [
                                                        html.Div(
                                                            html.I(
                                                                className="fas fa-rocket",
                                                                style={
                                                                    "fontSize": "2rem",
                                                                    "color": "#0d6efd",
                                                                },
                                                            ),
                                                            className="text-center mb-2",
                                                        ),
                                                        html.H6(
                                                            "Simulation",
                                                            className="text-center fw-bold mb-1",
                                                        ),
                                                        html.P(
                                                            "Explore possible future behavior under different scenarios.",
                                                            className="text-muted text-center mb-3",
                                                            style={"fontSize": "12px"},
                                                        ),
                                                    ],
                                                    className="p-3",
                                                )
                                            ],
                                            className="shadow-sm h-100",
                                            style=_card("#cfe2ff"),
                                        ),
                                        id="sa-mode-simulation-btn",
                                        n_clicks=0,
                                        style={"cursor": "pointer", "height": "100%"},
                                    ),
                                    md=4,
                                ),
                                # ── Plan Validation ───────────────────────────────────────────
                                dbc.Col(
                                    html.Div(
                                        dbc.Card(
                                            [
                                                dbc.CardBody(
                                                    [
                                                        html.Div(
                                                            html.I(
                                                                className="fas fa-clipboard-check",
                                                                style={
                                                                    "fontSize": "2rem",
                                                                    "color": "#198754",
                                                                },
                                                            ),
                                                            className="text-center mb-2",
                                                        ),
                                                        html.H6(
                                                            "Plan Validation",
                                                            className="text-center fw-bold mb-1",
                                                        ),
                                                        html.P(
                                                            "Compare planned behavior with actual outcomes to identify deviations.",
                                                            className="text-muted text-center mb-3",
                                                            style={"fontSize": "12px"},
                                                        ),
                                                    ],
                                                    className="p-3",
                                                )
                                            ],
                                            className="shadow-sm h-100",
                                            style=_card("#d1e7dd"),
                                        ),
                                        id="sa-mode-plan-validation-btn",
                                        n_clicks=0,
                                        style={"cursor": "pointer", "height": "100%"},
                                    ),
                                    md=4,
                                ),
                            ],
                            className="g-3",
                        ),
                    ]
                ),
                dbc.ModalFooter(
                    dbc.Button(
                        [html.I(className="fas fa-times me-1"), "Cancel"],
                        id="sa-scenario-type-modal-cancel",
                        color="light",
                        size="sm",
                        n_clicks=0,
                    )
                ),
            ],
            id="sa-scenario-type-modal",
            size="xl",
            is_open=False,
            centered=True,
            backdrop="static",
        )

    def _build_scenario_column(
        self,
        prefix: str,
        sections: List[Dict],
        mode: str | None = None,
        layout: Dict[str, List[str]] | None = None,
    ) -> List:
        """
        Build one scenario column from the step template.

        Order comes from templates.TEMPLATE, card content from
        dashboard_config.yaml. Every step is rendered exactly once and wrapped
        in a div. When *mode* is given the summary line, step visibility and
        config-field visibility are baked in at build time — no mode callback
        needed. When *mode* is None every step is visible (legacy behaviour).
        *layout* is the ``scenario_creation`` of the column's Use Case
        Template, copied when the column was created (ADR 0038 §5).
        """
        by_id = {s["id"]: s for s in sections}

        # One summary line under the slot header (ADR 0052 §6, T-0285): mode,
        # name and saved state (filled by a callback), the result figures of
        # the last run on the right
        accent = MODE_ACCENT.get(mode or "", "#6c757d")
        start = (
            [
                html.I(className=f"{MODE_ICON[mode]} me-1", style={"color": accent}),
                html.Strong(MODE_LABEL[mode], style={"color": accent}),
            ]
            if mode
            else []
        )
        children: List = [
            # the copy request of this column (pattern id: only this column's
            # copy callback fires, T-0286)
            dcc.Store(id={"type": "sa-dup-request", "index": prefix}),
            html.Div(
                [
                    html.Div(
                        start,
                        id=f"{prefix}-summary",
                        className="d-flex align-items-center gap-2",
                    ),
                    html.Div(
                        id=f"{prefix}-scenario-intro",
                        style={"display": "none"},
                        className="ms-auto",
                    ),
                ],
                id=f"{prefix}-summary-line",
                className="d-flex align-items-center flex-wrap gap-2 small mb-2 px-2 py-1",
                style={
                    "borderLeft": f"3px solid {accent}",
                    "backgroundColor": "rgba(0,0,0,0.02)",
                },
            ),
        ]

        rendered = set()
        for step in TEMPLATE:
            sid = step.section_id
            if sid in rendered or sid not in by_id:
                continue

            pair = next((p for p in PAIRED_STEPS if sid in p), None)
            if pair and all(m in by_id for m in pair):
                children.append(
                    dbc.Row(
                        [
                            dbc.Col(
                                self._step_wrapper(prefix, m, by_id, mode, layout),
                                md=6,
                            )
                            for m in pair
                        ],
                        className="g-2 mb-0",
                    )
                )
                rendered.update(pair)
            else:
                children.append(self._step_wrapper(prefix, sid, by_id, mode, layout))
                rendered.add(sid)

        # Sections the template does not mention — appended, always visible
        for s in sections:
            if s["id"] not in rendered:
                children.append(self._step_wrapper(prefix, s["id"], by_id))
                rendered.add(s["id"])

        # The launcher rides in the Results & Analysis card, so it shows
        # exactly when that hidden-until-run section shows (user, 2026-11-24)
        children.append(self._create_running_banner(prefix))
        children.append(self._create_waiting_banner(prefix))
        return children

    def _step_wrapper(
        self,
        prefix: str,
        section_id: str,
        by_id: Dict[str, Dict],
        mode: str | None = None,
        layout: Dict[str, List[str]] | None = None,
    ) -> html.Div:
        """Wrap one step's card so the mode callback can toggle it."""
        wrapper_style: Dict | None = None
        title_override: str | None = None
        visible_fields: Tuple[str, ...] | None = None

        if mode:
            step = next((s for s in TEMPLATE if s.section_id == section_id), None)
            if step:
                if not step.visible_in(mode):
                    wrapper_style = {"display": "none"}
                # a step without own title keeps the YAML title, numbered
                t = step.title(mode, by_id[section_id].get("title", ""))
                if t:
                    n = step_numbers(mode).get(section_id)
                    title_override = f"{n}. {t}" if n else t
                if section_id == "config":
                    visible_fields = config_fields(mode)

        return html.Div(
            self._create_section(
                self._prefix_section(by_id[section_id], prefix),
                title_override=title_override,
                visible_fields=visible_fields,
                mode=mode,
                layout=layout,
            ),
            id=f"{prefix}-step-{section_id}",
            style=wrapper_style or {},
        )

    def _create_running_banner(self, prefix: str) -> html.Div:
        return html.Div(
            id=f"{prefix}-running-banner",
            style={"display": "none"},
            children=[
                dbc.Alert(
                    [
                        dbc.Spinner(
                            size="sm", color="light", spinner_class_name="me-2"
                        ),
                        html.Strong("🔄 Simulation Running... "),
                        html.Span(
                            id=f"{prefix}-running-time",
                            children="",
                            className="small ms-1",
                        ),
                    ],
                    color="primary",
                    className="py-2 px-3 mb-2 d-flex align-items-center",
                    style={"borderLeft": "4px solid #0d6efd", "fontSize": "13px"},
                )
            ],
        )

    def _create_waiting_banner(self, prefix: str) -> html.Div:
        return html.Div(
            id=f"{prefix}-waiting-banner",
            style={"display": "none"},
            children=[
                dbc.Alert(
                    [
                        html.I(className="fas fa-clock me-2"),
                        html.Strong("⏳ Queued — "),
                        html.Span(
                            id=f"{prefix}-waiting-msg",
                            children="Waiting for prior simulation to complete...",
                            className="small ms-1",
                        ),
                    ],
                    color="warning",
                    className="py-2 px-3 mb-2 d-flex align-items-center",
                    style={"borderLeft": "4px solid #ffc107", "fontSize": "13px"},
                )
            ],
        )

    def _create_physical_model_launcher(self, prefix: str) -> List:
        """
        Launcher button for one scenario's 3D/2D factory view.

        Returns only the button wrap — the button opens the ONE
        shared ``sa-physical-model-modal`` at the page root (see
        ``_create_physical_model_modal``), whose body hosts the React
        factory_visualization microfrontend (single instance per route,
        ADR 0003; shared popup in both apps since ADR 0016).

        Mounted inside the Results & Analysis card (Block 3, user
        2026-11-24): the wrap appears exactly when that card appears —
        the section stays hidden until a run completed
        (``show_condition``). ``order-last`` keeps it below the
        template-ordered KPI and chart cards of the flex body. Only the
        button is wrapped in a toggleable div — a Modal inside a
        display:none ancestor would never render; the Use Case Template
        ``process_visualization`` flag can still hide it (config_apply).
        """
        wrapper = html.Div(
            [
                dbc.Button(
                    [html.I(className="fas fa-industry me-2"), "Process Visualization"],
                    id=f"{prefix}-open-physical-btn",
                    color="primary",
                    outline=True,
                    size="sm",
                    n_clicks=0,
                    className="mb-2 w-100",
                ),
                # OCEL export of the shown run (ADR 0042)
                dbc.Button(
                    [html.I(className="fas fa-file-export me-2"), "Export OCEL"],
                    id=f"{prefix}-export-ocel-btn",
                    color="secondary",
                    outline=True,
                    size="sm",
                    n_clicks=0,
                    className="mb-1 w-100",
                ),
                html.Div(id=f"{prefix}-export-ocel-status", className="mb-3 small"),
            ],
            id=f"{prefix}-physical-model-wrap",
            className="order-last",
            style={"display": "block"},
        )
        return [wrapper]

    def _create_physical_model_modal(self) -> dbc.Modal:
        """
        The ONE shared physical-model popup (E-003; SA standalone too
        since ADR 0016).

        All scenario launcher buttons open it; the body is the full
        factory_visualization fragment (control bar + React iframe +
        stores, single instance per route, ADR 0003). Opening a launcher
        swaps the title to that scenario and re-sends its resources as a
        fresh ``state:init`` (analytics/callbacks/physical_model.py).

        ``enforceFocus=False`` keeps React-Bootstrap's focus trap from
        swallowing events inside the iframe; dbc 2.0.4 has no
        ``keep_mounted``, so the iframe (re)mounts on every open and the
        bridge's ready-flag re-send covers that first-open race.
        """
        return dbc.Modal(
            [
                dbc.ModalHeader(
                    dbc.ModalTitle(
                        [
                            html.I(className="fas fa-industry me-2"),
                            html.Span(
                                "Process Visualization", id="sa-physical-model-title"
                            ),
                        ]
                    )
                ),
                dbc.ModalBody(fv_create_layout()),
                dbc.ModalFooter(
                    dbc.Button(
                        [html.I(className="fas fa-times me-1"), "Close"],
                        id="sa-physical-model-close",
                        color="secondary",
                        size="sm",
                        n_clicks=0,
                    )
                ),
            ],
            id="sa-physical-model-modal",
            size="xl",
            is_open=False,
            scrollable=True,
            enforceFocus=False,
        )

    # ── STORES ────────────────────────────────────────────────────────────────

    def _create_stores(self) -> List[dcc.Store]:
        """
        Create all dcc.Store components for client-side data storage.

        Shared stores have one instance for the whole app.
        Per-scenario stores have one instance per scenario (s1–s15).

        All of them are sessionStorage (see ``_session_store``): their
        data survives navigating to another page and back.
        """
        stores = []
        stores_cfg = self.config.get("stores") or {}

        # ── Queue management stores ──────────────────────────────────────────
        stores.append(_session_store("sa-simulation-queue-store", []))
        stores.append(_session_store("sa-globally-running-store"))

        # Old flat-list format (backward compatibility)
        if isinstance(stores_cfg, list):
            for s in stores_cfg:
                data = (
                    build_initial_scenario_state(self.config)
                    if s["id"] == "scenarios-state"
                    else s.get("data")
                )
                stores.append(_session_store(f"sa-{s['id']}-store", data))
            return stores

        # Shared stores (one each)
        for s in stores_cfg.get("shared", []) or []:
            data = (
                build_initial_scenario_state(self.config)
                if s["id"] == "scenarios-state"
                else s.get("data")
            )
            stores.append(_session_store(f"sa-{s['id']}-store", data))
        stores.append(_session_store("sa-scenario-mode-pending-store"))

        # Per-scenario stores (15 copies each)
        for prefix in self._scenario_prefixes:
            for s in stores_cfg.get("per_scenario", []) or []:
                stores.append(
                    _session_store(f"{prefix}-{s['id']}-store", s.get("data"))
                )

        return stores

    # ── DUMMIES ───────────────────────────────────────────────────────────────

    def _create_dummies(self) -> List[html.Div]:
        """
        Invisible clientside-callback targets — one per consumer.

        Sharing a single dummy across features breaks as soon as a second module
        wants to trigger a resize, so every consumer gets its own id.
        """
        return [
            html.Div(id=f"{p}-{name}", style={"display": "none"})
            for p in self._scenario_prefixes
            for name in ("dummy-output", "dummy-resize")
        ]

    # ── HEADER ────────────────────────────────────────────────────────────────

    def _create_header(self) -> html.Div:
        """
        Row 1: [OFacT Logo]  Scenario Analytics  ....  [Config ▾ (placeholder)] [Project ▾]
        Row 2: ..........................................  [Compare All] [+ Add Scenario]  ← RIGHT side

        The Factotum agent launcher lives at the layout root
        (bottom-right), not in the header.
        """
        from ofact_ui.modules.shared.header import create_header
        from ofact_ui.modules.scenario_analytics.config_picker import config_picker

        # ── Row 2: buttons aligned to the RIGHT ────────────────────────────────
        sub_header = html.Div(
            style={
                "display": "flex",
                "justifyContent": "flex-end",
                "alignItems": "center",
                "gap": "8px",
                "marginTop": "6px",
                "marginBottom": "6px",
            },
            children=[
                dbc.Button(
                    [html.I(className="fas fa-th-list me-2"), "Compare All"],
                    id="sa-header-compare-all-btn",
                    color="primary",
                    outline=True,
                    size="sm",
                    n_clicks=0,
                    className="fw-semibold px-3",
                ),
                # copy any simulation scenario next to its original (T-0286)
                dbc.Button(
                    [html.I(className="fas fa-clone me-1"), "Duplicate Scenario"],
                    id="sa-duplicate-scenario-btn",
                    color="secondary",
                    outline=True,
                    size="sm",
                    n_clicks=0,
                    className="fw-semibold px-3",
                ),
                dbc.Button(
                    [html.I(className="fas fa-plus me-1"), "Add Scenario"],
                    id="sa-add-scenario-btn",
                    color="success",
                    outline=True,
                    size="sm",
                    n_clicks=0,
                    className="fw-semibold px-3",
                ),
            ],
        )

        # ── Project picker — dropdown in the header (mirrors data_driven_model_generation) ─
        project_picker = html.Div(
            style={"display": "flex", "flexDirection": "column", "gap": "4px"},
            children=[
                html.Div(
                    id="sa-project-select-group",
                    style={"display": "none"},
                    children=[
                        dcc.Dropdown(
                            id="sa-project-select",
                            options=[],
                            value=None,
                            clearable=False,
                            searchable=True,
                            placeholder="Select project…",
                            style={"fontSize": "13px", "minWidth": "240px"},
                        ),
                    ],
                ),
                html.Div(
                    id="sa-scenario-select-status",
                    className="d-flex align-items-center",
                ),
            ],
        )

        return html.Div(
            [
                # Row 1 — shared header (plain html only, no Bootstrap conflict)
                create_header(
                    title="Scenario Analytics",
                    extra_children=[project_picker, config_picker()],
                    config_placeholder=False,
                    show_logo=False,
                ),
                # Row 2 — buttons on right
                sub_header,
            ]
        )

    # ── SCENARIO PILLS ROW ────────────────────────────────────────────────────

    def _create_scenario_pills_row(self) -> html.Div:
        """
        Scenario pills row.
        NOTE: 'Add Scenario' button moved to _create_header() Row 2.
        Everything else completely unchanged.
        """
        pills = []
        for p in self._scenario_prefixes:
            pill = html.Div(
                [
                    html.Span(
                        [
                            html.I(
                                className="fas fa-circle me-1",
                                style={
                                    "fontSize": "7px",
                                    "verticalAlign": "middle",
                                    "opacity": "0.85",
                                },
                            ),
                            html.Span(id=f"{p}-pill-label", children=""),
                            html.Span(id=f"{p}-pill-status", children=""),
                        ],
                        id=f"{p}-pill-badge",
                        style={
                            "display": "inline-flex",
                            "alignItems": "center",
                            "backgroundColor": "#6c757d",
                            "color": "white",
                            "borderRadius": "6px",
                            "padding": "5px 10px",
                            "fontSize": "12px",
                            "fontWeight": "500",
                        },
                    ),
                ],
                id=f"{p}-scenario-pill",
                style={"display": "none"},
            )
            pills.append(pill)

        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            html.Div(
                                pills,
                                id="sa-scenario-pills-container",
                                style={
                                    "display": "flex",
                                    "flexWrap": "wrap",
                                    "gap": "6px",
                                    "alignItems": "center",
                                },
                            ),
                            className="d-flex align-items-center",
                        ),
                    ],
                    align="center",
                    className="g-2",
                )
            ],
            id="sa-scenario-pills-row",
            className="mb-2 py-2 px-3",
            # hidden until a scenario is open: no empty frame (user, 2026-12-02)
            style=scenario_pills_row_style(False),
        )

    # ── SLOT HEADER ROW ───────────────────────────────────────────────────────

    def _create_slot_header_row(self) -> html.Div:
        """
        Two slot cards that sit directly above the scenario columns (ADR 0052).

        Each slot has its label and the slot header: a dropdown of the open
        columns and the saved scenarios / models plus "+ New scenario",
        "Duplicate" with its name panel and "Delete" behind a confirm dialog.
        The row also holds the requests of the headers and their message line.

        The UI callback fills the dropdowns, colours the card like the shown
        column and shows slot 2 only while it shows a column.
        """

        def _slot_card(slot_num: int, col_id: str, initial_style: dict) -> html.Div:
            """One slot: its header in one row (ADR 0052)."""
            return html.Div(
                slot_header_controls(slot_num),
                id=col_id,
                className="col-12 px-2",
                style=initial_style,
            )

        return html.Div(
            [
                html.Div(
                    [
                        # hidden until the UI callback shows an open scenario:
                        # no placeholder flashes up (user, 2026-12-02)
                        _slot_card(1, "sa-slot1-header", {"display": "none"}),
                        _slot_card(2, "sa-slot2-header", {"display": "none"}),
                    ],
                    className="row g-3",
                ),
                html.Div(id="sa-slot-msg", className="small text-danger"),
                # requests of the slot headers (ADR 0052)
                dcc.Store(id="sa-slot-new-request"),
            ],
            id="sa-slot-headers-row",
            className="mb-2",
        )

    # ── SHARED SECTIONS ───────────────────────────────────────────────────────

    def _create_shared_sections(self) -> List:
        """
        Sections marked 'shared: true' in the config are rendered once,
        full width, above the scenario columns. Useful for global uploads.
        """
        shared = [s for s in self.config.get("sections", []) if s.get("shared", False)]
        return [
            self._create_section(s)
            for s in sorted(shared, key=lambda x: x.get("order", 999))
        ]

    # ── SCENARIO LAYOUT ───────────────────────────────────────────────────────

    def _create_scenario_layout(self) -> html.Div:
        """
        Create all 15 scenario column containers (empty) in the DOM.

        Dash requires container IDs to exist so callbacks can target them.
        Column children — step cards, banners, physical model launcher —
        are built on demand by the mode-layout callback when a scenario
        is created, not here at startup.  This defers the heavy per-column
        work (plotly figures, deepcopy, component factory) until needed.

        At startup only s1 is visible. The rest are display:none.
        The UI callback shows/hides them as scenarios are created/deleted.
        """
        cols = [
            html.Div(
                id=f"{p}-col",
                className="col-12 px-2",
                style={"display": "block"} if i == 0 else {"display": "none"},
            )
            for i, p in enumerate(self._scenario_prefixes)
        ]

        return html.Div(
            cols, className="row g-3", id="sa-scenarios-row", style={"marginTop": "0"}
        )

    # ── CENTRAL MODAL (Compare All) ───────────────────────────────────────────

    def _create_central_modal(self) -> dbc.Modal:
        """
        The Compare All modal — shows one tab per scenario that has run a simulation.
        Tabs start empty and are built dynamically by the callback
        so only scenarios with actual results are shown.
        """
        return dbc.Modal(
            [
                dbc.ModalHeader(
                    dbc.ModalTitle(
                        [
                            html.I(className="fas fa-chart-bar me-2"),
                            "All Scenarios Overview",
                        ]
                    )
                ),
                dbc.ModalBody(
                    dbc.Tabs(id="sa-scenarios-modal-tabs", children=[], active_tab=None)
                ),
                dbc.ModalFooter(
                    dbc.Button(
                        [html.I(className="fas fa-times me-2"), "Close"],
                        id="sa-central-modal-close",
                        color="secondary",
                        size="sm",
                    )
                ),
            ],
            id="sa-central-modal",
            size="xl",
            is_open=False,
        )

    # ── DATA VIEWER MODAL ─────────────────────────────────────────────────────

    def _create_data_viewer_modal(self) -> dbc.Modal:
        """
        Modal for browsing the uploaded schedule data as a table.
        Opened by the 'View Schedule Data' button in the upload card.
        Features: search, sort, filter, CSV export, pagination.
        """
        return dbc.Modal(
            [
                dbc.ModalHeader(
                    dbc.ModalTitle(
                        [
                            html.I(className="fas fa-table me-2"),
                            # Title is updated by callback to show which scenario's data
                            html.Span(
                                id="sa-data-viewer-modal-title",
                                children="Schedule Data",
                            ),
                        ]
                    )
                ),
                dbc.ModalBody(
                    # Table is injected here by callback
                    html.Div(
                        id="sa-data-viewer-table-container",
                        children=html.P("No data loaded.", className="text-muted"),
                    )
                ),
                dbc.ModalFooter(
                    [
                        dcc.Download(
                            id="sa-data-viewer-download"
                        ),  # triggers file download
                        dbc.Button(
                            [html.I(className="fas fa-file-csv me-1"), "Export CSV"],
                            id="sa-data-viewer-export-btn",
                            color="success",
                            outline=True,
                            size="sm",
                            n_clicks=0,
                            className="me-2",
                        ),
                        dbc.Button(
                            [html.I(className="fas fa-times me-1"), "Close"],
                            id="sa-data-viewer-close",
                            color="secondary",
                            size="sm",
                            n_clicks=0,
                        ),
                    ]
                ),
            ],
            id="sa-data-viewer-modal",
            size="xl",
            is_open=False,
            scrollable=True,
        )

    # ── SECTION BUILDER ───────────────────────────────────────────────────────

    def _prefix_section(self, section_config: Dict, prefix: str) -> Dict:
        """
        Deep copy a section config and prefix all IDs with the scenario prefix.

        Example:
          prefix = 'sa-s2', section id = 'upload-schedule'
          → becomes 'sa-s2-upload-schedule'
          → component 'schedule' → 'sa-s2-schedule'
          → KPI 'delivery_reliability' → 'sa-s2-delivery_reliability'
        """
        cfg = copy.deepcopy(section_config)
        cfg["id"] = f"{prefix}-{cfg['id']}"
        for comp in cfg.get("components", []):
            comp["id"] = f"{prefix}-{comp['id']}"
            for kpi in comp.get("kpis") or []:
                kpi["id"] = f"{prefix}-{kpi['id']}"
        return cfg

    def _create_section(
        self,
        section_config: Dict,
        title_override: str | None = None,
        visible_fields: Tuple[str, ...] | None = None,
        mode: str | None = None,
        layout: Dict[str, List[str]] | None = None,
    ) -> dbc.Card:
        """
        Convert a section config dict into a Bootstrap Card.

        Detects the scenario prefix (e.g. 'sa-s1', 'sa-s12') by checking if
        the first parts of the ID are 'sa' followed by a scenario number.

        Special layout handling per section type:
        - config:          3-column row of parameter inputs
        - simulation:      button + status message + progress bar placeholders
        - upload-schedule: upload component + View Data button (disabled until uploaded)
        - upload-orders:   two-column layout for global upload
        - results:         wrapped in hidden div, revealed after simulation
        - everything else: simple vertical stack

        With a Use Case Template *layout* (``scenario_creation``) and *mode*,
        the config card is arranged by the template (ADR 0038 §6).
        """
        section_id = section_config["id"]
        parts = section_id.split("-")

        # Detect scenario prefix like 'sa-s1', 'sa-s2', 'sa-s10', 'sa-s15'
        # (bare legacy 's1' kept for YAML-driven sections without a prefix)
        if (
            parts[0] == "sa"
            and len(parts) > 1
            and parts[1].startswith("s")
            and len(parts[1]) > 1
            and parts[1][1:].isdigit()
        ):
            pfx = f"{parts[0]}-{parts[1]}"
        elif parts[0].startswith("s") and len(parts[0]) > 1 and parts[0][1:].isdigit():
            pfx = parts[0]
        else:
            pfx = ""
        base_id = section_id[len(pfx) + 1 :] if pfx else section_id

        header = dbc.CardHeader(
            [
                html.I(className=f"{section_config['icon']} me-2 text-secondary"),
                html.Strong(
                    title_override
                    or f"{section_config.get('order', '')}. {section_config['title']}",
                    id=f"{section_id}-title",
                ),
            ],
            className="py-2",
        )

        components = [ComponentFactory.create(c) for c in section_config["components"]]

        if base_id == "config" and pfx and layout is not None:
            body = dbc.CardBody(
                [
                    *self._use_case_blocks(
                        pfx,
                        components,
                        section_config["components"],
                        mode or "simulation",
                        layout,
                    ),
                    html.Div(id=f"{pfx}-creation-errors", className="mt-2"),
                ],
                className="py-2",
            )

        elif base_id == "config":
            from ofact_ui.modules.agent_model_adaption import (
                control_panel as _control_panel,
            )
            from .failure_model import failure_panel
            from .process_model import process_panel
            from .resource_duplication import duplication_panel

            # Replay / plan validation only pick a model: the editing panels
            # stay in the DOM (their callbacks need them) but are hidden
            panels_style = (
                None
                if visible_fields is None or "availability-plan" in visible_fields
                else {"display": "none"}
            )
            body = dbc.CardBody(
                [
                    # a column's scenario is chosen in the slot header (ADR 0052)
                    *([] if pfx else [_scenario_pick_row(mode)]),
                    *self._config_section_blocks(
                        pfx, components, section_config["components"], visible_fields
                    ),
                    # Validation messages of the four sections (inline,
                    # below the fields they belong to).
                    html.Div(
                        id=f"{pfx}-creation-errors" if pfx else "sa-creation-errors",
                        className="mt-2",
                    ),
                    # The adaption panels of the State Model Adaption and
                    # Agents Model Adaption areas ride behind the fields —
                    # the "Save scenario" button lives in the card header
                    # (beside the Scenario picker, user, 2026-11-28)
                    html.Div(
                        [
                            # Resource Area: duplicate the selected Factory
                            # Model's resources (moved here from the
                            # Manually page, E-018).
                            duplication_panel(pfx) if pfx else html.Div(),
                            # Resource failures of the same column model
                            # (E-019 T-0155)
                            failure_panel(pfx) if pfx else html.Div(),
                            # Process model of the same column model
                            # (E-019 T-0156)
                            process_panel(pfx) if pfx else html.Div(),
                            # Control editor of the Agents Model Adaption
                            # area (template columns place it as the
                            # "agent-control" panel)
                            _control_panel(pfx) if pfx else html.Div(),
                        ],
                        style=panels_style,
                    ),
                ],
                className="py-2",
            )

        # ── Simulation: button + status/progress placeholders ─────────────────
        elif base_id == "simulation":
            s_id = f"{pfx}-simulation-status" if pfx else "sa-simulation-status"
            p_id = f"{pfx}-simulation-progress" if pfx else "sa-simulation-progress"
            body = dbc.CardBody(
                [
                    *_save_before_run(pfx, mode, components),
                    html.Div(id=s_id, className="mt-3"),
                    html.Div(id=p_id, style={"display": "none"}),
                ],
                className="py-2",
            )

        # ── Shared order upload: two-column layout ────────────────────────────
        elif base_id == "upload-orders":
            body = dbc.CardBody(
                [dbc.Row([dbc.Col(comp, md=6) for comp in components])],
                className="py-2",
            )

        elif base_id == "upload-order-pool" and pfx:
            body = dbc.CardBody(
                [
                    html.Label(
                        [
                            html.I(className="fas fa-boxes me-2 text-warning"),
                            "Order Notification Data",
                        ],
                        className="form-label small fw-semibold",
                    ),
                    html.Div(
                        id=f"{pfx}-avisierungen-wrapper",
                        style={},
                        children=dcc.Dropdown(
                            id=f"{pfx}-avisierungen-dropdown",
                            options=[],
                            value=None,
                            placeholder="Select order notification cata file...",
                            clearable=False,
                        ),
                    ),
                    html.Div(
                        id=f"upload-{pfx}-avisierungen-status",
                        style={"display": "none"},
                    ),
                    html.Div(
                        dbc.Button(
                            [
                                html.I(className="fas fa-table me-2"),
                                "View Order Pool Data",
                            ],
                            id=f"{pfx}-view-order-pool-btn",
                            color="outline-info",
                            size="sm",
                            n_clicks=0,
                            disabled=True,
                            className="mt-2",
                        ),
                        className="mt-1",
                    ),
                ],
                className="py-2",
            )

        elif base_id == "upload-schedule" and pfx:
            body = dbc.CardBody(
                [
                    html.Label(
                        [
                            html.I(className="fas fa-calendar-alt me-2 text-primary"),
                            "Availability Plan",
                        ],
                        className="form-label small fw-semibold",
                    ),
                    html.Div(
                        id=f"{pfx}-schedule-wrapper",
                        style={},
                        children=dcc.Dropdown(
                            id=f"{pfx}-schedule-dropdown",
                            options=[],
                            value=None,
                            placeholder="Select availability plan file...",
                            clearable=False,
                        ),
                    ),
                    html.Div(
                        id=f"upload-{pfx}-schedule-status", style={"display": "none"}
                    ),
                    html.Div(
                        dbc.Button(
                            [
                                html.I(className="fas fa-table me-2"),
                                "View Schedule Data",
                            ],
                            id=f"{pfx}-view-data-btn",
                            color="outline-info",
                            size="sm",
                            n_clicks=0,
                            disabled=True,
                            className="mt-2",
                        ),
                        className="mt-1",
                    ),
                ],
                className="py-2",
            )

        # ── Results: flex stack, so a Use Case Template can order the charts ──
        elif base_id == "results":
            # Scenario columns mount the Process Visualization / OCEL
            # launcher in this card: it shows only when Block 3 shows
            # (user, 2026-11-24)
            launchers = self._create_physical_model_launcher(pfx) if pfx else []
            body = dbc.CardBody(
                [*components, *launchers],
                className="py-2",
                style={"display": "flex", "flexDirection": "column"},
            )

        # ── Default: stack components vertically ──────────────────────────────
        else:
            body = dbc.CardBody(components, className="py-2")

        card = dbc.Card([header, body], className="mb-3 shadow-sm")

        # Results section is hidden until simulation finishes
        if section_config.get("show_condition"):
            return html.Div(card, id=f"{section_id}-section", style={"display": "none"})

        return card

    def _config_columns(
        self,
        pfx: str,
        components: List,
        comp_configs: List[Dict],
        visible_fields: Tuple[str, ...] | None = None,
    ) -> List:
        """
        Build the columns of the config card (flat fallback order).

        Each visible column is wrapped in a dbc.Col carrying '{pfx}-cfg-{field}',
        so scenarios.py can show or hide single parameters per mode. Component ids
        stay untouched — files.py keeps writing to '{pfx}-factory-file' and to the
        '{pfx}-factory-wrapper' / '{pfx}-agents-wrapper' divs.

        Example: _config_columns('s2', comps, cfgs)[2].id -> 's2-cfg-factory-file'
        """
        cols: List = []

        for comp, cfg in zip(components, comp_configs):
            comp_id = cfg.get("id", "")
            field = comp_id[len(pfx) + 1 :] if pfx else comp_id

            if field == "schedule-name":
                cols.append(
                    html.Div(
                        dcc.Input(id=comp_id, type="text", value=""),
                        style={"display": "none"},
                    )
                )
                continue

            cols.append(self._config_column(pfx, field, comp, cfg, visible_fields))

        return cols

    def _config_section_blocks(
        self,
        pfx: str,
        components: List,
        comp_configs: List[Dict],
        visible_fields: Tuple[str, ...] | None,
    ) -> List:
        """Build the Scenario Creation card as grouped section rows.

        Each section of ``CONFIG_SECTIONS`` renders its lettered overline
        header followed by one row of its fields, so the card visually
        separates the groups; a grouping header (e.g. "B. State Model
        Adaption") renders right above its first visible section.

        Args:
            pfx: Scenario prefix (e.g. ``"sa-s1"``); empty on shared mounts.
            components: Built components of the config section.
            comp_configs: Their config dicts (id order aligned).
            visible_fields: Fields visible in the current mode; None shows
                all (``None`` hides nothing here — columns decide).

        Returns:
            The list of card body children (headers + one ``dbc.Row``
            per section).
        """
        by_field: dict[str, tuple] = {}
        for comp, cfg in zip(components, comp_configs):
            comp_id = cfg.get("id", "")
            field = comp_id[len(pfx) + 1 :] if pfx else comp_id
            by_field[field] = (comp, cfg)

        blocks: List = []
        sections: List[Tuple[str, List, bool]] = []
        for title, fields, _parent in CONFIG_SECTIONS:
            if fields is None:  # grouping header, resolved below
                sections.append((title, None, False))
                continue
            cols = []
            any_visible = False
            for field in fields:
                entry = by_field.get(field)
                if entry is None:
                    continue
                # Hidden fields stay in the DOM: files.py fills all four
                # model dropdowns in one callback, which needs every output
                any_visible = any_visible or (
                    visible_fields is None or field in visible_fields
                )
                cols.append(
                    self._config_column(pfx, field, entry[0], entry[1], visible_fields)
                )
            sections.append((title, cols, any_visible))

        idx = 0
        emitted_parents: set[str] = set()
        for pos, (title, cols, any_visible) in enumerate(sections):
            if cols is None:
                continue
            parent = CONFIG_SECTIONS[pos][2]
            # A grouping header renders right above its first visible child
            if parent and parent not in emitted_parents and any_visible:
                emitted_parents.add(parent)
                blocks.append(_section_header(parent, idx, top_level=True))
                idx += 1
            if not cols:
                continue
            if any_visible and parent:
                # Sub-areas fold their fields (user, 2026-11-19), matching
                # the Use Case Template path
                blocks.append(
                    _sub_area_details(title, idx, [dbc.Row(cols, className="g-2")])
                )
                idx += 1
                continue
            if any_visible:
                blocks.append(_section_header(title, idx, top_level=True))
                idx += 1
            blocks.append(dbc.Row(cols, className="g-2"))
        # Hidden helpers that ride along (schedule-name is written by
        # files.py and read by the run callback; it stays invisible).
        entry = by_field.get("schedule-name")
        if entry is not None:
            blocks.append(html.Div(entry[0], style={"display": "none"}))
        if not blocks:
            blocks = [
                dbc.Row(
                    self._config_columns(
                        pfx, components, comp_configs, visible_fields=visible_fields
                    ),
                    className="g-2",
                )
            ]
        return blocks

    def _use_case_blocks(
        self,
        pfx: str,
        components: List,
        comp_configs: List[Dict],
        mode: str,
        layout: Dict[str, List[str]],
    ) -> List:
        """Build the Scenario Creation card from a Use Case Template (ADR 0038 §6).

        Base Models first, then every assignable area in catalog order with
        its elements (``arrange_areas``). Areas carry lettered section titles
        (``area_prefixes``). Every top-level area (``A. Base Models``,
        ``B. State Model Adaption``, …) is one collapsible section of its own
        (a plain Bootstrap accordion, client-side — toggling needs no
        callback): collapsed at first in Simulation, expanded in the load
        modes, each one independently. The sub-areas below a grouping area
        (``B.1 Sales Area``) fold their fields in their own native
        ``<details>`` inside their group's section. An area without any
        element at all stays visible in
        Simulation as a structural placeholder. Every element is rendered:
        those the template does not place, or that the Scenario Type does
        not show, stay hidden in their default area, so callbacks find their
        ids and ``config_apply`` can show them later. Top-level sections
        carry ``{pfx}-area-{area}`` on their wrapper, sub-areas the same id
        on their header and panels ``{pfx}-panel-{panel}``.

        Args:
            pfx: Scenario prefix (e.g. ``"sa-s1"``).
            components: Built components of the config section.
            comp_configs: Their config dicts (prefixed ids, same order).
            mode: Scenario Type of the column.
            layout: ``scenario_creation`` copied when the column was created.

        Returns:
            The card body children.
        """
        from ofact_ui.modules.scenario_analytics.config.catalog import (
            building_blocks,
        )

        from ofact_ui.modules.agent_model_adaption import control_panel
        from .failure_model import failure_panel
        from .process_model import process_panel
        from .resource_duplication import duplication_panel

        panels = {
            "resource-duplication": duplication_panel,
            "resource-failures": failure_panel,
            "process-model": process_panel,
            "agent-control": control_panel,
        }
        by_field = {
            cfg.get("id", "")[len(pfx) + 1 :]: (comp, cfg)
            for comp, cfg in zip(components, comp_configs)
        }
        placed = {e for ids in layout.values() for e in ids}
        visible = tuple(
            e for e in (*by_field, *panels) if element_visible(e, mode, placed)
        )
        hidden = {"display": "none"}
        catalog = building_blocks()
        labels = {a.id: a.label for a in catalog.areas}
        prefixes = area_prefixes(catalog.areas)
        parents = {a.id: a.parent for a in catalog.areas if a.parent is not None}

        def header_title(area: str) -> str:
            label = labels.get(area, area)
            prefix = prefixes.get(area)
            return f"{prefix} {label}" if prefix else label

        def column(element: str):
            if element in panels:
                return with_info(
                    dbc.Col(
                        html.Div(
                            panels[element](pfx),
                            id=f"{pfx}-panel-{element}",
                            style={} if element in visible else hidden,
                        ),
                        md=12,
                    ),
                    pfx,
                    element,
                )
            comp, cfg = by_field[element]
            return self._config_column(pfx, element, comp, cfg, visible)

        areas = [("base_models", list(BASE_MODEL_FIELDS)), *arrange_areas(layout)]
        rows: List[Tuple[str, List[str], bool]] = []
        for area, elements in areas:
            elements = [e for e in elements if e in by_field or e in panels]
            shown = area_shown(area, elements, mode, placed)
            rows.append((area, elements, shown))
        shown_by_area = {area: shown for area, _, shown in rows}

        # Group the areas under their top-level parent: one collapsible
        # section per top area. Sub-areas (B.1 …) fold their fields inside
        # their group's section (user, 2026-11-19), so they do not compete
        # with the parameter boxes of the open areas.
        groups: Dict[str, List] = {}
        idx = 0
        for area, elements, shown in rows:
            parent = parents.get(area)
            content = groups.setdefault(parent or area, [])
            if parent:
                idx += 1
                content.append(
                    _sub_area_details(
                        header_title(area),
                        idx,
                        [dbc.Row([column(e) for e in elements], className="g-2")],
                        sub_id=f"{pfx}-area-{area}",
                        shown=shown,
                    )
                )
            else:
                content.append(dbc.Row([column(e) for e in elements], className="g-2"))

        shown_of_top = {
            top: any(
                shown
                for area, shown in shown_by_area.items()
                if area == top or parents.get(area) == top
            )
            for top in groups
        }
        blocks: List = []
        for top, content in groups.items():
            blocks.append(
                html.Div(
                    dbc.Accordion(
                        [
                            dbc.AccordionItem(
                                content,
                                title=html.Span(
                                    _icon_title(header_title(top)),
                                    className=_TOP_LEVEL_HEADER_CLASSES,
                                ),
                                item_id=f"area-{top}",
                            )
                        ],
                        flush=True,
                        always_open=True,
                        start_collapsed=(mode == "simulation"),
                    ),
                    id=f"{pfx}-area-{top}",
                    style={} if shown_of_top[top] else hidden,
                )
            )
        # Hidden helper written by files.py and read by the run callback
        entry = by_field.get("schedule-name")
        if entry is not None:
            blocks.append(html.Div(entry[0], style=hidden))
        return blocks

    def _config_column(
        self,
        pfx: str,
        field: str,
        comp,
        cfg: Dict,
        visible_fields: Tuple[str, ...] | None,
    ):
        """One field of a Scenario Creation section with its info icon."""
        return with_info(
            self._config_column_body(pfx, field, comp, cfg, visible_fields), pfx, field
        )

    def _config_column_body(
        self,
        pfx: str,
        field: str,
        comp,
        cfg: Dict,
        visible_fields: Tuple[str, ...] | None,
    ):
        """One field of a Scenario Creation section, wrapped for toggling.

        Args:
            pfx: Scenario prefix (e.g. ``"sa-s1"``).
            field: Unprefixed field name (e.g. ``"factory-file"``).
            comp: The built component of the field.
            cfg: The config dict of the field (``id`` is prefixed).
            visible_fields: Fields visible in the current mode.

        Returns:
            A ``dbc.Col`` carrying the ``{pfx}-cfg-{field}`` id (hidden when
            the field is not visible in the mode).
        """
        col_kw: dict = {"md": cfg.get("width", 4)}
        if pfx:
            col_kw["id"] = f"{pfx}-cfg-{field}"
        if visible_fields is not None and field not in visible_fields:
            col_kw["style"] = {"display": "none"}
        if field in CRITERION_FIELDS:
            # the stopping criterion hides the whole box incl. its info icon
            # by class, so the template's style toggle stays independent
            col_kw["className"] = criterion_field_class(field, STOP_CRITERION_TIME)

        comp_id = cfg.get("id", "")
        if field == "order-notification-file":
            # The notifications block itself rides inside the Order Pool
            # Source box (see _order_notifications_area); this col keeps
            # the cfg id for the template and mode toggles, empty.
            return dbc.Col(html.Div(), **col_kw)
        if field == "availability-plan":
            # Reuses the schedule-dropdown (populated and green-bordered
            # by files.py) so the availability-plan machinery keeps
            # working; the mount point is the Resource Area. The view
            # button re-enables via the schedule-data-store once a plan
            # is selected (data_viewer.py — restored, user 2026-11-19).
            return dbc.Col(
                html.Div(
                    [
                        html.Label(
                            "Availability Plan",
                            className="form-label small fw-semibold",
                        ),
                        html.Div(
                            id=f"{pfx}-schedule-wrapper",
                            style={},
                            children=dcc.Dropdown(
                                id=f"{pfx}-schedule-dropdown",
                                options=[],
                                value=None,
                                placeholder="Select availability plan...",
                                clearable=False,
                            ),
                        ),
                        html.Div(
                            id=f"upload-{pfx}-schedule-status", className="mt-1 small"
                        ),
                        html.Div(
                            dbc.Button(
                                [
                                    html.I(className="fas fa-table me-2"),
                                    "View Availability Plan",
                                ],
                                id=f"{pfx}-view-data-btn",
                                color="outline-info",
                                size="sm",
                                n_clicks=0,
                                disabled=True,
                                className="mt-2",
                            ),
                            className="mt-1",
                        ),
                    ],
                    className=_PARAMETER_BOX_CLASSES,
                ),
                **col_kw,
            )
        if field == "factory-file":
            return dbc.Col(
                self._model_dropdown(
                    pfx,
                    comp_id,
                    "State Model",  # glossary term (user, 2026-11-19)
                    "Select state model...",
                    "factory",
                ),
                **col_kw,
            )
        if field == "agents-file":
            return dbc.Col(
                self._model_dropdown(
                    pfx,
                    comp_id,
                    "Agents Model",
                    "Select agents model...",
                    "agents",
                ),
                **col_kw,
            )
        # Every field sits in one bordered parameter box; the
        # notifications block rides inside the Order Pool Source box
        # (one box per parameter).
        children = [comp]
        if field == "order-source":
            children.append(_order_notifications_area(pfx))
            children.append(_reset_orders_area(pfx))
        comp = html.Div(children, className=_PARAMETER_BOX_CLASSES)
        return dbc.Col(comp, **col_kw)

    def _model_dropdown(
        self, pfx: str, comp_id: str, label: str, placeholder: str, wrapper: str
    ) -> html.Div:
        """
        Label + dropdown inside the wrapper div that files.py turns green.

        Example: _model_dropdown('s2', 's2-agents-file', ...) -> div with
                 's2-agents-wrapper' inside.
        """
        return html.Div(
            [
                html.Label(label, className="form-label small fw-semibold"),
                html.Div(
                    id=f"{pfx}-{wrapper}-wrapper",
                    style={},
                    children=dcc.Dropdown(
                        id=comp_id,
                        options=[],
                        value=None,
                        placeholder=placeholder,
                        clearable=False,
                    ),
                ),
            ],
            className=_PARAMETER_BOX_CLASSES,
        )

    def _create_order_pool_upload_card(self, prefix: str) -> dbc.Card:
        return dbc.Card(
            [
                dbc.CardHeader(
                    [
                        html.I(className="fas fa-boxes me-2 text-secondary"),
                        html.Strong("1. Order Pool (Notifications)"),
                    ],
                    className="py-2",
                ),
                dbc.CardBody(
                    [
                        dcc.Upload(
                            id=f"{prefix}-upload-avisierungen",
                            children=html.Div(
                                [
                                    html.Div(
                                        [
                                            html.I(
                                                className="fas fa-file-excel me-2",
                                                style={
                                                    "color": "#198754",
                                                    "fontSize": "16px",
                                                },
                                            ),
                                            html.Span(
                                                "Select Excel File",
                                                style={
                                                    "color": "#0d6efd",
                                                    "fontWeight": "500",
                                                },
                                            ),
                                        ],
                                        className="d-flex align-items-center justify-content-center",
                                    ),
                                ]
                            ),
                            style={
                                "width": "100%",
                                "lineHeight": "40px",
                                "borderWidth": "1px",
                                "borderStyle": "dashed",
                                "borderRadius": "5px",
                                "borderColor": "#0d6efd",
                                "textAlign": "center",
                                "cursor": "pointer",
                                "backgroundColor": "#f0f7ff",
                            },
                            accept=".xlsx,.xls",
                            multiple=False,
                        ),
                        html.Div(
                            id=f"{prefix}-upload-avisierungen-status", className="mt-2"
                        ),
                        html.Div(
                            dbc.Button(
                                [
                                    html.I(className="fas fa-table me-2"),
                                    "View Order Pool Data",
                                ],
                                id=f"{prefix}-view-order-pool-btn",
                                color="outline-info",
                                size="sm",
                                n_clicks=0,
                                disabled=True,
                                className="mt-2",
                            ),
                            className="mt-1",
                        ),
                    ],
                    className="py-2",
                ),
            ],
            className="mb-3 shadow-sm",
        )

    def _build_order_pool_panel(self, prefix: str) -> html.Div:
        """Collapsible Order Pool panel — shown after file upload."""
        return html.Div(
            [
                # ── Header ──────────────────────────────────────────────────────
                html.Div(
                    [
                        html.Div(
                            [
                                html.I(className="fas fa-boxes me-2 text-primary"),
                                html.Span("Order Pool", className="fw-bold"),
                            ],
                            className="d-flex align-items-center",
                        ),
                        html.Button(
                            html.I(
                                className="fas fa-chevron-down",
                                id=f"{prefix}-order-pool-chevron",
                            ),
                            id=f"{prefix}-order-pool-toggle-btn",
                            className="btn btn-sm btn-outline-secondary",
                            n_clicks=0,
                        ),
                    ],
                    className="d-flex justify-content-between align-items-center "
                    "px-3 py-2 border-bottom",
                ),
                # ── Summary stats ────────────────────────────────────────────────
                html.Div(
                    id=f"{prefix}-order-pool-summary",
                    children=html.Div(
                        "Upload Avisierungen.xlsx to load order pool.",
                        className="text-muted small text-center py-2",
                    ),
                ),
                # ── Collapsible body ─────────────────────────────────────────────
                dbc.Collapse(
                    id=f"{prefix}-order-pool-collapse",
                    is_open=False,
                    children=[
                        # Filters row
                        html.Div(
                            [
                                dcc.Dropdown(
                                    id=f"{prefix}-order-pool-filter-spediteur",
                                    placeholder="Spediteur...",
                                    multi=True,
                                    clearable=True,
                                    style={"minWidth": "140px", "fontSize": "12px"},
                                ),
                                dcc.Dropdown(
                                    id=f"{prefix}-order-pool-filter-typ",
                                    options=[
                                        {"label": "🚢 Container", "value": "Container"},
                                        {"label": "🚛 LKW", "value": "LKW"},
                                    ],
                                    placeholder="Typ...",
                                    multi=True,
                                    clearable=True,
                                    style={"minWidth": "120px", "fontSize": "12px"},
                                ),
                            ],
                            className="d-flex gap-2 flex-wrap px-3 py-2 border-bottom bg-light",
                        ),
                        # Tabs
                        dbc.Tabs(
                            [
                                dbc.Tab(
                                    label="Avisierungen",
                                    tab_id=f"tab-avis-{prefix}",
                                    children=html.Div(
                                        id=f"{prefix}-order-pool-avis-content",
                                        style={
                                            "maxHeight": "350px",
                                            "overflowY": "auto",
                                        },
                                        className="p-2",
                                    ),
                                ),
                                dbc.Tab(
                                    label="Einlagerung Status",
                                    tab_id=f"tab-status-{prefix}",
                                    children=html.Div(
                                        id=f"{prefix}-order-pool-status-content",
                                        style={
                                            "maxHeight": "350px",
                                            "overflowY": "auto",
                                        },
                                        className="p-2",
                                    ),
                                ),
                            ],
                            id=f"{prefix}-order-pool-tabs",
                            active_tab=f"tab-avis-{prefix}",
                            className="px-2 pt-2",
                        ),
                    ],
                ),
            ],
            id=f"{prefix}-order-pool-panel",
            className="border rounded shadow-sm bg-white mb-3",
            style={"display": "none"},
        )

    def _create_order_pool_viewer_modal(self) -> dbc.Modal:
        return dbc.Modal(
            [
                dbc.ModalHeader(
                    dbc.ModalTitle(
                        [
                            html.I(className="fas fa-boxes me-2"),
                            html.Span(
                                id="sa-order-pool-modal-title",
                                children="Order Pool Data",
                            ),
                        ]
                    )
                ),
                dbc.ModalBody(
                    [
                        # Summary stats (Aufträge / Container / LKW / Paletten)
                        html.Div(id="sa-op-modal-summary", className="mb-2"),
                        html.Hr(className="my-2"),
                        # DataTable — same as schedule data viewer
                        html.Div(
                            id="sa-op-modal-table-container",
                            children=html.P("No data loaded.", className="text-muted"),
                        ),
                    ]
                ),
                dbc.ModalFooter(
                    [
                        dcc.Download(id="sa-op-modal-download"),
                        dbc.Button(
                            [html.I(className="fas fa-file-csv me-1"), "Export CSV"],
                            id="sa-op-modal-export-btn",
                            color="success",
                            outline=True,
                            size="sm",
                            n_clicks=0,
                            className="me-2",
                        ),
                        dbc.Button(
                            [html.I(className="fas fa-times me-1"), "Close"],
                            id="sa-order-pool-modal-close",
                            color="secondary",
                            size="sm",
                            n_clicks=0,
                        ),
                    ]
                ),
            ],
            id="sa-order-pool-viewer-modal",
            size="xl",
            is_open=False,
            scrollable=True,
        )
