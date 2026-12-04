# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the navigation-grid component for manual model creation.

Renders the pyramid of domain-area cards (Sales, Processes, Resources,
Parts, Basic Elements) as a Bootstrap grid: Sales, Processes and Basic
Elements span the full width, Resources and Parts share a two-column
row from the md breakpoint up. Each area with second-level entries
carries a collapsible button list stacked vertically below its card;
opening one list closes the others (exclusive accordion, wired in
``manual_model_generation/callbacks.py``). The selection text below the grid shows
which card or second-level button was clicked last. The Process Model
second-level button routes to the Manually page (level 3 process model
view); every other tile keeps its placeholder behaviour until its view
exists.

Styling is pure dash-bootstrap-components plus Bootstrap utility
classes: the grid owns no stylesheet. The area cards carry a permanent
subtle grey tint (``bg-secondary-subtle``) on the white scene card, so
they read as tiles at rest instead of only on hover.

The shared Manually header (``manually_header("Manually")``) sits above
the cards: title left, StateModel picker cluster and hidden create row
right. Picking or creating a state model there works exactly like in the
level 3 view (same ``mg-ma-*`` IDs, one callback set) and publishes the
shared state-model reference, so the level 3 view starts with that file
once the *Process Model* tile navigates there.

Ownership: this component lives in manual_model_generation; data_driven_model_generation's
``pipeline_panel.py`` renders it in manual creation mode (IDs keep the
``mg-nav-*`` prefix because they render inside a data_driven_model_generation view —
the mounted header keeps its ``mg-ma-*`` prefix, only its cards and
selection line carry ``mg-nav-*``).

Example::

    from ofact_ui.modules.manual_model_generation.components.nav_grid import nav_grid
    layout = html.Div([nav_grid()])
"""

from collections.abc import Sequence

import dash_bootstrap_components as dbc
from dash import html

from .manually_header import manually_header

_NAV_ITEMS: tuple[dict, ...] = (
    {
        "key": "sales",
        "label": "Sales",
        "description": "Customers, demand and orders",
        "symbol": "↗",
        "children": (
            {"key": "feature", "label": "Feature"},
            {"key": "feature_cluster", "label": "Feature Cluster"},
            {"key": "customer", "label": "Customer"},
            {"key": "order", "label": "Order"},
        ),
    },
    {
        "key": "processes",
        "label": "Processes",
        "description": "Activities and value streams",
        "symbol": "⟳",
        "children": (
            {"key": "process", "label": "Process"},
            {"key": "process_model", "label": "Priority Chart/ Model"},
            {"key": "process_time_model", "label": "Process Time Model"},
            {"key": "quality_model", "label": "Quality Model"},
            {"key": "transition_model", "label": "Transition Model"},
            {"key": "resource_model", "label": "Resource Model"},
            {"key": "transformation_model", "label": "Transformation Model"},
        ),
    },
    {
        "key": "resources",
        "label": "Resources",
        "description": "People, machines and tools",
        "symbol": "⚙",
        "children": (
            {"key": "stationary_resources", "label": "Stationary Resources"},
            {"key": "non_stationary_resources", "label": "Non Stationary Resources"},
        ),
    },
    {
        "key": "parts",
        "label": "Parts",
        "description": "Materials, assemblies and products",
        "symbol": "◇",
        "children": (),
    },
    {
        "key": "basic_elements",
        "label": "Basic Elements",
        "description": "Reusable model building blocks",
        "symbol": "▦",
        "children": ({"key": "entity_part_type", "label": "Entity / Part Type"},),
    },
)

# Bootstrap column breakpoints per domain area: the pyramid's wide areas
# span the full row, Resources and Parts split it in half from md up.
_AREA_COLUMNS: dict[str, dict[str, int]] = {
    "sales": {"width": 12},
    "processes": {"width": 12},
    "resources": {"md": 6},
    "parts": {"md": 6},
    "basic_elements": {"width": 12},
}


def _nav_button(item: dict) -> dbc.Button:
    """Return one domain-area card as a full-width Bootstrap button."""
    return dbc.Button(
        [
            html.Span(
                item["symbol"],
                className="fs-3 text-secondary",
                **{"aria-hidden": "true"},
            ),
            html.Span(
                [
                    html.Span(item["label"], className="d-block fw-bold"),
                    html.Span(
                        item["description"],
                        className="d-block small text-body-secondary",
                    ),
                ],
            ),
            html.Span(
                "→",
                className="ms-auto fs-5 text-secondary",
                **{"aria-hidden": "true"},
            ),
        ],
        id={"type": "mg-nav-button", "index": item["key"]},
        n_clicks=0,
        type="button",
        color="light",
        className="w-100 text-start d-flex align-items-center gap-3 bg-secondary-subtle",
    )


def _sub_button(area_key: str, child: dict) -> dbc.Button:
    """Return one second-level button of a domain area."""
    return dbc.Button(
        child["label"],
        id={"type": "mg-nav-sub-button", "index": f"{area_key}:{child['key']}"},
        n_clicks=0,
        type="button",
        color="secondary",
        outline=True,
        size="sm",
        className="w-100 mt-2 text-start",
    )


def _sub_panel(item: dict) -> html.Div:
    """Return the collapsible second-level button list of a domain area.

    The wrapper stays free of display utilities: they are ``!important``
    and would override the ``[hidden]`` reboot rule the exclusive
    accordion depends on.
    """
    return html.Div(
        [_sub_button(item["key"], child) for child in item["children"]],
        id={"type": "mg-nav-subpanel", "index": item["key"]},
        hidden=True,
    )


def _nav_cell(item: dict) -> dbc.Col:
    """Return one grid column stacking an area card over its button list."""
    children = [_nav_button(item)]
    if item["children"]:
        children.append(_sub_panel(item))
    return dbc.Col(children, **_AREA_COLUMNS[item["key"]])


def _subpanels() -> tuple[str, ...]:
    """Return the keys of domain areas that carry a second-level list."""
    return tuple(item["key"] for item in _NAV_ITEMS if item["children"])


def nav_selection_text(triggered: dict) -> str:
    """Return the selection text for a clicked nav-grid component.

    Args:
        triggered: Pattern-matching id dict with ``"type"`` and ``"index"``.

    Returns:
        The area key for area-card clicks, e.g. ``"sales"``; an
        ``"<Area> / <Button>"`` pair for second-level clicks, e.g.
        ``"Processes / Process Time Model"``; the raw index if no
        matching second-level entry exists.

    Example:
        >>> nav_selection_text({"type": "mg-nav-button", "index": "sales"})
        'sales'
        >>> nav_selection_text(
        ...     {"type": "mg-nav-sub-button", "index": "sales:feature"}
        ... )
        'Sales / Feature'
    """
    index = str(triggered["index"])
    if triggered["type"] != "mg-nav-sub-button":
        return index
    area_key, _, child_key = index.partition(":")
    for item in _NAV_ITEMS:
        if item["key"] == area_key:
            for child in item["children"]:
                if child["key"] == child_key:
                    return f"{item['label']} / {child['label']}"
    return index


def subpanel_visibility(triggered: dict, hidden: Sequence[bool]) -> list[bool]:
    """Return the accordion state after a click, exclusive across areas.

    Args:
        triggered: Pattern-matching id dict with ``"type"`` and ``"index"``,
            area-card clicks only (``"mg-nav-button"``).
        hidden: Current ``hidden`` flags of all subpanels, ordered like
            ``_subpanels()`` (supplied by the callback's pattern-matching
            wildcard state).

    Returns:
        The new hidden flags ordered like ``_subpanels()``: the clicked
        area's list is toggled, every other list closed.

    Raises:
        ValueError: If ``triggered`` is not an area-card id.
    """
    if triggered["type"] != "mg-nav-button":
        raise ValueError(f"expected area-card id, got {triggered!r}")
    area_keys = _subpanels()
    clicked = str(triggered["index"])
    if clicked not in area_keys:
        return [True] * len(area_keys)
    return [
        (not hidden[i]) if key == clicked else True for i, key in enumerate(area_keys)
    ]


# Route of the Manually page, mirrored from ``pages.manually.ROUTES`` (a module
# never imports from the page layer).
PROCESS_MODEL_ROUTE = "/model-generation/manually"


def tile_route(triggered: dict) -> str | None:
    """Return the navigation route for a clicked nav-grid component.

    Args:
        triggered: Pattern-matching id dict with ``"type"`` and ``"index"``.

    Returns:
        The Manually-page route for the Processes / Process Model
        second-level button, ``None`` for every other tile (no navigation
        target yet).

    Example:
        >>> tile_route(
        ...     {"type": "mg-nav-sub-button", "index": "processes:process_model"}
        ... )
        '/model-generation/manually'
        >>> tile_route({"type": "mg-nav-sub-button", "index": "sales:feature"}) is None
        True
    """
    if not isinstance(triggered, dict) or triggered.get("type") != "mg-nav-sub-button":
        return None
    if triggered.get("index") == "processes:process_model":
        return PROCESS_MODEL_ROUTE
    return None


def nav_grid() -> html.Div:
    """Return the navigation map for manual model creation mode."""
    return html.Div(
        id="mg-manual-nav-grid",
        style={"display": "none"},
        children=[
            # In manual mode this header is the one and only first row: the
            # DD-MG page header above stays hidden (view_callbacks). The
            # agent widget is NOT mounted here — the nav grid stays in the
            # DOM on the from_data view too, and the factotum IDs must
            # exist at most once per layout; the page-level launcher
            # floats bottom-right in both modes instead.
            manually_header("Manual Model Generation", show_actions=False),
            dbc.Card(
                dbc.CardBody(
                    dbc.Row(
                        [_nav_cell(item) for item in _NAV_ITEMS],
                        className="g-3",
                    ),
                ),
            ),
            html.Div(
                id="mg-nav-grid-selection",
                className="mt-3 text-center text-body-secondary small",
                role="status",
                **{"aria-live": "polite"},
            ),
        ],
    )
