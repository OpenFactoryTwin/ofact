# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Scenario step templates — the ordered card sequence per scenario mode.

Single source of truth for what a scenario column shows and in which order.
Replay currently mirrors Simulation one to one; only the accent colour and the
title of the final step differ. Each step declares the modes it belongs to, so
dropping a step from one mode later never touches builder.py.

Example: get_steps('replay')[-1].title('replay') -> 'Run Replay'
"""

import string
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

ALL_MODES: Tuple[str, ...] = ("replay", "plan_validation", "simulation")

MODE_ACCENT: Dict[str, str] = {
    "replay": "#6f42c1",
    "plan_validation": "#198754",
    "simulation": "#0d6efd",
}
MODE_ICON: Dict[str, str] = {
    "replay": "fas fa-history",
    "plan_validation": "fas fa-clipboard-check",
    "simulation": "fas fa-rocket",
}
MODE_LABEL: Dict[str, str] = {
    "replay": "Replay Mode",
    "plan_validation": "Plan Validation Mode",
    "simulation": "Simulation Mode",
}


@dataclass(frozen=True)
class Step:
    """
    One card in a scenario column.

    section_id → section id in dashboard_config.yaml (unprefixed)
    titles     → per-mode header override; missing means "keep the YAML title"
    modes      → modes this step appears in
    numbered   → False keeps a card without number
    """

    section_id: str
    titles: Dict[str, str] = field(default_factory=dict)
    modes: Tuple[str, ...] = ALL_MODES
    numbered: bool = True

    def visible_in(self, mode: str) -> bool:
        return mode in self.modes

    def title(self, mode: str, fallback: str = "") -> str:
        return self.titles.get(mode, fallback)


TEMPLATE: List[Step] = [
    Step(
        "config",
        titles={
            "replay": "Select Model",
            "plan_validation": "Select Plan",
            "simulation": "Scenario Creation",
        },
    ),
    Step(
        "simulation",
        titles={
            "replay": "Show Output",
            "plan_validation": "Show Output",
            "simulation": "Run Simulation",
        },
    ),
    # numbered after the other cards (user, 2026-12-01: "3. Results")
    Step("results"),
]

# Visible fields inside the config card, per mode.
# 'schedule-name' is always hidden by the builder and therefore not listed.
CONFIG_FIELDS: Dict[str, Tuple[str, ...]] = {
    "replay": ("factory-file",),
    "plan_validation": ("factory-file",),
    "simulation": (
        "factory-file",
        "agents-file",
        "order-source",
        "order-notification-file",
        "order-amount",
        "availability-plan",
        "start-datetime",
        "time-limit",
        "time-limit-unit",
        "stop-criterion",
    ),
}

ALL_CONFIG_FIELDS: Tuple[str, ...] = tuple(
    dict.fromkeys(f for fields in CONFIG_FIELDS.values() for f in fields)
)


def config_fields(mode: str) -> Tuple[str, ...]:
    """Config fields shown in one mode. Example: config_fields('replay') -> ('factory-file',)"""
    return CONFIG_FIELDS.get(mode, CONFIG_FIELDS["simulation"])


# ── Scenario Creation card from a Use Case Template (ADR 0038 §6) ────────────

# Area that holds an element the Use Case Template does not place: there it
# stays in the DOM, hidden, and appears when the template adds it later
DEFAULT_AREAS: Dict[str, Tuple[str, ...]] = {
    "sales": ("order-source", "order-notification-file"),
    # New Resource before the Availability Plan (user, 2026-12-01)
    "resource": ("resource-duplication", "availability-plan", "resource-failures"),
    "process": ("process-model",),
    "agents_model": ("agent-control",),
    "simulation_parameters": (
        "start-datetime",
        "stop-criterion",
        "time-limit",
        "time-limit-unit",
        "order-amount",
    ),
}

BASE_MODEL_FIELDS: Tuple[str, ...] = ("factory-file", "agents-file")


def placed_elements(
    scenario_creation: Dict[str, List[str]],
) -> set:
    """Element ids a Use Case Template's ``scenario_creation`` places.

    Args:
        scenario_creation: ``scenario_creation`` of a Use Case Template
            (area id -> placed element ids, ADR 0038 §6).

    Returns:
        The placed element ids.

    Example: placed_elements({"sales": ["order-amount"]}) -> {"order-amount"}
    """
    return {e for ids in (scenario_creation or {}).values() for e in ids}


def arrange_areas(layout: Dict[str, List[str]]) -> List[Tuple[str, List[str]]]:
    """Elements of every assignable area in display order.

    Placed elements come first in Use Case Template order, then the unplaced
    elements whose default area it is.

    Args:
        layout: ``scenario_creation`` of the Use Case Template (area -> ids).

    Returns:
        ``[(area id, [element ids])]`` in catalog area order.

    Example: arrange_areas({"sales": ["order-amount"]})[0]
             -> ("sales", ["order-amount", "order-source", "order-notification-file"])
    """
    from ofact_ui.modules.scenario_analytics.config.catalog import building_blocks

    placed = {e for ids in layout.values() for e in ids}
    return [
        (
            area,
            [
                *layout.get(area, []),
                *(e for e in DEFAULT_AREAS.get(area, ()) if e not in placed),
            ],
        )
        for area in building_blocks().area_ids(assignable_only=True)
    ]


def element_visible(element: str, mode: str, placed: set) -> bool:
    """Whether one element of the Scenario Creation card is shown.

    Base models follow the Scenario Type; every other element is shown only in
    Simulation and only if the Use Case Template places it.

    Args:
        element: Element id (unprefixed).
        mode: Scenario Type of the column.
        placed: Element ids the Use Case Template places.

    Returns:
        True if the element is visible.
    """
    if element in BASE_MODEL_FIELDS:
        return element in config_fields(mode)
    return mode == "simulation" and element in placed


def area_prefixes(areas) -> Dict[str, str]:
    """Section prefixes of the Scenario Creation card areas (A., B., B.1 …).

    Top-level areas get running letters; areas with a parent get the parent's
    letter plus a running number, so grouping areas stay readable: A. Base
    Models, B. State Model Adaption with B.1 Sales Area, B.2 Resource Area …

    Args:
        areas: The catalog areas in display order (objects with ``id`` and
            ``parent``).

    Returns:
        Area id -> prefix (e.g. ``{"sales": "B.1"}``).

    Usage example:
        area_prefixes(building_blocks().areas)["sales"]  # -> "B.1"
    """
    prefixes: Dict[str, str] = {}
    for top, area in enumerate(a for a in areas if a.parent is None):
        if top >= len(string.ascii_uppercase):
            raise ValueError("Too many top-level areas for letter prefixes")
        prefixes[area.id] = f"{string.ascii_uppercase[top]}."
    counters: Dict[str, int] = {}
    for area in (a for a in areas if a.parent is not None):
        counters[area.parent] = counters.get(area.parent, 0) + 1
        letter = prefixes[area.parent].rstrip(".")
        prefixes[area.id] = f"{letter}.{counters[area.parent]}"
    return prefixes


def area_shown(area: str, elements: Sequence[str], mode: str, placed: set) -> bool:
    """Whether one area header of the Scenario Creation card is shown.

    An area is shown when the Use Case Template shows one of its elements. An
    area that can never hold an unplaced default element (no entry in
    ``DEFAULT_AREAS``) is a structural placeholder; it stays visible in
    Simulation so the card keeps its full section structure even while empty.

    Args:
        area: Area id (e.g. ``"agents_model"``).
        elements: The area's rendered elements (after catalog filtering).
        mode: Scenario Type of the column.
        placed: Element ids the Use Case Template places.

    Returns:
        True if the area header is visible.
    """
    if any(element_visible(e, mode, placed) for e in elements):
        return True
    return not elements and not DEFAULT_AREAS.get(area) and mode == "simulation"


# Steps rendered side by side in one row
PAIRED_STEPS: List[Tuple[str, str]] = []

# Steps whose header text depends on the mode — these get a title id
MODE_TITLE_STEPS: List[Step] = [s for s in TEMPLATE if len(s.titles) > 1]


def get_steps(mode: str) -> List[Step]:
    """Ordered steps for one mode. Unknown modes fall back to simulation."""
    if mode not in ALL_MODES:
        mode = "simulation"
    return [s for s in TEMPLATE if s.visible_in(mode)]


def step_numbers(mode: str) -> Dict[str, int]:
    """section_id -> 1-based step number, counting numbered steps only."""
    numbers, n = {}, 0
    for step in get_steps(mode):
        if step.numbered:
            n += 1
            numbers[step.section_id] = n
    return numbers
