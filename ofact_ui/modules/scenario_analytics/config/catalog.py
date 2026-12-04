# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the building-block catalog of the Use Case Templates (ADR 0038).

The catalog names the fixed areas of the Scenario Creation card and every element a
Use Case Template may use: input fields, editing panels, KPIs and charts. Areas and
panels come from the ``use_case_catalog`` block of ``dashboard_config.yaml``; input
fields, KPIs and charts are derived from its sections, so nothing is listed twice.

Usage example:
    from ofact_ui.modules.scenario_analytics.config.catalog import building_blocks

    blocks = building_blocks()
    blocks.assignable("panel")  # -> ("resource-duplication", ...)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml

ElementKind = Literal["input", "panel", "kpi", "chart"]

_CATALOG_PATH = Path(__file__).parent.parent / "dashboard_config.yaml"


@dataclass(frozen=True)
class CatalogArea:
    """One area of the Scenario Creation card.

    Attributes:
        id: Area id used in Use Case Templates (e.g. ``"sales"``).
        label: Display title (e.g. ``"Sales Area"``).
        assignable: False for areas whose elements are fixed in code or that
            only group other areas.
        parent: Id of the grouping area this area belongs to (e.g.
            ``"state_model_adaption"``); None for top-level areas.
    """

    id: str
    label: str
    assignable: bool = True
    parent: str | None = None


@dataclass(frozen=True)
class CatalogElement:
    """One building block of a Use Case Template.

    Attributes:
        id: Element id, unprefixed (e.g. ``"order-amount"``).
        label: Display label for the editor.
        kind: ``input``, ``panel``, ``kpi`` or ``chart``.
        fixed_area: Area the element always belongs to; None if assignable.
    """

    id: str
    label: str
    kind: ElementKind
    fixed_area: str | None = None

    @property
    def assignable(self) -> bool:
        """Whether a Use Case Template may place the element."""
        return self.fixed_area is None


@dataclass(frozen=True)
class BuildingBlocks:
    """The areas and elements available to Use Case Templates.

    Attributes:
        areas: All areas in display order.
        elements: All elements by id, in catalog order.
    """

    areas: tuple[CatalogArea, ...]
    elements: dict[str, CatalogElement]

    def area_ids(self, assignable_only: bool = False) -> tuple[str, ...]:
        """Area ids in display order.

        Args:
            assignable_only: Leave out areas with fixed elements.

        Returns:
            The area ids.
        """
        return tuple(a.id for a in self.areas if a.assignable or not assignable_only)

    def assignable(self, kind: ElementKind | None = None) -> tuple[str, ...]:
        """Ids of elements a Use Case Template may use, in catalog order.

        Args:
            kind: Restrict to one element kind; None returns all kinds.

        Returns:
            The element ids.
        """
        return tuple(
            e.id
            for e in self.elements.values()
            if e.assignable and (kind is None or e.kind == kind)
        )


def parse_building_blocks(raw: dict[str, Any]) -> BuildingBlocks:
    """Build the catalog from a parsed ``dashboard_config.yaml``.

    Args:
        raw: The parsed YAML document.

    Returns:
        The building blocks.

    Raises:
        ValueError: If an element id occurs twice, a fixed input is unknown
            or an area parent is invalid.
    """
    block = raw.get("use_case_catalog") or {}
    areas = tuple(
        CatalogArea(
            a["id"],
            a.get("label") or a["id"],
            a.get("assignable", True),
            a.get("parent"),
        )
        for a in block.get("areas", [])
    )

    by_id = {a.id: a for a in areas}
    for area in areas:
        if area.parent is None:
            continue
        parent = by_id.get(area.parent)
        if parent is None:
            raise ValueError(f"Unknown parent area of '{area.id}': {area.parent}")
        if parent.parent is not None:
            raise ValueError(f"Area '{area.id}' nests two levels deep: {area.parent}")
        if parent.assignable:
            raise ValueError(f"Parent area must not be assignable: {area.parent}")
    fixed = {
        input_id: a["id"]
        for a in block.get("areas", [])
        for input_id in a.get("inputs", [])
    }
    hidden = set(block.get("hidden_inputs", []))

    elements: dict[str, CatalogElement] = {}

    def add(element: CatalogElement) -> None:
        if element.id in elements:
            raise ValueError(f"Duplicate catalog element id: {element.id}")
        elements[element.id] = element

    for section in raw.get("sections", []):
        for comp in section.get("components", []):
            if section["id"] == "config" and comp["id"] not in hidden:
                label = comp.get("label") or comp["id"]
                add(CatalogElement(comp["id"], label, "input", fixed.get(comp["id"])))
            elif comp.get("type") == "kpi_row":
                for kpi in comp.get("kpis", []):
                    add(CatalogElement(kpi["id"], kpi.get("title") or kpi["id"], "kpi"))
            elif section["id"] == "results":
                add(
                    CatalogElement(comp["id"], comp.get("title") or comp["id"], "chart")
                )
    for panel in block.get("panels", []):
        add(CatalogElement(panel["id"], panel.get("label") or panel["id"], "panel"))

    unknown = sorted(set(fixed) - set(elements))
    if unknown:
        raise ValueError(f"Fixed area inputs not in the config section: {unknown}")
    return BuildingBlocks(areas, elements)


@lru_cache(maxsize=1)
def building_blocks() -> BuildingBlocks:
    """Return the building blocks of the module's ``dashboard_config.yaml``.

    Returns:
        The cached building blocks.
    """
    raw = yaml.safe_load(_CATALOG_PATH.read_text(encoding="utf-8")) or {}
    return parse_building_blocks(raw)
