# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the Use Case Template model, its global store and the project config v2.

A Use Case Template (ADR 0038) names its Lifecycle Phases, Scenario Types, the elements
per area of the Scenario Creation card and its results. Global Use Case Templates live
one file per template in ``use_case_templates/``; a project config v2
(``<scenario>/models/scenario_analytics/*.yaml``) holds adaptable copies of them
(``based_on``) plus the project-wide ``analytics`` block (ADR 0039). Element and area
ids are validated against the building-block catalog.

Usage example:
    from ofact_ui.modules.scenario_analytics.config.use_case_config import (
        add_template, create_config, load_project_config, load_template,
    )

    path = create_config(project_path, "default")
    cfg = add_template(load_project_config(path), load_template("staff_planning"))
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .catalog import building_blocks
from .project_config import SUBDIR

LIFECYCLE_PHASES: tuple[str, ...] = ("design", "optimization", "planning", "control")
SCENARIO_TYPES: tuple[str, ...] = ("replay", "simulation", "plan_validation")
TEMPLATE_STORE = Path(__file__).parent.parent / "use_case_templates"

_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]*$"


# ── Model ────────────────────────────────────────────────────────────────────


def _unique_known(values: list[str], known: tuple[str, ...], what: str) -> list[str]:
    unknown = [v for v in values if v not in known]
    if unknown:
        raise ValueError(f"unknown {what}: {', '.join(unknown)}")
    if len(set(values)) != len(values):
        raise ValueError(f"{what} listed twice")
    return values


class UseCaseResults(BaseModel):
    """Results a Use Case Template shows after a run."""

    kpis: list[str] = Field(default_factory=list)
    charts: list[str] = Field(default_factory=list)
    process_visualization: bool = True

    @field_validator("kpis")
    @classmethod
    def _known_kpis(cls, value: list[str]) -> list[str]:
        return _unique_known(value, building_blocks().assignable("kpi"), "KPI")

    @field_validator("charts")
    @classmethod
    def _known_charts(cls, value: list[str]) -> list[str]:
        return _unique_known(value, building_blocks().assignable("chart"), "chart")


class UseCaseTemplate(BaseModel):
    """One kind of analysis on the Scenario Analytics screen (ADR 0038 §3)."""

    id: str = Field(pattern=_ID_PATTERN)
    label: str = Field(min_length=1)
    lifecycle_phases: list[str] = Field(min_length=1)
    scenario_types: list[str] = Field(min_length=1)
    scenario_creation: dict[str, list[str]] = Field(default_factory=dict)
    results: UseCaseResults = Field(default_factory=UseCaseResults)
    based_on: str | None = None

    @field_validator("lifecycle_phases")
    @classmethod
    def _known_phases(cls, value: list[str]) -> list[str]:
        return _unique_known(value, LIFECYCLE_PHASES, "Lifecycle Phase")

    @field_validator("scenario_types")
    @classmethod
    def _known_types(cls, value: list[str]) -> list[str]:
        return _unique_known(value, SCENARIO_TYPES, "Scenario Type")

    @field_validator("scenario_creation")
    @classmethod
    def _known_areas_and_elements(
        cls, value: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        blocks = building_blocks()
        areas = blocks.area_ids(assignable_only=True)
        unknown_areas = [a for a in value if a not in areas]
        if unknown_areas:
            raise ValueError(
                f"area not assignable: {', '.join(unknown_areas)} "
                f"(allowed: {', '.join(areas)})"
            )
        placeable = blocks.assignable("input") + blocks.assignable("panel")
        for area, element_ids in value.items():
            unknown = [e for e in element_ids if e not in placeable]
            if unknown:
                raise ValueError(f"unknown element in {area}: {', '.join(unknown)}")
        placed = [e for element_ids in value.values() for e in element_ids]
        twice = sorted({e for e in placed if placed.count(e) > 1})
        if twice:
            raise ValueError(f"element placed twice: {', '.join(twice)}")
        return value


# Resource classes of the StateModel a schedule can refer to (ADR 0039)
RESOURCE_TYPES: tuple[str, ...] = (
    "WorkStation",
    "StationaryResource",
    "Storage",
    "Warehouse",
    "ConveyorBelt",
    "NonStationaryResource",
    "ActiveMovingResource",
    "PassiveMovingResource",
)


def _clean_names(values: list[str]) -> list[str]:
    """Stripped, non-empty names without duplicates, order kept."""
    return list(dict.fromkeys(v.strip() for v in values if v and v.strip()))


class AnalyticsConfig(BaseModel):
    """Project specifics of the schedule and KPIs (ADR 0039 §2).

    Empty lists take the defaults of ``scenario_kpis``: WorkStations if present,
    otherwise StationaryResources; all resources; all value-added processes.
    """

    reference_resource_types: list[str] = Field(default_factory=list)
    shown_resources: list[str] = Field(default_factory=list)
    relevant_processes: list[str] = Field(default_factory=list)

    @field_validator("reference_resource_types")
    @classmethod
    def _known_resource_types(cls, value: list[str]) -> list[str]:
        return _unique_known(_clean_names(value), RESOURCE_TYPES, "resource type")

    @field_validator("shown_resources", "relevant_processes")
    @classmethod
    def _names(cls, value: list[str]) -> list[str]:
        return _clean_names(value)


class ProjectUseCaseConfig(BaseModel):
    """Project config v2: Use Case Templates and analytics (unknown keys ignored)."""

    version: Literal[2] = 2
    use_cases: list[UseCaseTemplate] = Field(default_factory=list)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)

    @model_validator(mode="after")
    def _unique_ids(self) -> ProjectUseCaseConfig:
        ids = [u.id for u in self.use_cases]
        twice = sorted({i for i in ids if ids.count(i) > 1})
        if twice:
            raise ValueError(f"Use Case Template id twice: {', '.join(twice)}")
        return self


# ── YAML helpers ─────────────────────────────────────────────────────────────


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


# ── Global store ─────────────────────────────────────────────────────────────


def _template_path(template_id: str, store: Path) -> Path:
    if not re.fullmatch(_ID_PATTERN, template_id or ""):
        raise ValueError(f"Invalid Use Case Template id: {template_id!r}")
    return Path(store) / f"{template_id}.yaml"


def list_templates(store: Path = TEMPLATE_STORE) -> list[str]:
    """Ids of the global Use Case Templates, sorted.

    Args:
        store: Folder of the global store.

    Returns:
        The template ids (file stems).
    """
    if not Path(store).is_dir():
        return []
    return sorted(p.stem for p in Path(store).glob("*.yaml"))


def load_template(template_id: str, store: Path = TEMPLATE_STORE) -> UseCaseTemplate:
    """Load one global Use Case Template.

    Args:
        template_id: Template id (file stem).
        store: Folder of the global store.

    Returns:
        The validated template.
    """
    return UseCaseTemplate.model_validate(
        _read_yaml(_template_path(template_id, store))
    )


def save_template(template: UseCaseTemplate, store: Path = TEMPLATE_STORE) -> Path:
    """Write a global Use Case Template to ``<store>/<id>.yaml``.

    Args:
        template: The template; a global template has no ``based_on``.
        store: Folder of the global store.

    Returns:
        The written file.
    """
    if template.based_on is not None:
        raise ValueError("A global Use Case Template has no based_on")
    path = _template_path(template.id, store)
    _write_yaml(path, template.model_dump(exclude={"based_on"}))
    return path


def delete_template(template_id: str, store: Path = TEMPLATE_STORE) -> None:
    """Delete a global Use Case Template; project copies are not touched.

    Args:
        template_id: Template id (file stem).
        store: Folder of the global store.
    """
    _template_path(template_id, store).unlink()


# ── Project config v2 ────────────────────────────────────────────────────────


def load_project_config(path: str | Path) -> ProjectUseCaseConfig:
    """Load a project config; only version 2 is read (ADR 0038 §3).

    Args:
        path: The project config file.

    Returns:
        The validated config.

    Raises:
        ValueError: If the file is not a version-2 config.
    """
    path = Path(path)
    data = _read_yaml(path)
    if data.get("version") != 2:
        raise ValueError(
            f"{path.name}: version {data.get('version', 'missing')} is not supported, "
            "create a version-2 config"
        )
    return ProjectUseCaseConfig.model_validate(data)


def save_project_config(path: str | Path, cfg: ProjectUseCaseConfig) -> None:
    """Write a project config v2.

    Args:
        path: Target file.
        cfg: The config.
    """
    _write_yaml(Path(path), cfg.model_dump())


def create_config(project_path: str | Path, name: str) -> Path:
    """Create an empty project config v2 in ``models/scenario_analytics``.

    Args:
        project_path: Scenario folder of the project.
        name: File name, with or without ``.yaml``.

    Returns:
        The written file.

    Raises:
        FileExistsError: If the file exists.
    """
    raw = (name or "default").strip() or "default"
    filename = raw if raw.endswith((".yaml", ".yml")) else f"{raw}.yaml"
    path = Path(project_path) / SUBDIR / filename
    if path.exists():
        raise FileExistsError(f"Config already exists: {path.name}")
    save_project_config(path, ProjectUseCaseConfig())
    return path


def add_template(
    cfg: ProjectUseCaseConfig, template: UseCaseTemplate
) -> ProjectUseCaseConfig:
    """Return *cfg* with a copy of a global Use Case Template appended.

    The copy records its origin in ``based_on`` and is independent of the template.

    Args:
        cfg: The project config.
        template: The global template.

    Returns:
        A new config; *cfg* is unchanged.
    """
    data = cfg.model_dump()
    copy = template.model_dump() | {"based_on": template.id}
    data["use_cases"] = [*data["use_cases"], copy]
    return ProjectUseCaseConfig.model_validate(data)
