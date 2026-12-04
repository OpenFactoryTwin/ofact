# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the registry of StateModel adaption kinds as typed proposals (ADR 0043).

A proposal is validated without side effects, applied through ``StateModelAdaption``
and updates the Agent Model of a scenario. The frontend and the Factotum build the
same proposals (propose → refine → confirm → apply).

Usage example:
    proposal = proposal_from_dict(
        {"kind": "new_resource", "name": "dtg_printer2_ws", "template": "dtg_printer_ws"}
    )
    if not proposal.validate(state_model):
        proposal.apply(StateModelAdaption(state_model))
        config = proposal.agent_model_update(config)
"""

from __future__ import annotations

import dataclasses
import inspect
import re
import typing
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Optional

from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.default_scenario import (
    add_resource_to_scenario,
)

if TYPE_CHECKING:
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig

_KINDS: dict[str, type[StateModelAdaptionProposal]] = {}


def register_kind(cls: type[StateModelAdaptionProposal]):
    """Register an adaption kind under its ``kind`` key (class decorator)."""
    _KINDS[cls.kind] = cls
    return cls


def adaption_kinds() -> list[str]:
    """Keys of all registered adaption kinds."""
    return sorted(_KINDS)


def proposal_from_dict(data: dict) -> StateModelAdaptionProposal:
    """Build a proposal from ``{"kind": ..., <parameters>}``.

    Raises:
        ValueError: unknown kind or unknown parameter.
    """
    data = dict(data)
    kind = data.pop("kind", None)
    if kind not in _KINDS:
        raise ValueError(f"adaption kind {kind!r} is not supported yet")
    cls = _KINDS[kind]
    fields = {f.name for f in dataclasses.fields(cls) if f.init}
    unknown = set(data) - fields
    if unknown:
        raise ValueError(f"unknown parameters for {kind!r}: {sorted(unknown)}")
    return cls(**data)


# ── self-description of the kinds (ADR 0044 Act, E-024 T-0220) ───────────────

_JSON_TYPES = {str: "string", float: "number", int: "integer", bool: "boolean"}


def _json_schema(hint: Any) -> dict:
    """JSON schema of a field type (Optional unwrapped; lists / tuples as arrays)."""
    arguments = [a for a in typing.get_args(hint) if a is not type(None)]
    if typing.get_origin(hint) is typing.Union and len(arguments) == 1:
        hint = arguments[0]
    origin = typing.get_origin(hint) or hint
    if origin in (list, tuple):
        items = typing.get_args(hint)
        item = items[0] if items and items[0] is not Ellipsis else None
        return {"type": "array", "items": _json_schema(item) if item else {}}
    return {"type": _JSON_TYPES.get(origin, "string")}


def _docstring_parts(cls: type) -> tuple[str, dict[str, str]]:
    """First paragraph and the ``Attributes:`` descriptions of a class docstring."""
    doc = inspect.getdoc(cls) or ""
    summary = doc.split("\n\n", 1)[0].replace("\n", " ").strip()
    attributes, current = {}, None
    section = doc.split("Attributes:", 1)[1] if "Attributes:" in doc else ""
    for line in section.splitlines():
        match = re.match(r"^\s{4}(\w+):\s*(.*)$", line)
        if match:
            current = match.group(1)
            attributes[current] = match.group(2).strip()
        elif current and line.strip():
            attributes[current] += " " + line.strip()
    return summary, attributes


def describe_kind(kind: str) -> dict:
    """Name, meaning and JSON schema of the parameters of an adaption kind.

    Derived from the dataclass fields, their types and the ``Attributes:`` section of
    the docstring, so a new kind describes itself without extra code.

    Raises:
        ValueError: unknown kind.
    """
    if kind not in _KINDS:
        raise ValueError(f"adaption kind {kind!r} is not supported yet")
    cls = _KINDS[kind]
    summary, descriptions = _docstring_parts(cls)
    hints = typing.get_type_hints(cls)
    properties, required = {}, []
    for field in dataclasses.fields(cls):
        if not field.init or field.name.startswith("_"):
            continue
        schema = _json_schema(hints.get(field.name, str))
        if field.name in descriptions:
            schema["description"] = descriptions[field.name]
        properties[field.name] = schema
        if (
            field.default is dataclasses.MISSING
            and field.default_factory is dataclasses.MISSING
        ):
            required.append(field.name)
    return {
        "kind": kind,
        "description": summary,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def kind_descriptions() -> list[dict]:
    """``describe_kind`` of every registered adaption kind."""
    return [describe_kind(kind) for kind in adaption_kinds()]


class StateModelAdaptionProposal(ABC):
    """One StateModel adaption kind (ADR 0043 Decision 1)."""

    kind: ClassVar[str]

    @classmethod
    def prepare(cls, parameters: dict, state_model: Any) -> dict:
        """Complete or normalise given parameters (e.g. defaults); identity by default."""
        return dict(parameters)

    @abstractmethod
    def validate(self, state_model: Any) -> list[str]:
        """Findings in domain terms; empty if the proposal is applicable."""

    def warnings(self, state_model: Any) -> list[str]:
        """Hints that do not block the proposal (shown with it); none by default."""
        return []

    @abstractmethod
    def apply(self, adaption: StateModelAdaption) -> None:
        """Apply the proposal; the only write, through ``StateModelAdaption``."""

    def agent_model_update(self, config: ScenarioConfig) -> ScenarioConfig:
        """Agent Model follow-up; identity for kinds that do not touch agents."""
        return config


def _static_name(obj: Any) -> Optional[str]:
    names = (getattr(obj, "external_identifications", None) or {}).get("static_model")
    return str(names[0]).lstrip("_") if names else None


def _free_copy_name(template: str, state_model: Any) -> str:
    """A free name derived from the template (``dtg_printer_ws`` → ``dtg_printer2_ws``)."""
    used = {_static_name(r) for r in state_model.get_all_resources()}
    base, _, suffix = template.lstrip("_").rpartition("_")
    for number in range(2, 100):
        candidate = f"{base}{number}_{suffix}" if base else f"{template}_{number}"
        if candidate not in used:
            return candidate
    return f"{template}_copy"


@register_kind
@dataclass
class NewResourceProposal(StateModelAdaptionProposal):
    """A new resource, with a template (= duplicate) or with explicit attributes.

    Attributes:
        name: Static model name of the new resource.
        template: Existing resource to copy; None means a new stationary resource.
        entity_type: Entity Type of a resource without template.
        availability_plan: Availability Plan copied for a resource without template.
        position: Position in the plant (required without template).
        length: Length (required without template).
        width: Width (required without template).
        processes: Processes to bind into; None binds as main and further resource.
    """

    kind: ClassVar[str] = "new_resource"

    name: str
    template: Optional[str] = None
    entity_type: Optional[str] = None
    availability_plan: Optional[str] = None
    position: Optional[tuple] = None
    length: Optional[float] = None
    width: Optional[float] = None
    processes: Optional[list[str]] = None
    _peer: Optional[str] = dataclasses.field(default=None, init=False, repr=False)
    _applied: bool = dataclasses.field(default=False, init=False, repr=False)

    @classmethod
    def prepare(cls, parameters: dict, state_model: Any) -> dict:
        """Template also by Resource name; a free name derived from the template."""
        prepared = dict(parameters)
        template = prepared.get("template")
        if template:
            wanted = str(template).strip().lstrip("_").lower()
            for resource in state_model.get_all_resources():
                static = _static_name(resource)
                if static and wanted in (static.lower(), str(resource.name).lower()):
                    prepared["template"] = static
                    break
            if not prepared.get("name"):
                prepared["name"] = _free_copy_name(prepared["template"], state_model)
        return prepared

    def warnings(self, state_model: Any) -> list[str]:
        """A single Storage of a station is copied as a free-standing Storage (E-025 F21)."""
        if self.template is None:
            return []
        template = self.template.lstrip("_")
        source = next(
            (r for r in state_model.get_all_resources() if _static_name(r) == template),
            None,
        )
        owner = getattr(source, "situated_in", None)
        if type(source).__name__ != "Storage" or owner is None:
            return []
        if type(owner).__name__ == "Warehouse":
            return []
        return [
            f"{template!r} is a storage of station {_static_name(owner)!r}; the copy is a "
            "free-standing storage that no Process uses on its own — copy the station "
            "to add capacity there"
        ]

    @property
    def pool_peer(self) -> Optional[str]:
        """After apply: a resource of the same Entity Type that shares the agent pool."""
        return self._peer

    def validate(self, state_model: Any) -> list[str]:
        findings = []
        resources = {_static_name(r): r for r in state_model.get_all_resources()}
        name = (self.name or "").lstrip("_")
        if not name:
            findings.append("a name is required")
        elif not re.fullmatch(r"[\w.\-]+", name):  # e.g. a Resource name (T-0227)
            suggestion = (
                f"; e.g. {_free_copy_name(self.template, state_model)!r}"
                if self.template and self.template.lstrip("_") in resources
                else ""
            )
            findings.append(
                f"name {name!r} is no static model name (letters, digits, '_', '-', "
                f"'.' only){suggestion}"
            )
        elif name in resources:
            findings.append(f"resource name {name!r} is already in use")
        if self.template is not None:
            if self.template.lstrip("_") not in resources:
                findings.append(f"unknown template resource {self.template!r}")
            return findings
        missing = [
            field
            for field in (
                "entity_type",
                "availability_plan",
                "position",
                "length",
                "width",
            )
            if getattr(self, field) in (None, "")
        ]
        if missing:
            findings.append(f"without template required: {', '.join(missing)}")
        return findings

    def apply(self, adaption: StateModelAdaption) -> None:
        if self._applied:
            return  # idempotent: this proposal is applied already
        if self.template is not None:
            adaption.duplicate_resource(self.template, self.name, self.processes)
            self._peer = self.template.lstrip("_")
            if self.position is not None:
                adaption.move_resource(self.name, tuple(self.position))
            self._applied = True
            return
        resource = adaption.add_resource(
            self.name,
            self.entity_type,
            self.availability_plan,
            self.position,
            self.length,
            self.width,
            self.processes,
        )
        peers = [
            r
            for r in adaption.resources_of_entity_type(resource.entity_type)
            if r is not resource
        ]
        self._peer = _static_name(peers[0]) if peers else None
        self._applied = True

    def agent_model_update(self, config: ScenarioConfig) -> ScenarioConfig:
        """Add the resource to the ResourceAgent pool of its Entity Type (ADR 0023)."""
        if self._peer is None:
            return config  # no resource of the Entity Type is held by an agent
        try:
            return add_resource_to_scenario(config, self._peer, self.name)
        except ValueError:
            return config  # e.g. a storage: no ResourceAgent holds the Entity Type


@register_kind
@dataclass
class AlternativeResourceProposal(StateModelAdaptionProposal):
    """A Process may also run on an alternative resource (T-0279).

    The Resource Group of ``resource`` is copied with the alternative's Entity
    Type; the Transition Model gets the alternative as station. Process time,
    transformation and quality stay the Process's.

    Attributes:
        process: Static model name of the Process.
        resource: Static model name of the main resource that gets an alternative.
        alternative: Static model name of the alternative resource.
    """

    kind: ClassVar[str] = "alternative_resource"

    process: str
    resource: str
    alternative: str
    _applied: bool = dataclasses.field(default=False, init=False, repr=False)

    def validate(self, state_model: Any) -> list[str]:
        return StateModelAdaption(state_model).alternative_resource_findings(
            self.process, self.resource, self.alternative
        )

    def warnings(self, state_model: Any) -> list[str]:
        """All resources of the alternative's Entity Type become eligible."""
        adaption = StateModelAdaption(state_model)
        alternative = adaption._resource_or_none(self.alternative)
        if alternative is None:
            return []
        peers = adaption.resources_of_entity_type(alternative.entity_type)
        if len(peers) <= 1:
            return []
        names = ", ".join(sorted(str(r.name) for r in peers))
        return [
            f"every resource of entity type {alternative.entity_type.name} becomes "
            f"an alternative: {names}"
        ]

    def apply(self, adaption: StateModelAdaption) -> None:
        if self._applied:
            return  # idempotent: this proposal is applied already
        adaption.add_alternative_resource(self.process, self.resource, self.alternative)
        self._applied = True

    def agent_findings(self, config: ScenarioConfig) -> list[str]:
        """Findings against the Agent Model: an agent must hold the alternative.

        Args:
            config: The scenario whose agents run the column.

        Returns:
            A finding when no ResourceAgent holds the alternative; else empty.
        """
        name = self.alternative.lstrip("_")
        held = any(
            name in (r.lstrip("_") for r in agent.resources)
            for agent in config.agents.resource_agents
        )
        return [] if held else [f"no resource agent holds {name!r}"]
