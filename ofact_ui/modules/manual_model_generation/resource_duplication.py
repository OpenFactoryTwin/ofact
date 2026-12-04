# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the pure resource duplication logic (T-0139, E-018).

The "duplicate resource" dialog moved to the Resource Area of the Scenario
Analytics Scenario Creation card (user decision); the UI part is
``scenario_analytics.layouts.resource_duplication``. This module keeps the
pure helpers both pages share: the resource / process options, the
duplication bookkeeping per StateModel object, and the "Save as variant"
write paths (thin variant on a reference-form baseline, version-1 monolith
fallback, derived fallback; ADR 0026 rule 6, ADR 0035 §3).

Usage example:
    from ofact_ui.modules.manual_model_generation.resource_duplication import (
        save_variant,
    )

    static_path, yaml_path = save_variant(
        state_model, project_dir, "t_shirt", "two_printers", [("a", "b")]
    )
"""

from __future__ import annotations

import tempfile
import weakref
from pathlib import Path
from typing import Any, Optional

from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.default_scenario import (
    add_resource_to_scenario,
    derive_scenario_config,
)
from ofact.twin.agent_control_v2.config.scenario_config import (
    FailureSettings,
    ScenarioConfig,
    ScenarioConfigError,
    write_agent_model,
)

# ── Pure logic ────────────────────────────────────────────────────────────────

# duplications since the model was loaded, per StateModel object (one current
# StateModel per process, ADR 0026 rule 7); weak keys: an entry ends with its model,
# a later model never inherits it through a reused id (T-0314)
_DUPLICATIONS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def duplications_of(state_model: Any) -> list[tuple[str, str]]:
    """``(source_resource, new_name)`` pairs applied to this StateModel object."""
    return _DUPLICATIONS.setdefault(state_model, [])


def duplicate(state_model: Any, source: str, new_name: str, processes=None) -> None:
    """Apply one duplication on the model and record it (ADR 0026 rule 4).

    The pure core the Scenario Analytics duplication card uses; raises
    :class:`ValueError` when the adaption refuses the duplication.

    Args:
        state_model: The StateModel to adapt (mutated in place).
        source: Static name of the source resource.
        new_name: Name of the copy.
        processes: Static names of the Processes to bind the copy into;
            ``None`` binds it like the source.
    """
    StateModelAdaption(state_model).duplicate_resource(source, new_name, processes)
    duplications_of(state_model).append((source, new_name))


def _static_name(obj: Any) -> Optional[str]:
    names = (getattr(obj, "external_identifications", None) or {}).get("static_model")
    return str(names[0]).lstrip("_") if names else None


def resource_options(state_model: Any) -> list[dict]:
    """Dropdown options of the resources (static model names)."""
    names = sorted({_static_name(r) for r in state_model.get_all_resources()} - {None})
    return [{"label": name, "value": name} for name in names]


def entity_type_options(state_model: Any) -> list[dict]:
    """Entity Types a new resource without template can have (ADR 0043).

    Those named in a Resource Group whose resources are all plain stationary
    resources (work stations and storages need a template).
    """
    from ofact.twin.state_model.entities import StationaryResource

    adaption = StateModelAdaption(state_model)
    in_groups = {
        entity_type
        for process in state_model.get_all_processes()
        for group in process.get_resource_groups()
        for entity_type in group.resources
    }
    names = {
        _static_name(entity_type)
        for entity_type in in_groups
        if all(
            type(r) is StationaryResource
            for r in adaption.resources_of_entity_type(entity_type)
        )
        and adaption.resources_of_entity_type(entity_type)
    }
    return [{"label": name, "value": name} for name in sorted(names - {None})]


def availability_plan_options(state_model: Any) -> list[dict]:
    """Dropdown options of the Availability Plans (static model names)."""
    names = {
        _static_name(plan) for plan in state_model.get_availability_plans() if plan
    }
    return [{"label": name, "value": name} for name in sorted(names - {None})]


def entity_type_process_options(state_model: Any, entity_type: str) -> list[dict]:
    """Processes whose Resource Groups hold the Entity Type (main or further)."""
    match = next(
        (e for e in state_model.get_entity_types() if _static_name(e) == entity_type),
        None,
    )
    if match is None:
        return []
    names = set(StateModelAdaption(state_model).processes_of_entity_type(match))
    return [{"label": name, "value": name} for name in sorted(names - {None})]


def apply_new_resource(state_model: Any, proposal: Any) -> list[str]:
    """Validate and apply a ``NewResourceProposal`` and record it for saving.

    The resource is recorded like a duplication ``(pool peer, new name)`` so that
    ``save_variant`` adds it to the ResourceAgent pool of its Entity Type.

    Returns:
        The validation findings; empty if the proposal was applied.
    """
    findings = proposal.validate(state_model)
    if findings:
        return findings
    proposal.apply(StateModelAdaption(state_model))
    peer = proposal.pool_peer
    if peer:
        duplications_of(state_model).append((peer.lstrip("_"), proposal.name))
    return []


def process_options(state_model: Any, source_resource: str) -> list[dict]:
    """Processes whose Transition Model lists the source resource."""
    resource = next(
        (
            r
            for r in state_model.get_all_resources()
            if _static_name(r) == source_resource
        ),
        None,
    )
    if resource is None:
        return []
    names = set()
    for process in state_model.get_all_processes():
        transition_model = process.get_transition_model()
        if transition_model is not None and (
            resource in transition_model.possible_origins
            or resource in transition_model.possible_destinations
        ):
            names.add(_static_name(process))
    return [{"label": name, "value": name} for name in sorted(names - {None})]


def _baseline_scenario(project_dir: Path, base_name: str) -> Optional[ScenarioConfig]:
    """The reference-form baseline scenario owning the static model, if any.

    ADR 0035: a scenario in ``models/scenarios/`` references its Static
    State Model; the baseline of a variant is the scenario whose
    ``state_model`` is ``<base_name>.xlsx``.

    Args:
        project_dir: Scenario folder (holds ``models/scenarios``).
        base_name: Name of the baseline Static State Model.

    Returns:
        The baseline ``ScenarioConfig`` or None when no scenario file
        matches (monolith or derivation path takes over).
    """
    scenarios_dir = project_dir / "models" / "scenarios"
    if not scenarios_dir.is_dir():
        return None
    for path in sorted([*scenarios_dir.glob("*.yaml"), *scenarios_dir.glob("*.yml")]):
        try:
            config = ScenarioConfig.from_file(path)
        except ScenarioConfigError:
            continue
        if Path(config.scenario.state_model).name == f"{base_name}.xlsx":
            return config
    return None


def save_variant(
    state_model: Any,
    project_dir: Path,
    base_name: str,
    variant: str,
    duplications: list[tuple[str, str]],
    *,
    model_changed: bool = False,
    failures: Optional[FailureSettings] = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Save a thin scenario variant ``<base>_<variant>`` (ADR 0035 §3).

    The variant scenario lands in ``models/scenarios/`` and references the
    two base models. Only what changed is written:

    - a new Static State Model ``models/state/<name>.xlsx`` when the model
      was adapted (duplications), else the baseline state file is the
      variant's backbone (returned as the static path);
    - a new agent model ``models/agents/<name>_agents_v2.yaml`` when the
      pool structure changed (a duplicated resource held by a
      ResourceAgent), else the baseline's agent model reference is reused;
    - the baseline files stay untouched.

    A version-1 monolith baseline (``models/agents/<base>_v2.yaml``) keeps
    the old behaviour: full monolith copy in ``models/agents/`` (fallback).
    Without any baseline the agent model is derived from the adapted model.

    Args:
        state_model: The adapted StateModel.
        project_dir: Scenario folder (holds ``models/state``,
            ``models/agents`` and ``models/scenarios``).
        base_name: Name of the baseline Static State Model.
        variant: Variant suffix.
        duplications: ``(source_resource, new_name)`` pairs since the
            baseline.
        model_changed: the model was adapted in another way (e.g. failure
            models, ADR 0036), so a new Static State Model is written even
            without duplications.
        failures: resource failure settings written as ``engine.failures``;
            None keeps the baseline's settings.
        overwrite: Replace already existing files of this variant name
            instead of refusing them; the "Save scenario" button of the
            Scenario Creation card re-saves its column (E-021 Step 2).

    Returns:
        ``(static_state_model_path, scenario_yaml_path)``; the static path
        is the file the (possibly unchanged) model is backed by.

    Raises:
        ValueError: empty variant name, the variant files already exist
            (unless ``overwrite``), or the baseline Static State Model is
            missing.
    """
    variant = variant.strip()
    if not variant:
        raise ValueError("Enter a variant name first.")
    name = f"{base_name}_{variant}"
    models = project_dir / "models"

    baseline = _baseline_scenario(project_dir, base_name)
    monolith_baseline = models / "agents" / f"{base_name}_v2.yaml"
    if baseline is not None:
        return _save_thin_variant(
            state_model,
            baseline,
            models,
            name,
            base_name,
            duplications,
            model_changed,
            failures,
            overwrite,
        )
    if monolith_baseline.exists():
        return _save_monolith_variant(
            state_model,
            monolith_baseline,
            project_dir,
            name,
            duplications,
            failures,
            overwrite,
        )
    return _save_derived_variant(
        state_model, models, name, base_name, duplications, failures, overwrite
    )


def _with_failures(data: dict, failures: Optional[FailureSettings]) -> dict:
    """Scenario data with ``engine.failures`` set, if failure settings are given."""
    if failures is None:
        return data
    engine = dict(data.get("engine") or {})
    engine["failures"] = {"enabled": failures.enabled, "seed": failures.seed}
    return dict(data, engine=engine)


def _variant_targets_exist(models: Path, name: str) -> bool:
    """True when any file of the variant name already exists."""
    return any(
        path.exists()
        for path in (
            models / "scenarios" / f"{name}.yaml",
            models / "agents" / f"{name}_agents_v2.yaml",
            models / "state" / f"{name}.xlsx",
            models / "agents" / f"{name}_v2.yaml",
        )
    )


def _save_thin_variant(
    state_model: Any,
    baseline: ScenarioConfig,
    models: Path,
    name: str,
    base_name: str,
    duplications: list[tuple[str, str]],
    model_changed: bool = False,
    failures: Optional[FailureSettings] = None,
    overwrite: bool = False,
) -> tuple[Optional[Path], Path]:
    """Thin variant on a reference-form baseline: only what changed is new."""
    if not overwrite and _variant_targets_exist(models, name):
        raise ValueError(f"Variant {name!r} already exists.")

    data = _with_failures(baseline.to_dict(), failures)  # no inline agents section
    data["scenario"] = dict(data["scenario"], name=name)

    held = [
        (source, copy)
        for source, copy in duplications
        if _held_by_an_agent(baseline, source)
    ]
    if held:
        # pool structure changed: a new agent model file carries the copies
        config = baseline
        for source, copy in held:
            config = add_resource_to_scenario(config, source, copy)
        agents_path = models / "agents" / f"{name}_agents_v2.yaml"
        write_agent_model(config.agents, agents_path)
        data["scenario"]["agent_model"] = f"../agents/{agents_path.name}"

    static_path: Optional[Path] = None
    if duplications or model_changed:
        static_path = models / "state" / f"{name}.xlsx"
        static_path.parent.mkdir(parents=True, exist_ok=True)
        _export_static(state_model, static_path)
        data["scenario"]["state_model"] = f"../state/{static_path.name}"
    else:
        # unchanged model: the baseline state reference stays; the file the
        # current model is backed by resolves against the scenarios folder
        static_path = (models / "state" / f"{base_name}.xlsx").resolve()
        if not static_path.is_file():
            raise ValueError(
                f"the baseline Static State Model is missing: {static_path.name}"
            )

    scenario_path = models / "scenarios" / f"{name}.yaml"
    scenario_path.parent.mkdir(parents=True, exist_ok=True)
    config = ScenarioConfig.from_dict(data, base_path=scenario_path.parent)
    config.resolve(state_model)
    scenario_path.write_text(config.to_yaml(), encoding="utf-8")
    return static_path, scenario_path


def _save_monolith_variant(
    state_model: Any,
    base_yaml: Path,
    project_dir: Path,
    name: str,
    duplications: list[tuple[str, str]],
    failures: Optional[FailureSettings] = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Version-1 monolith fallback: the variant keeps the old shape."""
    models = project_dir / "models"
    static_path = models / "state" / f"{name}.xlsx"
    yaml_path = models / "agents" / f"{name}_v2.yaml"
    if not overwrite and (static_path.exists() or yaml_path.exists()):
        raise ValueError(f"Variant {name!r} already exists.")

    config = ScenarioConfig.from_file(base_yaml)
    for source, copy in duplications:
        if _held_by_an_agent(config, source):
            config = add_resource_to_scenario(config, source, copy)
        # a copy of a resource without agent (e.g. a Storage) stays without agent (E-018 Q15)
    config = ScenarioConfig.from_dict(
        _with_failures(config.to_dict(), failures)
        | {
            "scenario": config.to_dict()["scenario"]
            | {"name": name, "state_model": f"../state/{name}.xlsx"}
        }
    )
    config.resolve(state_model)

    static_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    _export_static(state_model, static_path)
    yaml_path.write_text(config.to_yaml(), encoding="utf-8")
    return static_path, yaml_path


def _save_derived_variant(
    state_model: Any,
    models: Path,
    name: str,
    base_name: str,
    duplications: list[tuple[str, str]],
    failures: Optional[FailureSettings] = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """No baseline: derive the agent model, write the split pair."""
    if not overwrite and _variant_targets_exist(models, name):
        raise ValueError(f"Variant {name!r} already exists.")

    static_path = models / "state" / f"{name}.xlsx"
    static_path.parent.mkdir(parents=True, exist_ok=True)
    _export_static(state_model, static_path)

    # the derivation covers the copies (they are in their pools already)
    config = derive_scenario_config(state_model, name, f"../state/{static_path.name}")
    agents_path = models / "agents" / f"{name}_agents_v2.yaml"
    agents_path.parent.mkdir(parents=True, exist_ok=True)
    write_agent_model(config.agents, agents_path)

    scenario_path = models / "scenarios" / f"{name}.yaml"
    scenario_path.parent.mkdir(parents=True, exist_ok=True)
    data = _with_failures(config.to_dict(), failures)
    data["scenario"] = dict(
        data["scenario"], agent_model=f"../agents/{agents_path.name}"
    )
    data.pop("agents", None)
    scenario = ScenarioConfig.from_dict(data, base_path=scenario_path.parent)
    scenario.resolve(state_model)
    scenario_path.write_text(scenario.to_yaml(), encoding="utf-8")
    return static_path, scenario_path


def _held_by_an_agent(config: ScenarioConfig, resource: str) -> bool:
    """True if a ResourceAgent of the scenario holds the resource."""
    name = resource.lstrip("_")
    return any(
        name in (r.lstrip("_") for r in agent.resources)
        for agent in config.agents.resource_agents
    )


def _export_static(state_model: Any, target: Path) -> None:
    """Export via a pickle copy: the xlsx serialization mutates its model."""
    from ofact.twin.repository_services.persistence import serialize_state_model
    from ofact.twin.state_model.model import StateModel

    with tempfile.TemporaryDirectory() as tmp_dir:
        backup = Path(tmp_dir) / "export_source.pkl"
        state_model.to_pickle(backup)
        serialize_state_model(
            state_model=StateModel.from_pickle(backup),
            target_file_path=target,
            serialization_required=True,
            dynamics=False,
        )


# ── Column save: the new models of a scenario (T-0290 step 1c) ──────────────


def variant_name(base_name: str, scenario: str) -> str:
    """Name of a model created for *scenario* from *base_name*.

    A base that already is this scenario's model (an opened scenario saved
    again) keeps its name instead of growing ``_<scenario>`` per save.

    Args:
        base_name: Stem of the model the column started from.
        scenario: Scenario name.

    Returns:
        ``<base>_<scenario>``, or *base_name* when it already ends with it.
    """
    suffix = f"_{scenario}"
    return base_name if base_name.endswith(suffix) else f"{base_name}{suffix}"


def save_column_state_model(
    state_model: Any, project_dir: Path, base_name: str, scenario: str
) -> Path:
    """Write the changed State Model of a scenario column.

    Args:
        state_model: The column's changed StateModel.
        project_dir: Project folder (holds ``models/state``).
        base_name: Stem of the State Model the column started from.
        scenario: Scenario name.

    Returns:
        The written ``models/state/<variant name>.xlsx`` (replaced if present).
    """
    target = (
        project_dir / "models" / "state" / f"{variant_name(base_name, scenario)}.xlsx"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    _export_static(state_model, target)
    return target


def agents_with_duplications(
    agent_content: Optional[dict], duplications: list[tuple[str, str]]
) -> Optional[dict]:
    """The agent model extended by the duplicated resources an agent holds.

    A copy of a resource held by a ResourceAgent joins that agent's pool
    (ADR 0035 §3); copies without agent stay without (E-018 Q15).

    Args:
        agent_content: The agent model mapping (``order_pool`` +
            ``resource_agents``) or a monolith with an ``agents`` section.
        duplications: ``(source_resource, new_name)`` pairs of the column.

    Returns:
        The extended agents mapping, or None when no pool changes.
    """
    if not agent_content or not duplications:
        return None
    bare = "resource_agents" in agent_content
    agents = agent_content if bare else (agent_content.get("agents") or {})
    config = ScenarioConfig.from_dict(
        {
            "scenario": {"name": "pool", "state_model": "pool.xlsx"},
            "release": {"criterion": {"type": "CONWIP", "target_con_wip": 1}},
            "agents": agents,
        }
    )
    held = [(s, c) for s, c in duplications if _held_by_an_agent(config, s)]
    if not held:
        return None
    for source, copy in held:
        config = add_resource_to_scenario(config, source, copy)
    return config.to_dict()["agents"]
