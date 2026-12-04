# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the derivation of a default v2 scenario from a StateModel (ADR 0026 rule 2).

The default agent model has one ResourceAgent per Entity Type, holding all
resources of that Entity Type as a resource pool (ADR 0023). Covered are the
resources whose Entity Type (or super Entity Type) occurs in a Resource Group of
any Process. All other sections are the defaults of ``ScenarioConfig``: fast
profile, in-process runtime; the release criterion is ``DEFAULT_RELEASE_CRITERION``
(CONWIP with a WIP of 4, T-0281). The result is a starting point that the user edits
(scenario configurator).

Example:
    config = derive_scenario_config(state_model, "t_shirt", "../state/t_shirt.xlsx")
    config = add_resource_to_scenario(config, "screen_printer_ws", "screen_printer2_ws")
    Path("models/agents/t_shirt_v2.yaml").write_text(config.to_yaml())
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import re
from pathlib import Path
from dataclasses import replace
from datetime import datetime
from typing import Any, Optional

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig

# Release criterion of a scenario without one (T-0281, user 2026-12-01): an
# immediate release of every Order floods the run with Order Agents
DEFAULT_RELEASE_CRITERION = {"type": "CONWIP", "target_con_wip": 4}

_INVALID_NAME_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


def derive_scenario_config(
    state_model: Any,
    name: str,
    state_model_path: str,
    start: Optional[datetime] = None,
    agent_model_path: Optional[str] = None,
    base_path: Optional[Path] = None,
) -> ScenarioConfig:
    """Build a default v2 scenario for a StateModel.

    Args:
        state_model: The StateModel the scenario runs on.
        name: Scenario name.
        state_model_path: StateModel file, relative to the YAML file.
        start: Simulation start; default is the earliest ``order_date`` or
            ``release_date_planned`` of the Orders, and when the StateModel
            carries no dated Order, the ``ScenarioFrame`` default (set at
            parse time, ``datetime.now()``).
        agent_model_path: Agent model file, relative to the YAML file
            (ADR 0035). When given, the scenario **references** the agent
            model and carries no inline ``agents`` section; the file must
            already exist — write it first (e.g. via ``write_agent_model``
            from ``resource_agent_pools`` output). None keeps the inline
            section (the version-1 monolith shape, back-compat).
        base_path: Directory the agent model reference resolves against
            (the scenario YAML's future folder); pass it whenever the
            reference is not CWD-relative.

    Returns:
        A checked ``ScenarioConfig`` (ADR 0021 rules 1-3); ``resolve`` checks
        the StateModel references.

    Raises:
        ScenarioConfigError: *agent_model_path* is given and the file does
            not exist relative to *base_path*.
    """
    data = {
        "scenario": {
            "name": name,
            "state_model": state_model_path,
        },
        "release": {"criterion": dict(DEFAULT_RELEASE_CRITERION)},
    }
    anchor = start or _earliest_order_date(state_model)
    if anchor is not None:
        # no anchor: ScenarioFrame keeps its now() default; derive persists
        # the concrete value via to_dict, so saved scenarios stay reproducible
        data["scenario"]["start"] = anchor
    if agent_model_path is None:
        data["agents"] = {"resource_agents": resource_agent_pools(state_model)}
    else:
        data["scenario"]["agent_model"] = agent_model_path
    return ScenarioConfig.from_dict(data, base_path=base_path)


def add_resource_to_scenario(
    config: ScenarioConfig, source_resource: str, new_name: str
) -> ScenarioConfig:
    """Add a duplicated resource to the ResourceAgent of its source (ADR 0026 rule 5).

    Args:
        config: The scenario, possibly edited by the user.
        source_resource: Static model name of the duplicated resource.
        new_name: Static model name of the copy.

    Returns:
        The scenario with the copy in the agent entry that holds the source
        resource (its Entity Type pool); everything else unchanged.

    Raises:
        ValueError: no ResourceAgent holds the source resource, or the copy is
            already covered.
    """
    source, copy = source_resource.lstrip("_"), new_name.lstrip("_")
    agents = config.agents.resource_agents
    names = [[name.lstrip("_") for name in agent.resources] for agent in agents]
    if any(copy in resources for resources in names):
        raise ValueError(f"resource {new_name!r} already belongs to a ResourceAgent")
    index = next((i for i, rs in enumerate(names) if source in rs), None)
    if index is None:
        raise ValueError(f"no ResourceAgent holds resource {source_resource!r}")
    agent = agents[index]
    updated = replace(agent, resources=(*agent.resources, copy))
    resource_agents = (*agents[:index], updated, *agents[index + 1 :])
    return replace(
        config, agents=replace(config.agents, resource_agents=resource_agents)
    )


def resource_agent_pools(state_model: Any) -> list[dict]:
    """One ResourceAgent entry per Entity Type of the covered resources.

    Args:
        state_model: The StateModel.

    Returns:
        Entries ``{"name": ..., "resources": [...]}`` in StateModel order.
    """
    required_entity_types = _entity_types_in_resource_groups(state_model)
    pools: dict[Any, list[str]] = {}
    for resource in state_model.get_all_resources():
        entity_type = resource.entity_type
        if not (
            entity_type in required_entity_types
            or getattr(entity_type, "super_entity_type", None) in required_entity_types
        ):
            continue
        resource_name = _static_model_name(resource)
        if resource_name is None:
            continue
        names = pools.setdefault(entity_type, [])
        if resource_name not in names:
            names.append(resource_name)
    agents, used = [], set()
    for entity_type, resources in pools.items():
        agent_name = _unique(_agent_name(entity_type), used)
        agents.append({"name": agent_name, "resources": resources})
    return agents


def _entity_types_in_resource_groups(state_model: Any) -> set:
    entity_types = set()
    for process in state_model.get_all_processes():
        if getattr(process, "_resource_controller", None) is None:
            continue
        for resource_group in process.get_resource_groups():
            entity_types.update(resource_group.resources)
            entity_types.update(resource_group.main_resources)
    return entity_types


def _earliest_order_date(state_model: Any) -> Optional[datetime]:
    """Earliest ``order_date`` or ``release_date_planned`` of all Orders.

    Args:
        state_model: The StateModel.

    Returns:
        The earliest date, ``None`` when no Order carries a date.
    """
    dates = [
        date
        for order in state_model.get_orders()
        for date in (
            getattr(order, "order_date", None),
            getattr(order, "release_date_planned", None),
        )
        if date is not None
    ]
    return min(dates) if dates else None


def _static_model_name(obj: Any) -> Optional[str]:
    names = (getattr(obj, "external_identifications", None) or {}).get("static_model")
    return str(names[0]).lstrip("_") if names else None


def _agent_name(entity_type: Any) -> str:
    base = _INVALID_NAME_CHARS.sub("_", str(entity_type.name)).strip("_").lower()
    return f"{base or 'resource'}_agent"


def _unique(name: str, used: set) -> str:
    candidate, number = name, 2
    while candidate in used:
        candidate, number = f"{name}_{number}", number + 1
    used.add(candidate)
    return candidate
