# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the set of static State Model views of the Step Results modal.

Only static elements of the State Model are shown (user, 2026-12-02): the
resources, processes and orders of the model and plausibility checks of its
structure — no ProcessExecutions and no actual dates.

Usage example:
    from ofact_ui.modules.data_driven_model_generation.utils import state_model_views

    state_model_views.overview(state_model)  # DataFrame: area, element, count
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

import pandas as pd

# attributes of a process time model that are no parameters
_NO_PARAMETER = {"identification", "next_id", "version", "external_identifications"}


def _names(objects: Iterable[Any]) -> list[str]:
    """Names of objects; nested tuples / lists (alternatives) are flattened."""
    names: list[str] = []
    for obj in objects or []:
        if isinstance(obj, (tuple, list)):
            names.extend(_names(obj))
        elif obj is not None:
            names.append(str(getattr(obj, "name", obj)))
    return names


def _entity_type_name(obj: Any) -> str:
    entity_type = getattr(obj, "entity_type", None)
    return str(getattr(entity_type, "name", "")) if entity_type is not None else ""


def _date(value: Any) -> str:
    """A planned date as text (empty when not set)."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(value)


def _resource_type_names(process: Any) -> list[str]:
    try:
        return _names(process.get_possible_resource_entity_types())
    except Exception:  # noqa: BLE001 — a view never fails on one process
        return []


def overview(state_model: Any) -> pd.DataFrame:
    """Number of static elements per area of the State Model.

    Args:
        state_model: The generated State Model.

    Returns:
        Columns ``area``, ``element``, ``count``.
    """
    rows = [
        ("Resources", "Work stations", state_model.get_work_stations()),
        ("Resources", "Warehouses", state_model.get_warehouses()),
        ("Resources", "Storages", state_model.get_storages()),
        ("Resources", "Conveyor belts", state_model.get_conveyor_belts()),
        (
            "Resources",
            "Active moving resources",
            state_model.get_active_moving_resources(),
        ),
        (
            "Resources",
            "Passive moving resources",
            state_model.get_passive_moving_resources(),
        ),
        ("Entities", "Entity types", state_model.get_entity_types()),
        ("Entities", "Part types", state_model.get_part_types()),
        ("Entities", "Parts", state_model.get_parts()),
        ("Processes", "Value added processes", state_model.get_value_added_processes()),
        ("Processes", "Other processes", state_model.get_processes()),
        ("Sales", "Orders", state_model.get_orders()),
        ("Sales", "Customers", state_model.get_customers()),
        ("Sales", "Features", state_model.get_features()),
    ]
    return pd.DataFrame(
        [
            {"area": area, "element": element, "count": len(objects or [])}
            for area, element, objects in rows
        ]
    )


def resources(state_model: Any) -> pd.DataFrame:
    """The resources of the State Model with their place and processes.

    Args:
        state_model: The generated State Model.

    Returns:
        One row per resource: name, class, mobility, entity type, situated in,
        capacity and the number of processes its entity type can perform.
    """
    processes_per_type: Counter = Counter()
    for process in state_model.get_all_processes():
        for type_name in set(_resource_type_names(process)):
            processes_per_type[type_name] += 1
    stationary = {id(r) for r in state_model.get_stationary_resources()}
    rows = []
    for resource in state_model.get_all_resources():
        type_name = _entity_type_name(resource)
        situated_in = getattr(resource, "situated_in", None)
        rows.append(
            {
                "name": getattr(resource, "name", ""),
                "class": type(resource).__name__,
                "mobility": "stationary" if id(resource) in stationary else "moving",
                "entity type": type_name,
                "situated in": getattr(situated_in, "name", "") if situated_in else "",
                "capacity": getattr(resource, "capacity", None),
                "processes": processes_per_type.get(type_name, 0),
            }
        )
    return pd.DataFrame(rows)


def parts(state_model: Any) -> pd.DataFrame:
    """The parts of the State Model, summarized per entity type.

    Args:
        state_model: The generated State Model.

    Returns:
        One row per entity type: entity type and number of parts, sorted by
        entity type.
    """
    counts = Counter(_entity_type_name(part) for part in state_model.get_parts())
    return pd.DataFrame(
        [
            {"entity type": type_name, "parts": count}
            for type_name, count in sorted(counts.items())
        ],
        columns=["entity type", "parts"],
    )


def _time_model(process: Any) -> tuple[str, str]:
    """Kind and parameters of a process time model, e.g. ``("Normal", "mue=300")``."""
    try:
        model = process.get_process_time_model()
    except Exception:  # noqa: BLE001 — a view never fails on one process
        model = None
    if model is None:
        return "", ""
    kind = type(model).__name__
    for affix in ("Simple", "DistributedProcessTimeModel", "ProcessTimeModel"):
        kind = kind.replace(affix, "")
    parameters = [
        f"{name}={value}"
        for name, value in vars(model).items()
        if not name.startswith("_")
        and name not in _NO_PARAMETER
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    ]
    return kind or type(model).__name__, ", ".join(parameters)


def processes(state_model: Any) -> pd.DataFrame:
    """The processes of the State Model with their time model and resources.

    Args:
        state_model: The generated State Model.

    Returns:
        One row per process: name, kind, feature, time model, its parameters
        and the resource entity types that can perform it.
    """
    value_added = {id(p) for p in state_model.get_value_added_processes()}
    rows = []
    for process in state_model.get_all_processes():
        kind, parameters = _time_model(process)
        feature = getattr(process, "feature", None)
        rows.append(
            {
                "name": getattr(process, "name", ""),
                "kind": "value added" if id(process) in value_added else "other",
                "feature": getattr(feature, "name", "") if feature else "",
                "time model": kind,
                "parameters": parameters,
                "resource types": ", ".join(sorted(set(_resource_type_names(process)))),
            }
        )
    return pd.DataFrame(rows)


def orders(state_model: Any) -> pd.DataFrame:
    """The orders of the State Model with their planned dates (no actual ones).

    Args:
        state_model: The generated State Model.

    Returns:
        One row per order: identifier, customer, products, requested
        features, order date and the planned dates.
    """
    rows = []
    for order in state_model.get_orders():
        customer = getattr(order, "customer", None)
        rows.append(
            {
                "order": getattr(order, "identifier", None)
                or getattr(order, "identification", ""),
                "customer": getattr(customer, "name", "") if customer else "",
                "products": ", ".join(_names(getattr(order, "product_classes", []))),
                "features requested": len(
                    getattr(order, "features_requested", []) or []
                ),
                "urgent": bool(getattr(order, "urgent", False)),
                "order date": _date(getattr(order, "order_date", None)),
                "release planned": _date(getattr(order, "release_date_planned", None)),
                "delivery requested": _date(
                    getattr(order, "delivery_date_requested", None)
                ),
                "delivery planned": _date(
                    getattr(order, "delivery_date_planned", None)
                ),
            }
        )
    return pd.DataFrame(rows)


def checks(state_model: Any) -> pd.DataFrame:
    """Plausibility checks of the static structure of the State Model.

    Args:
        state_model: The generated State Model.

    Returns:
        Columns ``check``, ``element``, ``note``; one row "All checks passed"
        when nothing is found.
    """
    findings: list[dict] = []

    def add(check: str, element: str, note: str) -> None:
        findings.append({"check": check, "element": element, "note": note})

    all_processes = state_model.get_all_processes()
    used_types = {name for p in all_processes for name in _resource_type_names(p)}
    model_types = {_entity_type_name(r) for r in state_model.get_all_resources()}

    # storages are places inside other resources, not process performers
    storages = {id(s) for s in state_model.get_storages()}
    for resource in state_model.get_all_resources():
        if id(resource) in storages:
            continue
        if _entity_type_name(resource) not in used_types:
            add(
                "Resource without process",
                getattr(resource, "name", ""),
                f"no process names its entity type '{_entity_type_name(resource)}'",
            )

    for process in all_processes:
        types = set(_resource_type_names(process))
        missing = sorted(types - model_types)
        if types and not types & model_types:
            add(
                "Process without resource",
                getattr(process, "name", ""),
                f"no resource of the types {', '.join(missing)}",
            )

    for process in state_model.get_value_added_processes():
        if getattr(process, "feature", None) is None:
            add("Value added process without feature", getattr(process, "name", ""), "")

    for order in state_model.get_orders():
        if not getattr(order, "features_requested", None):
            add(
                "Order without features",
                str(
                    getattr(order, "identifier", "")
                    or getattr(order, "identification", "")
                ),
                "",
            )

    # the same name at different places is a modelling choice (e.g. a storage
    # per station); the same name at the same place is ambiguous
    counts = Counter(
        (
            getattr(r, "name", ""),
            getattr(getattr(r, "situated_in", None), "name", "") or "",
        )
        for r in state_model.get_all_resources()
    )
    for (name, place), count in sorted(counts.items()):
        if count > 1:
            add(
                "Resource name used more than once",
                name,
                f"{count} resources" + (f" in {place}" if place else ""),
            )

    if not findings:
        add("All checks passed", "", "")
    return pd.DataFrame(findings)


# result key -> view of the Step Results modal (State Model tab)
VIEWS = {
    "sm::summary": overview,
    "sm::resources": resources,
    "sm::processes": processes,
    "sm::orders": orders,
    "sm::checks": checks,
}
