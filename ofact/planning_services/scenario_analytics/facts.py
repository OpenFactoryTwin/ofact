# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the set of generic, read-only facts of a StateModel for the assistant.

The facts are small, structured numbers with units and short definitions, built on the
general Scenario Analytics functions (ADR 0039) and on the ProcessExecutions; they work
on any StateModel, nothing is project-specific (ADR 0044, T-0217).

Usage example:
    from ofact.planning_services.scenario_analytics import facts

    print(facts.kpis(state_model))
    print(facts.waiting_times(state_model)["resources"][:3])
    print(facts.compare(baseline, variant))
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from datetime import datetime
from statistics import mean
from typing import TYPE_CHECKING, Any, Optional

from ofact.planning_services.scenario_analytics import scenario_kpis
from ofact.planning_services.scenario_analytics.scenario_kpis import EventType

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel

logger = logging.getLogger(__name__)

DEFINITIONS = {
    "delivery_reliability": "Share of finished Orders delivered at or before their "
    "planned delivery date (0..1).",
    "orders_late": "Finished Orders whose actual delivery date is after the planned one.",
    "lead_time": "Time from the actual release of an Order to its actual delivery.",
    "utilization": "Share of the period in which a Resource executes ProcessExecutions "
    "(percent).",
    "waiting_time": "Time an Order waits before a ProcessExecution of a Resource: from "
    "the end of its previous ProcessExecution (or its release) to the start. High total "
    "waiting before one Resource indicates a bottleneck.",
}


def _minutes(seconds: float) -> float:
    return round(seconds / 60.0, 2)


def _iso(moment: Optional[datetime]) -> Optional[str]:
    return moment.isoformat(timespec="minutes") if moment else None


def _executions(state_model: StateModel, event_type: EventType) -> list:
    return [
        pe
        for pe in state_model.get_process_executions_list(event_type=None)
        if pe.event_type.name == event_type
        and pe.executed_start_time is not None
        and pe.executed_end_time is not None
    ]


def default_event_type(state_model: StateModel) -> EventType:
    """``ACTUAL`` if executed ProcessExecutions exist, else ``PLAN`` (as a Replay shows).

    A data-driven model may hold planned ProcessExecutions only (E-023 T-0223).
    """
    return "ACTUAL" if _executions(state_model, "ACTUAL") else "PLAN"


def kpis(state_model: StateModel) -> dict[str, Any]:
    """Order KPIs: number, finished, late, delivery reliability, lead times.

    Args:
        state_model: The StateModel (executed ProcessExecutions for actual values).

    Returns:
        Counts, ``delivery_reliability`` (0..1), lead times in minutes, the period of
        the deliveries and the definitions used.
    """
    orders = state_model.get_orders()
    finished = [o for o in orders if o.delivery_date_actual]
    late = [
        o
        for o in finished
        if o.delivery_date_planned and o.delivery_date_actual > o.delivery_date_planned
    ]
    lead_times = [
        (o.delivery_date_actual - o.release_date_actual).total_seconds()
        for o in finished
        if o.release_date_actual
    ]
    deliveries = [o.delivery_date_actual for o in finished]
    return {
        "orders": len(orders),
        "orders_finished": scenario_kpis.get_order_finished(state_model),
        "orders_open": len(orders) - len(finished),
        "orders_late": len(late),
        "delivery_reliability": round(
            scenario_kpis.get_delivery_reliability(state_model), 4
        ),
        "lead_time_mean_min": _minutes(mean(lead_times)) if lead_times else None,
        "lead_time_max_min": _minutes(max(lead_times)) if lead_times else None,
        "first_delivery": _iso(min(deliveries)) if deliveries else None,
        "last_delivery": _iso(max(deliveries)) if deliveries else None,
        "definitions": {
            key: DEFINITIONS[key]
            for key in ("delivery_reliability", "orders_late", "lead_time")
        },
    }


def utilization(
    state_model: StateModel, event_type: EventType = "ACTUAL", limit: int = 10
) -> dict[str, Any]:
    """Capacity utilization per Resource, highest first.

    Args:
        state_model: The StateModel.
        event_type: ``ACTUAL`` or ``PLAN`` ProcessExecutions (used when the
            AvailabilityPlans carry no schedule).
        limit: Number of Resources returned.

    Returns:
        ``resources``: ``[{"resource", "utilization_percent"}]``, the number of
        Resources without utilization and the definition.
    """
    chart = scenario_kpis.create_utilization_chart(state_model, event_type=event_type)
    rows = sorted(
        (
            (str(name), round(float(value), 1))
            for name, value in zip(
                chart["Resource Name"], chart["Resource Capacity Utilization"]
            )
        ),
        key=lambda row: -row[1],
    )
    used = [row for row in rows if row[1] > 0]
    return {
        "resources": [
            {"resource": name, "utilization_percent": value}
            for name, value in used[:limit]
        ],
        "resources_without_utilization": len(rows) - len(used),
        "unit": "percent",
        "definition": DEFINITIONS["utilization"],
    }


def waiting_times(
    state_model: StateModel, event_type: EventType = "ACTUAL", limit: int = 10
) -> dict[str, Any]:
    """Waiting of the Orders before the ProcessExecutions of each Resource.

    Derived from the ProcessExecutions of each Order sorted by start: the waiting
    before a ProcessExecution is the gap since the end of the Order's previous one
    (for the first one: since the Order's release); it counts for the main Resource.

    Args:
        state_model: The StateModel.
        event_type: ``ACTUAL`` or ``PLAN`` ProcessExecutions.
        limit: Number of Resources returned.

    Returns:
        ``resources``: ``[{"resource", "waits", "total_h", "mean_min", "max_min"}]``
        sorted by total waiting (bottleneck first), and the definition.
    """
    by_order = defaultdict(list)
    for pe in _executions(state_model, event_type):
        if pe.order is not None and pe.main_resource is not None:
            by_order[pe.order].append(pe)
    waits = defaultdict(list)
    for order, executions in by_order.items():
        executions.sort(key=lambda pe: pe.executed_start_time)
        previous_end = order.release_date_actual
        for pe in executions:
            if previous_end is not None:
                gap = (pe.executed_start_time - previous_end).total_seconds()
                waits[pe.main_resource.name].append(max(gap, 0.0))
            previous_end = max(
                previous_end or pe.executed_end_time, pe.executed_end_time
            )
    rows = sorted(
        (
            {
                "resource": name,
                "waits": len(values),
                "total_h": round(sum(values) / 3600.0, 2),
                "mean_min": _minutes(mean(values)),
                "max_min": _minutes(max(values)),
            }
            for name, values in waits.items()
        ),
        key=lambda row: -row["total_h"],
    )
    return {
        "resources": rows[:limit],
        "definition": DEFINITIONS["waiting_time"],
    }


def order_mix(state_model: StateModel) -> dict[str, Any]:
    """Features of the Orders and their planned delivery dates.

    Args:
        state_model: The StateModel.

    Returns:
        Number of Orders, Orders per Feature (requested or completed), the span of the
        planned delivery dates and the mean distance between them in minutes.
    """
    orders = state_model.get_orders()
    features = Counter()
    for order in orders:
        chosen = {*(order.features_requested or []), *(order.features_completed or [])}
        for feature in chosen:
            cluster = getattr(feature.feature_cluster, "name", None)
            features[f"{cluster}: {feature.name}" if cluster else feature.name] += 1
    due = sorted(o.delivery_date_planned for o in orders if o.delivery_date_planned)
    gaps = [(b - a).total_seconds() for a, b in zip(due, due[1:])]
    return {
        "orders": len(orders),
        "orders_per_feature": dict(features.most_common()),
        "first_planned_delivery": _iso(due[0]) if due else None,
        "last_planned_delivery": _iso(due[-1]) if due else None,
        "mean_planned_delivery_distance_min": _minutes(mean(gaps)) if gaps else None,
    }


def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round(b - a, 4)


def compare(
    state_model_a: StateModel,
    state_model_b: StateModel,
    event_type: EventType = "ACTUAL",
    limit: int = 5,
) -> dict[str, Any]:
    """Differences of KPIs, utilization and waiting times from A to B.

    Args:
        state_model_a: The reference (e.g. the baseline column).
        state_model_b: The compared StateModel (e.g. a variant).
        event_type: ``ACTUAL`` or ``PLAN`` for utilization and waiting times.
        limit: Number of Resources with the largest changes.

    Returns:
        ``kpis``: ``{name: {"a", "b", "delta"}}`` for the numeric KPIs, and the
        Resources with the largest change of utilization (percent points) and of
        total waiting (hours).
    """
    kpis_a, kpis_b = kpis(state_model_a), kpis(state_model_b)
    numeric = [
        key
        for key, value in kpis_a.items()
        if isinstance(value, (int, float)) and key != "definitions"
    ]

    def changes(rows_a, rows_b, key, value):
        values_a = {row[key]: row[value] for row in rows_a}
        values_b = {row[key]: row[value] for row in rows_b}
        names = set(values_a) | set(values_b)
        diffs = [
            {
                key: name,
                "a": values_a.get(name, 0.0),
                "b": values_b.get(name, 0.0),
                "delta": round(values_b.get(name, 0.0) - values_a.get(name, 0.0), 2),
            }
            for name in names
        ]
        diffs = [d for d in diffs if d["delta"]]
        return sorted(diffs, key=lambda d: -abs(d["delta"]))[:limit]

    big = 10_000
    return {
        "kpis": {
            key: {
                "a": kpis_a[key],
                "b": kpis_b[key],
                "delta": _delta(kpis_a[key], kpis_b[key]),
            }
            for key in numeric
        },
        "utilization_changes_percent_points": changes(
            utilization(state_model_a, event_type, limit=big)["resources"],
            utilization(state_model_b, event_type, limit=big)["resources"],
            "resource",
            "utilization_percent",
        ),
        "waiting_changes_h": changes(
            waiting_times(state_model_a, event_type, limit=big)["resources"],
            waiting_times(state_model_b, event_type, limit=big)["resources"],
            "resource",
            "total_h",
        ),
    }
