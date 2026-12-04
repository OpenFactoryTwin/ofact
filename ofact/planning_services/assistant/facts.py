# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the set of read-only fact tools of the assistant (ADR 0044, T-0217).

Each tool takes the label of a StateModel (e.g. a Scenario Analytics column) and
returns small structured facts from ``scenario_analytics.facts``. Where the labelled
StateModels come from is a callable, so the column registry (T-0218) can be plugged in.

Usage example:
    registry = ToolRegistry()
    register_fact_tools(registry, lambda: {"baseline": state_model})
    registry.call(ToolCall("c1", "kpis", {"column": "baseline"}))
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional

from ofact.cross_cutting.llm.model import Tool
from ofact.cross_cutting.llm.registry import ToolRegistry
from ofact.planning_services.scenario_analytics import facts

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel

StateModels = Callable[[], dict[str, "StateModel"]]

_COLUMN = {
    "type": "string",
    "description": "Label of the StateModel / scenario column, see list_columns.",
}
_EVENT_TYPE = {
    "type": "string",
    "enum": ["ACTUAL", "PLAN"],
    "description": "Executed (ACTUAL) or planned (PLAN) ProcessExecutions; default: "
    "ACTUAL if the column has executed ones, else PLAN (e.g. a Replay of planned data).",
}
_LIMIT = {"type": "integer", "description": "Number of Resources (default 10)."}


def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required}


TOOLS = {
    "list_columns": Tool(
        "list_columns",
        "List the scenario columns (labels) facts can be read of, with their status "
        "where known (done / running / queued / failed).",
        _schema({}, []),
    ),
    "kpis": Tool(
        "kpis",
        "Order KPIs of a column: Orders, finished, open, late, delivery reliability, "
        "lead times (minutes), with definitions.",
        _schema({"column": _COLUMN}, ["column"]),
    ),
    "utilization": Tool(
        "utilization",
        "Capacity utilization per Resource of a column in percent, highest first.",
        _schema(
            {"column": _COLUMN, "event_type": _EVENT_TYPE, "limit": _LIMIT}, ["column"]
        ),
    ),
    "waiting_times": Tool(
        "waiting_times",
        "Waiting of the Orders before each Resource of a column (hours / minutes), "
        "largest total first; a high total indicates a bottleneck.",
        _schema(
            {"column": _COLUMN, "event_type": _EVENT_TYPE, "limit": _LIMIT}, ["column"]
        ),
    ),
    "order_mix": Tool(
        "order_mix",
        "Orders per Feature and the planned delivery dates of a column.",
        _schema({"column": _COLUMN}, ["column"]),
    ),
    "compare": Tool(
        "compare",
        "Differences from column_a to column_b: KPIs (a, b, delta) and the Resources "
        "with the largest change of utilization and waiting.",
        _schema(
            {"column_a": _COLUMN, "column_b": _COLUMN, "event_type": _EVENT_TYPE},
            ["column_a", "column_b"],
        ),
    ),
}


Overview = Callable[[], list[dict]]


def _resolve(
    state_models: StateModels, column: str, overview: Optional[Overview] = None
) -> "StateModel":
    available = state_models()
    if column in available:
        return available[column]
    status = next(
        (
            c.get("status")
            for c in (overview() if overview else [])
            if c.get("column") == column
        ),
        None,
    )
    if status is not None:
        raise KeyError(
            f"column '{column}' has no results yet (status: {status}); "
            f"finished columns: {sorted(available) or 'none'}"
        )
    raise KeyError(
        f"unknown column '{column}'; available: {sorted(available) or 'none'}"
    )


def _with_event_type(function, state_model, event_type, limit) -> dict:
    """Call a fact function with the given or the column's default event type."""
    used = event_type or facts.default_event_type(state_model)
    return {"event_type": used, **function(state_model, used, limit)}


def register_fact_tools(
    registry: ToolRegistry,
    state_models: StateModels,
    overview: Optional[Overview] = None,
) -> None:
    """Register the read-only fact tools on the labelled StateModels.

    Args:
        registry: The assistant's tool registry.
        state_models: Returns ``{label: StateModel}`` of the finished columns.
        overview: Optional; returns every column with its status (``list_columns``).
    """

    def handlers() -> dict[str, Callable[..., Any]]:
        def resolve(column: str) -> "StateModel":
            return _resolve(state_models, column, overview)

        return {
            "list_columns": overview or (lambda: sorted(state_models())),
            "kpis": lambda column: facts.kpis(resolve(column)),
            "utilization": lambda column, event_type=None, limit=10: _with_event_type(
                facts.utilization, resolve(column), event_type, int(limit)
            ),
            "waiting_times": lambda column, event_type=None, limit=10: _with_event_type(
                facts.waiting_times, resolve(column), event_type, int(limit)
            ),
            "order_mix": lambda column: facts.order_mix(resolve(column)),
            "compare": lambda column_a, column_b, event_type=None: facts.compare(
                resolve(column_a),
                resolve(column_b),
                event_type or facts.default_event_type(resolve(column_a)),
            ),
        }

    for name, handler in handlers().items():
        registry.register(TOOLS[name], handler)
