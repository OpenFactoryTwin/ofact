# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the export of a StateModel as Object-Centric Event Log (OCEL, ADR 0042).

The OCEL consists of a table ``orders`` and a table ``executions`` in the format the
data integration pipeline reads (e.g. ``projects/t_shirt/data/orders.xlsx``).

Usage example:
    from ofact.twin.repository_services.serialization.event_log import write_event_log

    orders_file, executions_file, event_type = write_event_log(state_model, target_dir)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd

from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.state_model.processes import ProcessExecution
    from ofact.twin.state_model.sales import Order

ORDERS_FILE = "orders.xlsx"
EXECUTIONS_FILE = "executions.xlsx"


def _name(obj: Any) -> Optional[str]:
    """Static model id without the leading underscore, else the object name."""
    if obj is None:
        return None
    static_ids = (getattr(obj, "external_identifications", None) or {}).get(
        "static_model"
    )
    if static_ids:
        return str(static_ids[0]).lstrip("_")
    return getattr(obj, "name", None)


def _part_name(part: Any) -> Optional[str]:
    """Static id of a part; a part created in a run gets its entity type and id."""
    if (getattr(part, "external_identifications", None) or {}).get("static_model"):
        return _name(part)
    return f"{_name(part.entity_type)} {part.identification}"


def default_event_type(state_model: StateModel) -> Optional[ProcessExecutionTypes]:
    """Event type of the export: ACTUAL if present, otherwise PLAN (T-0178).

    Args:
        state_model: The StateModel to export.

    Returns:
        ``ACTUAL``, ``PLAN``, or None without ProcessExecutions.
    """
    for event_type in (ProcessExecutionTypes.ACTUAL, ProcessExecutionTypes.PLAN):
        if state_model.get_process_executions_list(event_type=event_type):
            return event_type
    return None


def _execution_row(process_execution: ProcessExecution) -> dict:
    process = process_execution.process
    row = {
        "Process Execution ID": process_execution.identification,
        "Process Name": _name(process),
        "Start Time": process_execution.executed_start_time,
        "End Time": process_execution.executed_end_time,
        "Order Identifier": (
            process_execution.order.identification
            if process_execution.order is not None
            else None
        ),
        "Feature": _name(getattr(process, "feature", None)),
        "Main Resource": _name(process_execution.main_resource),
        "Origin Resource": _name(process_execution.origin),
        "Destination Resource": _name(process_execution.destination),
        "Resulting Quality": process_execution.resulting_quality,
    }
    # main resource first, then by name: the resource set has no stable order
    main = process_execution.main_resource
    resources = sorted(
        process_execution.get_resources(),
        key=lambda r: (r is not main, _name(r) or ""),
    )
    row |= {f"Resource {i}": _name(r) for i, r in enumerate(resources)}
    row |= {f"Resource Type {i}": _name(r.entity_type) for i, r in enumerate(resources)}
    row |= {
        f"Part {i}": _part_name(part)
        for i, part in enumerate(
            sorted(process_execution.get_parts(), key=lambda p: _part_name(p) or "")
        )
    }
    return row


def _order_row(order: Order) -> dict:
    product_classes = order.product_classes or []
    row = {
        "Identifier": order.identification,
        "Product Class": _name(product_classes[0]) if product_classes else None,
        "Price": order.price,
        "Customer": _name(order.customer),
        "Order Date": order.order_date,
        "Release Date": order.release_date_actual,
        "Delivery Date Requested": order.delivery_date_requested,
        "Delivery Date Planned": order.delivery_date_planned,
        "Delivery Date Actual": order.delivery_date_actual,
        "Urgent": order.urgent,
    }
    features = list(order.features_requested) + list(order.features_completed)
    row |= {f"Feature {i}": _name(feature) for i, feature in enumerate(features)}
    return row


def _ordered(table: pd.DataFrame, prefixes: tuple[str, ...]) -> pd.DataFrame:
    """Fixed columns first, then the numbered columns grouped by prefix."""

    def numbered(prefix: str) -> list[str]:
        columns = [
            c
            for c in table.columns
            if c.rsplit(" ", 1)[0] == prefix and c.rsplit(" ", 1)[-1].isdigit()
        ]
        return sorted(columns, key=lambda c: int(c.rsplit(" ", 1)[1]))

    grouped = [c for prefix in prefixes for c in numbered(prefix)]
    return table[[c for c in table.columns if c not in grouped] + grouped]


def get_event_log_tables(
    state_model: StateModel, event_type: ProcessExecutionTypes
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the OCEL tables of a StateModel.

    Args:
        state_model: The StateModel to export.
        event_type: The ProcessExecutions to export (ACTUAL or PLAN).

    Returns:
        ``(orders, executions)``; orders sorted by Identifier, executions by Start Time.
    """
    process_executions = state_model.get_process_executions_list(event_type=event_type)
    executions = pd.DataFrame([_execution_row(pe) for pe in process_executions])
    if not executions.empty:
        executions = executions.sort_values(
            ["Start Time", "Process Execution ID"], kind="stable"
        ).reset_index(drop=True)
        executions = _ordered(executions, ("Resource", "Resource Type", "Part"))
    orders = pd.DataFrame([_order_row(order) for order in state_model.get_orders()])
    if not orders.empty:
        orders = orders.sort_values("Identifier").reset_index(drop=True)
        orders = _ordered(orders, ("Feature",))
    return orders, executions


def write_event_log(
    state_model: StateModel,
    target_dir: Path,
    event_type: Optional[ProcessExecutionTypes] = None,
) -> tuple[Path, Path, ProcessExecutionTypes]:
    """Write the OCEL of a StateModel as ``orders.xlsx`` and ``executions.xlsx``.

    Args:
        state_model: The StateModel to export.
        target_dir: New folder for the two files; existing files are not overwritten.
        event_type: The ProcessExecutions to export; None uses `default_event_type`.

    Returns:
        ``(orders file, executions file, exported event type)``.

    Raises:
        ValueError: The StateModel has no ProcessExecutions.
        FileExistsError: One of the target files already exists.
    """
    event_type = event_type or default_event_type(state_model)
    if event_type is None:
        raise ValueError("The StateModel has no ProcessExecutions to export.")
    target_dir = Path(target_dir)
    orders_file = target_dir / ORDERS_FILE
    executions_file = target_dir / EXECUTIONS_FILE
    for file in (orders_file, executions_file):
        if file.exists():
            raise FileExistsError(f"{file} exists already.")
    orders, executions = get_event_log_tables(state_model, event_type)
    target_dir.mkdir(parents=True, exist_ok=True)
    orders.to_excel(orders_file, index=False)
    executions.to_excel(executions_file, index=False)
    return orders_file, executions_file, event_type
