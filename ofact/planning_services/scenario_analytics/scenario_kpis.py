# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the set of general schedule and KPI functions of Scenario Analytics.

The functions work on any StateModel (ADR 0039). Project specifics are parameters
instead of code: the reference resource types of the schedule, the shown resources
and the relevant processes; the event type selects planned or executed
ProcessExecutions.

Usage example:
    from ofact.planning_services.scenario_analytics.scenario_kpis import (
        get_schedule, get_schedule_dataframe,
    )

    schedule = get_schedule(state_model, event_type="PLAN")
    schedule_df = get_schedule_dataframe(schedule, event_type="PLAN")
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Iterable, Literal, NamedTuple, Optional

import pandas as pd

from ofact.planning_services.scenario_analytics.business_logic.schedule import (
    Schedule,
)
from ofact.planning_services.scenario_analytics.data_basis import (
    ScenarioAnalyticsDataBase,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.state_model.sales import Order

EventType = Literal["PLAN", "ACTUAL"]

logger = logging.getLogger(__name__)

_EMPTY_SCHEDULE_COLUMNS = ["resource", "order", "process", "start", "end", "duration"]


def default_reference_resource_types(
    analytics_data_basis: ScenarioAnalyticsDataBase,
) -> list[str]:
    """Resource types a schedule is built on when the project names none.

    WorkStations if the model has any; a data-driven generated model only knows
    StationaryResources, so those are used then.

    Args:
        analytics_data_basis: The data basis of the StateModel.

    Returns:
        ``["WorkStation"]`` or ``["StationaryResource"]``.
    """
    digital_twin_df = analytics_data_basis.digital_twin_df
    if (
        "Resource Type" in digital_twin_df.columns
        and (digital_twin_df["Resource Type"] == "WorkStation").any()
    ):
        return ["WorkStation"]
    return ["StationaryResource"]


def _applicable(
    configured: Optional[list[str]], available: set, what: str
) -> Optional[list[str]]:
    """*configured* if at least one entry exists in the model, otherwise None.

    A project config may name resources of another model of the same project; a
    filter that matches nothing falls back to the default (user, 2026-11-10).
    """
    if not configured:
        return None
    if not available.intersection(configured):
        logger.info("No %s of %s in the model: default used", what, configured)
        return None
    return configured


def shown_with_copies(
    shown_resources: Optional[list[str]], available: set
) -> Optional[list[str]]:
    """The shown names plus the copies of shown Resources (E-025 F24).

    A copy made by ``StateModelAdaption.duplicate_resource`` is named
    ``"<template name> (<new name>)"``; it is shown wherever its template is.

    Args:
        shown_resources: Configured names; None keeps "show all".
        available: Names of the Resources in the model.

    Returns:
        The names to show, or None.
    """
    if not shown_resources:
        return shown_resources
    listed = set(shown_resources)
    copies = [
        name
        for name in sorted(available)
        if name not in listed
        and name.endswith(")")
        and " (" in name
        and name.rsplit(" (", 1)[0] in listed
    ]
    return list(shown_resources) + copies


def get_schedule(
    state_model: StateModel,
    reference_resource_types: Optional[list[str]] = None,
    shown_resources: Optional[list[str]] = None,
    relevant_processes: Optional[list[str]] = None,
    event_type: EventType = "ACTUAL",
) -> Schedule:
    """Build the resource schedule of a StateModel.

    Args:
        state_model: The StateModel.
        reference_resource_types: Resource types the schedule refers to; None, or
            none of them in the model, takes ``default_reference_resource_types``.
        shown_resources: Names of the resources shown; None, empty or none of them
            in the model shows all.
        relevant_processes: Names of the processes considered; None, empty or none
            of them in the model takes all value-added processes.
        event_type: ``PLAN`` or ``ACTUAL`` ProcessExecutions.

    Returns:
        The schedule with its planned and parametrized schedule tables.

    Raises:
        ValueError: If *state_model* is None.
    """
    if state_model is None:
        raise ValueError("state_model is None")

    analytics_data_basis = ScenarioAnalyticsDataBase(state_model=state_model)
    schedule = Schedule(analytics_data_basis, state_model)

    digital_twin_df = analytics_data_basis.digital_twin_df
    resource_types = (
        set(digital_twin_df["Resource Type"].dropna())
        if "Resource Type" in digital_twin_df.columns
        else set()
    )
    reference_resource_types = _applicable(
        reference_resource_types, resource_types, "reference resource type"
    ) or default_reference_resource_types(analytics_data_basis)
    resource_names = {resource.name for resource in state_model.get_all_resources()}
    shown_resources = shown_with_copies(
        _applicable(shown_resources, resource_names, "shown resource"), resource_names
    )
    relevant_resources = {"resources": shown_resources} if shown_resources else {}
    value_added_processes = [
        process.name for process in state_model.get_value_added_processes()
    ]
    relevant_processes = (
        _applicable(relevant_processes, set(value_added_processes), "process")
        or value_added_processes
    )

    schedule.create_planned_schedule(reference_resource_types, relevant_resources)
    schedule.create_schedule(
        relevant_process_names=relevant_processes,
        relevant_resources=relevant_resources,
        reference_resource_types=reference_resource_types,
        second_resource_type=None,
        event_type=event_type,
    )
    return schedule


def get_schedule_dataframe(
    schedule: Optional[Schedule], event_type: EventType = "ACTUAL"
) -> pd.DataFrame:
    """The schedule as one row per ProcessExecution and reference resource.

    Args:
        schedule: The schedule of ``get_schedule``; None gives an empty frame.
        event_type: ``PLAN`` or ``ACTUAL``, as used for ``get_schedule``.

    Returns:
        Columns ``resource``, ``start``, ``end``, ``duration`` (hours), ``order`` and
        ``process`` (Process name, T-0323); rows without resource or with zero
        duration are dropped.
    """
    empty = pd.DataFrame(columns=_EMPTY_SCHEDULE_COLUMNS)
    attribute = f"_schedule_parametrized_{event_type.lower()}_df"
    df = getattr(schedule, attribute, None) if schedule is not None else None
    if not isinstance(df, pd.DataFrame) or df.empty:
        logger.info("No schedule data found (%s)", event_type)
        return empty

    try:
        result = pd.DataFrame()
        result["resource"] = df["Reference Resource Name"]
        result["start"] = pd.to_datetime(df["Start Time"])
        result["end"] = pd.to_datetime(df["End Time"])
        result["duration"] = (
            result["end"] - result["start"]
        ).dt.total_seconds() / 3600.0
        result["order"] = df["Order ID"]
        result["process"] = df["Process Name"]
    except (KeyError, TypeError, ValueError):
        logger.exception("Schedule data frame could not be built")
        return empty

    result = result.dropna(subset=["resource"])
    result = result[result["duration"] > 0].reset_index(drop=True)
    return result if not result.empty else empty


def plot_resource_schedule(
    schedule: Schedule, event_type: EventType = "ACTUAL"
) -> pd.DataFrame:
    """Plot the schedule (notebook use) and return its data frame.

    Args:
        schedule: The schedule of ``get_schedule``.
        event_type: ``PLAN`` or ``ACTUAL``.

    Returns:
        ``get_schedule_dataframe`` of the schedule.
    """
    schedule.plot_schedule(event_type=event_type, planned_resource_schedule=True)
    return get_schedule_dataframe(schedule, event_type=event_type)


def _timedelta_to_hours(value) -> float:
    """Hours of a timedelta, a dict of timedeltas or a number; 0.0 otherwise."""
    if value is None:
        return 0.0
    if isinstance(value, dict):
        return sum(_timedelta_to_hours(v) for v in value.values())
    if hasattr(value, "total_seconds"):
        return value.total_seconds() / 3600.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def get_schedule_hours_value(
    schedule: Schedule,
    aggregated: Optional[list] = None,
    event_type: EventType = "ACTUAL",
) -> tuple[float, float]:
    """Total working hours of the reference resources and their planned working time.

    Args:
        schedule: The schedule of ``get_schedule``.
        aggregated: Aggregation levels passed through; None means none.
        event_type: ``PLAN`` or ``ACTUAL``, as used for ``get_schedule``.

    Returns:
        ``(actual_hours, planned_hours)``; ``(0.0, 0.0)`` if they cannot be computed.
    """
    try:
        actual, planned = schedule.get_full_time_equivalent(
            event_type=event_type,
            planned_resource_schedule=True,
            aggregated=aggregated if aggregated is not None else [],
            show=False,
        )
    except Exception:
        logger.exception("Working hours could not be computed")
        return 0.0, 0.0
    return (
        _timedelta_to_hours(actual.get("Total")),
        _timedelta_to_hours(planned.get("Total PLAN")),
    )


def get_delivery_reliability(state_model: StateModel) -> float:
    """Delivery reliability of the Orders as share between 0.0 and 1.0.

    Args:
        state_model: The StateModel.

    Returns:
        The reliability; 0.0 if it cannot be determined.
    """
    try:
        reliability = state_model.get_delivery_reliability()
        if isinstance(reliability, dict):
            for value in reliability.values():
                try:
                    reliability = float(value)
                    break
                except (TypeError, ValueError):
                    continue
            else:
                return 0.0
        reliability = float(reliability)
        if reliability > 1.0:
            reliability /= 100.0
        return max(0.0, min(1.0, reliability))
    except Exception:
        logger.exception("Delivery reliability could not be computed")
        return 0.0


class DeliveryReliabilities(NamedTuple):
    """On-time Orders of the finished and of the relevant Orders of a period (T-0326)."""

    on_time_finished: int
    finished: int
    on_time_relevant: int
    relevant: int

    @property
    def finished_share(self) -> float:
        return self.on_time_finished / self.finished if self.finished else 0.0

    @property
    def relevant_share(self) -> float:
        return self.on_time_relevant / self.relevant if self.relevant else 0.0


def count_delivery_reliabilities(
    orders: Iterable[Order], start: datetime, end: datetime
) -> DeliveryReliabilities:
    """Count the on-time Orders of the finished and of the relevant Orders (T-0326).

    Relevant are the Orders not delivered before the period that were released
    in the period or were due by its end (user, 2026-12-05). On time: delivered,
    and not after the planned delivery date (none planned: on time once
    delivered). Finished: delivered in the period.

    Args:
        orders: The Orders of the model.
        start: Start of the period.
        end: End of the period.

    Returns:
        The counts.
    """
    on_time_finished = finished = on_time_relevant = relevant = 0
    for order in orders:
        delivered, due = order.delivery_date_actual, order.delivery_date_planned
        if delivered is not None and delivered < start:
            continue
        released = order.release_date_actual
        if not (
            (released is not None and released <= end)
            or (due is not None and due <= end)
            or (delivered is not None and delivered <= end)
        ):
            continue
        relevant += 1
        if delivered is None or delivered > end:
            continue
        finished += 1
        if due is None or delivered <= due:
            on_time_finished += 1
            on_time_relevant += 1
    return DeliveryReliabilities(on_time_finished, finished, on_time_relevant, relevant)


def get_delivery_reliabilities(state_model: StateModel) -> DeliveryReliabilities:
    """Delivery reliabilities of the model over its consideration period.

    Args:
        state_model: The StateModel.

    Returns:
        The counts; all zero if they cannot be determined.
    """
    try:
        start, end = state_model.get_consideration_period()
        return count_delivery_reliabilities(state_model.get_orders(), start, end)
    except Exception:
        logger.exception("Delivery reliabilities could not be computed")
        return DeliveryReliabilities(0, 0, 0, 0)


def get_order_finished(state_model: StateModel) -> int:
    """Number of finished Orders.

    Args:
        state_model: The StateModel.

    Returns:
        The number; 0 if it cannot be determined.
    """
    try:
        orders = state_model.get_number_of_orders_finished()
        if orders is None:
            return 0
        if isinstance(orders, dict):
            return sum(int(v) for v in orders.values() if v is not None)
        if isinstance(orders, (list, tuple)):
            return len(orders)
        return int(float(orders))
    except Exception:
        logger.exception("Finished Orders could not be counted")
        return 0


def _utilization_from_process_executions(
    state_model: StateModel, resource_names: list[str], event_type: EventType
) -> Optional[dict[str, float]]:
    """Capacity utilization per resource from the ProcessExecutions.

    Used when the AvailabilityPlans carry no time schedule (data-driven generated
    models): the utilization is the resource's occupied hours in the frames of
    its ProcessExecutions divided by the whole period from the first to the
    last ProcessExecution time of the model.

    Args:
        state_model: The StateModel.
        resource_names: Names of the resources to calculate.
        event_type: ``PLAN`` or ``ACTUAL`` ProcessExecutions.

    Returns:
        ``{resource name: share in [0, 1]}``; None without ProcessExecutions.
    """
    executions = [
        pe
        for pe in state_model.get_process_executions_list(event_type=None)
        if pe.event_type.name == event_type
    ]
    if not executions:
        return None

    occupied: dict[str, float] = {}
    starts, ends = [], []
    for pe in executions:
        start, end = pe.executed_start_time, pe.executed_end_time
        if start is None or end is None or end < start:
            continue
        starts.append(start)
        ends.append(end)
        for resource_tuple in pe.resources_used or []:
            resource = resource_tuple[0]
            if resource.name in resource_names:
                occupied[resource.name] = (
                    occupied.get(resource.name, 0.0) + (end - start).total_seconds()
                )
    if not starts:
        return None

    period = (max(ends) - min(starts)).total_seconds()
    if period <= 0:
        return None
    return {
        # percent, as ``StateModel._get_resource_capacity_utilization`` returns
        name: round(min(occupied.get(name, 0.0) / period, 1.0), 4) * 100
        for name in resource_names
    }


def create_utilization_chart(
    state_model: StateModel,
    shown_resources: Optional[list[str]] = None,
    event_type: EventType = "ACTUAL",
) -> pd.DataFrame:
    """Capacity utilization per resource for the bar chart.

    Args:
        state_model: The StateModel.
        shown_resources: Names of the resources shown; None, empty or none of them
            in the model shows all.
        event_type: ``PLAN`` or ``ACTUAL`` ProcessExecutions; used when the
            utilization comes from the ProcessExecutions because the
            AvailabilityPlans carry no time schedule.

    Returns:
        Columns ``Resource Name`` and ``Resource Capacity Utilization``.
    """
    names = [resource.name for resource in state_model.get_all_resources()]
    shown_resources = shown_with_copies(
        _applicable(shown_resources, set(names), "shown resource"), set(names)
    )
    if shown_resources:
        names = [name for name in names if name in set(shown_resources)]
    utilization = state_model.get_resource_capacity_utilization_dict(
        resource_names=names
    )

    values = [utilization[resource] for resource in utilization]
    if not any(values):
        pe_based = _utilization_from_process_executions(state_model, names, event_type)
        if pe_based is not None:
            logger.info(
                "Empty AvailabilityPlan schedules: utilization from "
                "ProcessExecutions (%s)",
                event_type,
            )
            return pd.DataFrame(
                pe_based.items(),
                columns=["Resource Name", "Resource Capacity Utilization"],
            )

    return pd.DataFrame(
        [[resource.name, value] for resource, value in utilization.items()],
        columns=["Resource Name", "Resource Capacity Utilization"],
    )
