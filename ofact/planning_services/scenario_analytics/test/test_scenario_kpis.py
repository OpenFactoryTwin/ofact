# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite of the Scenario Analytics schedule / KPI functions.

Golden values of today's t_shirt project functions (E-022 T-0180) on a model with
executed ProcessExecutions (``t_shirt_factory_S4``) and a data-driven generated model
with planned ones only (``generated_model``). The functions move to ofact in T-0181;
these values must not change. The pandas-3 fix of ``schedule.py`` (E-022) turned the
recorded defects (resource ids, zero working hours) into names and real hours.

Usage example:
    pytest -q ofact/planning_services/scenario_analytics/test/test_scenario_kpis.py
"""

import contextlib
import io
from pathlib import Path

import pytest

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.planning_services.scenario_analytics import scenario_kpis
from ofact.planning_services.scenario_analytics.data_basis import (
    ScenarioAnalyticsDataBase,
)

_DATA = Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "data"
# frozen copy: Model Generation runs in the UI overwrite models/state (T-0329)
_FROZEN = Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "test_data"

# Shown resources of the t_shirt project config (ADR 0039 §2)
_T_SHIRT_SHOWN = [
    "Black T Shirt",
    "White T Shirt",
    "White Color",
    "Bright Color",
    "Screen Printer",
    "Direct to Garment Printer",
    "Label Attacher",
    "Main Warehouse",
    *(f"Main Part AGV {i}" for i in range(6)),
]

_GOLDEN = {
    "t_shirt_factory_S4": {
        "event_type": "ACTUAL",
        "schedule_rows": 60,
        "schedule_hours": 5.466667,
        "schedule_resources": [
            "Direct to Garment Printer",
            "Label Attacher",
            "Screen Printer",
        ],
        "working_hours": (5.466667, 0.0),
        "delivery_reliability": 1.0,
        "orders_finished": 20,
        "utilization_rows": 32,
        "utilization_sum": 408.0,
    },
    # updated 2026-12-04 (user decision): generated_model.pkl of 2026-11-21 holds the
    # AGVs as moving resources, the schedule shows the stationary ones only
    "generated_model": {
        "event_type": "PLAN",
        "schedule_rows": 120,
        "schedule_hours": 6.802778,
        "schedule_resources": [
            "dtg_printer_ws_sr name",
            "label_attacher_ws_sr name",
            "main_warehouse_w_sr name",
            "screen_printer_ws_sr name",
        ],
        "working_hours": (6.802778, 0.0),
        "delivery_reliability": 1.0,
        "orders_finished": 20,
        "utilization_rows": 17,
        "utilization_sum": 0.0,
    },
}


@pytest.fixture(scope="module", params=list(_GOLDEN))
def result(request):
    """KPIs of one model, computed once (the functions print progress)."""
    name = request.param
    event_type = _GOLDEN[name]["event_type"]
    with contextlib.redirect_stdout(io.StringIO()):
        folder = _FROZEN if (_FROZEN / f"{name}.pkl").exists() else _DATA
        state_model = deserialize_state_model(folder / f"{name}.pkl", dynamics=True)
        schedule = scenario_kpis.get_schedule(state_model, event_type=event_type)
        return {
            "golden": _GOLDEN[name],
            "schedule": schedule,
            "schedule_df": scenario_kpis.get_schedule_dataframe(
                schedule, event_type=event_type
            ),
            "delivery_reliability": scenario_kpis.get_delivery_reliability(state_model),
            "orders_finished": scenario_kpis.get_order_finished(state_model),
            "utilization": scenario_kpis.create_utilization_chart(
                state_model, shown_resources=_T_SHIRT_SHOWN
            ),
        }


def test_schedule_rows(result):
    assert len(result["schedule_df"]) == result["golden"]["schedule_rows"]


def test_schedule_hours(result):
    hours = float(result["schedule_df"]["duration"].sum())
    assert hours == pytest.approx(result["golden"]["schedule_hours"], abs=1e-5)


def test_schedule_shows_resource_names(result):
    resources = sorted(result["schedule_df"]["resource"].astype(str).unique())
    assert resources == result["golden"]["schedule_resources"]


def test_delivery_reliability(result):
    assert result["delivery_reliability"] == result["golden"]["delivery_reliability"]


def test_orders_finished(result):
    assert result["orders_finished"] == result["golden"]["orders_finished"]


def test_utilization(result):
    utilization = result["utilization"]
    assert list(utilization.columns) == [
        "Resource Name",
        "Resource Capacity Utilization",
    ]
    assert len(utilization) == result["golden"]["utilization_rows"]
    assert float(utilization["Resource Capacity Utilization"].sum()) == pytest.approx(
        result["golden"]["utilization_sum"]
    )


def test_working_hours(result):
    hours = scenario_kpis.get_schedule_hours_value(
        result["schedule"], event_type=result["golden"]["event_type"]
    )
    assert hours == pytest.approx(result["golden"]["working_hours"], abs=1e-5)


# ── General functions (T-0181) ───────────────────────────────────────────────


@pytest.fixture(scope="module")
def executed_model():
    return deserialize_state_model(_DATA / "t_shirt_factory_S4.pkl", dynamics=True)


@pytest.fixture(scope="module")
def plan_only_model():
    return deserialize_state_model(_FROZEN / "generated_model.pkl", dynamics=True)


def test_default_reference_types_are_work_stations_if_present(executed_model):
    data_basis = ScenarioAnalyticsDataBase(state_model=executed_model)
    assert scenario_kpis.default_reference_resource_types(data_basis) == ["WorkStation"]


def test_default_reference_types_fall_back_to_stationary_resources(plan_only_model):
    data_basis = ScenarioAnalyticsDataBase(state_model=plan_only_model)
    assert scenario_kpis.default_reference_resource_types(data_basis) == [
        "StationaryResource"
    ]


def test_relevant_processes_restrict_the_schedule(executed_model):
    schedule = scenario_kpis.get_schedule(
        executed_model, relevant_processes=["label attaching black shirt"]
    )
    assert len(scenario_kpis.get_schedule_dataframe(schedule)) == 6


def test_shown_resources_restrict_the_schedule(executed_model):
    schedule = scenario_kpis.get_schedule(
        executed_model, shown_resources=["Screen Printer"]
    )
    frame = scenario_kpis.get_schedule_dataframe(schedule)
    assert (len(frame), frame["resource"].unique().tolist()) == (12, ["Screen Printer"])


def test_utilization_shows_all_resources_by_default(executed_model):
    utilization = scenario_kpis.create_utilization_chart(executed_model)
    assert len(utilization) == len(executed_model.get_all_resources())


def test_utilization_shows_only_the_shown_resources(executed_model):
    utilization = scenario_kpis.create_utilization_chart(
        executed_model, shown_resources=["Screen Printer"]
    )
    assert utilization["Resource Name"].tolist() == ["Screen Printer"]


def test_utilization_of_plan_only_model_comes_from_process_executions(plan_only_model):
    """Without AvailabilityPlan schedules the utilization comes from the PEs."""
    utilization = scenario_kpis.create_utilization_chart(
        plan_only_model, event_type="PLAN"
    )
    assert (utilization["Resource Capacity Utilization"] > 0).any()
    occupied = utilization.loc[
        utilization["Resource Name"].str.startswith("dtg_printer"),
        "Resource Capacity Utilization",
    ].item()
    assert occupied == pytest.approx(96.65, abs=0.1)


def test_utilization_of_plan_only_model_ignores_wrong_event_type(plan_only_model):
    """ACTUAL ProcessExecutions absent: the empty schedules stay 0.0."""
    utilization = scenario_kpis.create_utilization_chart(
        plan_only_model, event_type="ACTUAL"
    )
    assert float(utilization["Resource Capacity Utilization"].sum()) == 0.0


def test_schedule_dataframe_without_schedule_is_empty():
    frame = scenario_kpis.get_schedule_dataframe(None)
    assert frame.empty
    assert list(frame.columns) == [
        "resource",
        "order",
        "process",
        "start",
        "end",
        "duration",
    ]


def test_schedule_dataframe_names_the_process_of_each_row(executed_model):
    schedule = scenario_kpis.get_schedule(
        executed_model, relevant_processes=["label attaching black shirt"]
    )
    frame = scenario_kpis.get_schedule_dataframe(schedule)
    assert frame["process"].unique().tolist() == ["label attaching black shirt"]


# ── Project specifics that match nothing fall back (ADR 0039 §2) ─────────────


def test_reference_types_absent_in_the_model_take_the_default(plan_only_model):
    schedule = scenario_kpis.get_schedule(
        plan_only_model, reference_resource_types=["WorkStation"], event_type="PLAN"
    )
    assert len(scenario_kpis.get_schedule_dataframe(schedule, "PLAN")) == 120


def test_every_offered_reference_type_builds_a_schedule(plan_only_model):
    every_type = [
        "WorkStation",
        "StationaryResource",
        "Storage",
        "Warehouse",
        "ConveyorBelt",
        "NonStationaryResource",
        "ActiveMovingResource",
        "PassiveMovingResource",
    ]
    schedule = scenario_kpis.get_schedule(
        plan_only_model, reference_resource_types=every_type, event_type="PLAN"
    )
    assert len(scenario_kpis.get_schedule_dataframe(schedule, "PLAN")) > 0


def test_shown_resources_absent_in_the_model_show_all(plan_only_model):
    utilization = scenario_kpis.create_utilization_chart(
        plan_only_model, shown_resources=["Screen Printer"]
    )
    default = scenario_kpis.create_utilization_chart(plan_only_model)
    assert len(utilization) == len(default)


def test_processes_absent_in_the_model_take_all(executed_model):
    schedule = scenario_kpis.get_schedule(executed_model, relevant_processes=["nope"])
    assert len(scenario_kpis.get_schedule_dataframe(schedule)) == 60


def test_partly_matching_shown_resources_still_filter(executed_model):
    schedule = scenario_kpis.get_schedule(
        executed_model, shown_resources=["Screen Printer", "nope"]
    )
    assert len(scenario_kpis.get_schedule_dataframe(schedule)) == 12
