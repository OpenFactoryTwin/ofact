# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the generic facts of a StateModel for the assistant (T-0217).

Models: ``t_shirt_factory_S4`` (20 executed Orders) and ``generated_model`` (a
data-driven generated model with planned ProcessExecutions only), as in
``test_scenario_kpis.py``.

Usage example:
    pytest -q ofact/planning_services/scenario_analytics/test/test_facts.py
"""

import contextlib
import io
import json
from pathlib import Path

import pytest

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.planning_services.scenario_analytics import facts

_DATA = Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "data"


def _load(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return deserialize_state_model(_DATA / f"{name}.pkl", dynamics=True)


@pytest.fixture(scope="module")
def executed_model():
    return _load("t_shirt_factory_S4")


@pytest.fixture(scope="module")
def plan_only_model():
    return _load("generated_model")


def test_kpis_count_the_orders(executed_model):
    result = facts.kpis(executed_model)
    assert (result["orders"], result["orders_finished"], result["orders_late"]) == (
        20,
        20,
        0,
    )
    assert result["delivery_reliability"] == 1.0


def test_kpis_give_lead_times_in_minutes(executed_model):
    result = facts.kpis(executed_model)
    assert result["lead_time_mean_min"] == pytest.approx(55.05, abs=0.01)
    assert result["lead_time_max_min"] >= result["lead_time_mean_min"]


def test_kpis_carry_their_definitions(executed_model):
    assert "lead_time" in facts.kpis(executed_model)["definitions"]


def test_utilization_is_sorted_and_limited(executed_model):
    result = facts.utilization(executed_model, limit=3)
    values = [r["utilization_percent"] for r in result["resources"]]
    assert len(values) == 3 and values == sorted(values, reverse=True)
    assert result["resources"][0]["resource"] == "Direct to Garment Printer"


def test_waiting_times_name_the_bottleneck_first(executed_model):
    first = facts.waiting_times(executed_model)["resources"][0]
    assert first["resource"] == "Direct to Garment Printer"
    assert first["waits"] == 28 and first["total_h"] > 0


def test_waiting_times_work_on_planned_process_executions(plan_only_model):
    result = facts.waiting_times(plan_only_model, event_type="PLAN")
    assert result["resources"] and result["resources"][0]["total_h"] > 0


def test_order_mix_counts_orders_per_feature(executed_model):
    result = facts.order_mix(executed_model)
    assert result["orders_per_feature"]["t shirt: detailed printed t shirt"] == 14
    assert result["orders_per_feature"]["t shirt: basic printed t shirt"] == 6


def test_compare_of_a_model_with_itself_has_no_changes(executed_model):
    result = facts.compare(executed_model, executed_model)
    assert all(v["delta"] == 0 for v in result["kpis"].values())
    assert result["utilization_changes_percent_points"] == []
    assert result["waiting_changes_h"] == []


def test_compare_names_the_largest_changes(executed_model, plan_only_model):
    result = facts.compare(executed_model, plan_only_model, limit=2)
    assert len(result["utilization_changes_percent_points"]) == 2


@pytest.mark.parametrize(
    "fact", [facts.kpis, facts.utilization, facts.waiting_times, facts.order_mix]
)
def test_facts_are_json_serialisable(executed_model, fact):
    json.dumps(fact(executed_model))


def test_default_event_type_is_actual_for_an_executed_model(executed_model):
    assert facts.default_event_type(executed_model) == "ACTUAL"


def test_default_event_type_is_plan_for_a_planned_model(plan_only_model):
    assert facts.default_event_type(plan_only_model) == "PLAN"
