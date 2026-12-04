# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that a copied Resource starts without its template's bookings (F25).

The copy keeps the working times (Availability Plan rows of the blocker "Planner") but
not the template's ProcessExecutions, so a copy in an executed model is not shown as busy.

Usage example:
    pytest -q ofact/planning_services/tests/test_copy_without_bookings.py
"""

import contextlib
import io
from pathlib import Path

import pytest

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.planning_services.scenario_analytics import scenario_kpis
from ofact.planning_services.scenario_generation.adaption_proposals import (
    NewResourceProposal,
)
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)

_S4 = (
    Path(__file__).resolve().parents[4] / "projects/t_shirt/data/t_shirt_factory_S4.pkl"
)
_TEMPLATE, _COPY = (
    "Direct to Garment Printer",
    "Direct to Garment Printer (dtg_printer2_ws)",
)


def _planner(plan):
    schedule = plan.get_scheduled_time_slots()
    return schedule[schedule["Blocker Name"] == "Planner"]


@pytest.fixture(scope="module")
def executed():
    with contextlib.redirect_stdout(io.StringIO()):
        state_model = deserialize_state_model(_S4, dynamics=True)
    template = next(r for r in state_model.get_all_resources() if r.name == _TEMPLATE)
    before = template.availability_plan.get_scheduled_time_slots().copy()
    NewResourceProposal(name="dtg_printer2_ws", template="dtg_printer_ws").apply(
        StateModelAdaption(state_model)
    )
    copy = next(r for r in state_model.get_all_resources() if r.name == _COPY)
    return state_model, template, copy, before


def _utilization(state_model):
    chart = scenario_kpis.create_utilization_chart(
        state_model, shown_resources=[_TEMPLATE, _COPY]
    )
    return dict(zip(chart[chart.columns[0]], chart[chart.columns[1]]))


def test_the_copy_is_not_busy_before_it_works(executed):
    state_model, *_ = executed
    utilization = _utilization(state_model)
    assert utilization[_TEMPLATE] > 50
    assert utilization[_COPY] == 0


def test_the_copy_keeps_only_the_working_times(executed):
    _, template, copy, _ = executed
    assert copy.availability_plan is not template.availability_plan
    schedule = copy.availability_plan.get_scheduled_time_slots()
    assert set(schedule["Blocker Name"]) <= {"Planner"}
    assert len(_planner(copy.availability_plan)) == len(
        _planner(template.availability_plan)
    )


def test_the_template_keeps_its_bookings(executed):
    _, template, _, before = executed
    after = template.availability_plan.get_scheduled_time_slots()
    assert len(after) == len(before) and len(after) > len(
        _planner(template.availability_plan)
    )
