# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of a v2 run with working times (ADR 0055).

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_working_times_run.py
"""

from datetime import datetime
from pathlib import Path

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.persistence import deserialize_state_model

_SCENARIOS = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "scenarios"
)
# schedule_s1: blocked from 15:45 on the first day
_BLOCK = (datetime(2026, 11, 28, 15, 45), datetime(2026, 11, 29, 0, 0))
# fixed test copy of the scenario (independent of project edits)
_TEST_SCENARIO = (
    Path(__file__).resolve().parent / "data" / "t_shirt_no_flexibility_failures.yaml"
)


def _run(plan: bool):
    base = ScenarioConfig.from_file(_TEST_SCENARIO)
    data = base.to_dict()
    data["scenario"]["start"] = "2026-11-28T15:00:00"
    data["scenario"]["end"] = {"time_limit": "12h"}
    data["release"]["termination"]["max_released_orders"] = 10
    if plan:
        data["scenario"]["availability_plan"] = (
            "../../../../../projects/t_shirt/models/state/resource/schedule_s1.xlsx"
        )
    config = ScenarioConfig.from_dict(data, base_path=base.base_path)
    state_model = deserialize_state_model(
        source_file_path=config.state_model_path(), deserialization_required=True
    )
    ScenarioSimulation(config, state_model).run()
    return state_model


def _blocked_resources(state_model):
    return {
        resource
        for resource in state_model.get_all_resources()
        if (
            resource.availability_plan.get_scheduled_time_slots()["Blocker Name"]
            == "Planner"
        ).any()
    }


def test_no_process_starts_in_a_blocked_time():
    state_model = _run(plan=True)
    blocked = _blocked_resources(state_model)
    starts = [
        pe.executed_start_time
        for pe in state_model.get_process_executions_list()
        if str(pe.event_type).endswith("ACTUAL")
        and pe.executed_start_time is not None
        and set(pe.get_resources()) & blocked
    ]

    assert blocked and starts
    assert not [t for t in starts if _BLOCK[0] <= t < _BLOCK[1]]


def test_the_working_times_delay_the_last_delivery():
    def last_delivery(state_model):
        return max(
            o.delivery_date_actual
            for o in state_model.get_orders()
            if o.delivery_date_actual
        )

    assert last_delivery(_run(plan=False)) < _BLOCK[1]
    assert last_delivery(_run(plan=True)) > _BLOCK[1]
