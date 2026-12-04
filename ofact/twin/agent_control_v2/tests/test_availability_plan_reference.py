# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the Availability Plan of a scenario (ADR 0053).

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_availability_plan_reference.py
"""

from pathlib import Path

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.agent_control_v2.utils.availability_plan import (
    unmatched_plan_resources,
)

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "models"
_PLAN = _T_SHIRT / "state" / "resource" / "schedule_s1.xlsx"
# fixed test copy of the scenario (independent of project edits)
_TEST_SCENARIO = (
    Path(__file__).resolve().parent / "data" / "t_shirt_no_flexibility_failures.yaml"
)


def _data(**frame):
    return {
        "scenario": {"name": "s", "state_model": "../state/m.xlsx", **frame},
        "release": {"criterion": {"type": "CONWIP", "target_con_wip": 1}},
    }


def test_the_plan_reference_resolves_like_the_state_model(tmp_path):
    config = ScenarioConfig.from_dict(
        _data(availability_plan="../state/resource/plan.xlsx"), base_path=tmp_path
    )

    assert config.availability_plan_path() == tmp_path / "../state/resource/plan.xlsx"
    assert config.to_dict()["scenario"]["availability_plan"] == (
        "../state/resource/plan.xlsx"
    )


def test_a_scenario_without_plan_keeps_its_form():
    config = ScenarioConfig.from_dict(_data())

    assert config.availability_plan_path() is None
    assert "availability_plan" not in config.to_dict()["scenario"]


def test_plan_entries_without_resource_are_named():
    day_plans = [{"Printer": [], "AGV 9": [], "Main Part AGV": []}]

    assert unmatched_plan_resources(day_plans, ["Printer", "Main Part AGV 1"]) == [
        "AGV 9"
    ]


def test_loading_the_scenario_applies_its_plan_to_the_state_model():
    from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
    from ofact.twin.repository_services.persistence import deserialize_state_model

    base = ScenarioConfig.from_file(_TEST_SCENARIO)
    data = base.to_dict()
    data["scenario"]["availability_plan"] = str(_PLAN)
    data["scenario"]["end"] = {"time_limit": "1h"}
    data["release"]["termination"]["max_released_orders"] = 1
    config = ScenarioConfig.from_dict(data, base_path=base.base_path)

    state_model = deserialize_state_model(
        source_file_path=config.state_model_path(), deserialization_required=True
    )
    run = ScenarioSimulation(config, state_model).run()
    agv = next(
        r for r in run.state_model.get_all_resources() if r.name == "Main Part AGV 1"
    )

    assert agv.availability_plan._time_schedule.size == 2
    assert any(
        "schedule_s1.xlsx" in w and "match no resource" in w for w in run.warnings
    )
