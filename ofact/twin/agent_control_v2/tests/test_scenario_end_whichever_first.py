# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the scenario end "whichever first" (ADR 0054).

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_scenario_end_whichever_first.py
"""

from pathlib import Path

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "models"
# fixed test copy of the scenario (independent of project edits)
_TEST_SCENARIO = (
    Path(__file__).resolve().parent / "data" / "t_shirt_no_flexibility_failures.yaml"
)


def test_time_limit_or_all_orders_finished_ends_at_the_last_order():
    from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
    from ofact.twin.repository_services.persistence import deserialize_state_model

    base = ScenarioConfig.from_file(_TEST_SCENARIO)
    data = base.to_dict()
    data["scenario"]["end"] = {"time_limit": "10h", "all_orders_finished": True}
    data["release"]["termination"]["max_released_orders"] = 2
    config = ScenarioConfig.from_dict(data, base_path=base.base_path)
    state_model = deserialize_state_model(
        source_file_path=config.state_model_path(), deserialization_required=True
    )

    run = ScenarioSimulation(config, state_model).run()
    finished = [o for o in run.state_model.get_orders() if o.delivery_date_actual]

    assert len(finished) == 2
    assert run.end_tick < 10 * 3600
