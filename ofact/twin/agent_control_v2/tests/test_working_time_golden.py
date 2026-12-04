# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the golden master of a v2 run without working times (T-0292).

Measured 2026-12-01 before the working time calendar (ADR 0055); a run without
Availability Plan entries must keep these results.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_working_time_golden.py
"""

from datetime import datetime
from pathlib import Path

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.persistence import deserialize_state_model

_SCENARIO = (
    Path(__file__).resolve().parent / "data" / "t_shirt_no_flexibility_failures.yaml"
)


def test_a_run_without_working_times_keeps_its_results():
    base = ScenarioConfig.from_file(_SCENARIO)
    data = base.to_dict()
    data["scenario"]["end"] = {"time_limit": "3h"}
    data["release"]["termination"]["max_released_orders"] = 10
    config = ScenarioConfig.from_dict(data, base_path=base.base_path)
    state_model = deserialize_state_model(
        source_file_path=config.state_model_path(), deserialization_required=True
    )

    run = ScenarioSimulation(config, state_model).run()
    done = [o for o in state_model.get_orders() if o.delivery_date_actual]
    mean_lead_time = sum(
        (o.delivery_date_actual - o.release_date_actual).total_seconds() for o in done
    ) / len(done)

    assert len(done) == 10
    # updated 2026-12-04 (user decision, T-0310 / T-0312): handling has no distance
    # factor and the AGVs drive from their loading station to the warehouse first
    # (was 1852.9 s and 08:32:16)
    assert round(mean_lead_time, 1) == 1853.7
    assert max(o.delivery_date_actual for o in done) == datetime(
        2026, 11, 28, 8, 32, 18
    )
    assert run.end_tick == 3 * 3600
