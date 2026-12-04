# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the performance benchmark of the v2 Simulation (E-026 T-0242).

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/stability/test_benchmark.py
"""

from ofact.twin.agent_control_v2.tests.stability.benchmark import (
    compare,
    run_in_process,
)


def test_a_small_run_reports_times_counters_and_kpis():
    result = run_in_process(orders=2, seed=1, time_box=300)
    assert result["status"] == "finished", result
    assert result["kpis"]["orders_finished"] == 2
    assert result["counters"]["messages"] > 0
    assert result["run_s"] > 0


def test_a_different_kpi_is_named():
    reference = {"kpis": {"orders_finished": 80, "fingerprint": "a"}}
    result = {"kpis": {"orders_finished": 80, "fingerprint": "b"}}
    assert compare(result, reference) == ["fingerprint"]
