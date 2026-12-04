# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the read-only fact tools of the assistant (T-0217).

Usage example:
    pytest -q ofact/planning_services/assistant/tests/test_facts.py
"""

import contextlib
import io
import json

import pytest

from ofact.cross_cutting.llm.model import ToolCall
from ofact.cross_cutting.llm.registry import ToolRegistry
from ofact.planning_services.assistant.facts import (
    TOOLS,
    register_fact_tools,
)
from ofact.paths import ROOT_DIR
from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)

_S4 = ROOT_DIR / "projects/t_shirt/data/t_shirt_factory_S4.pkl"


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    with contextlib.redirect_stdout(io.StringIO()):
        state_model = deserialize_state_model(_S4, dynamics=True)
    registry = ToolRegistry()
    register_fact_tools(registry, lambda: {"baseline": state_model})
    return registry


def _call(registry, name, **arguments):
    return registry.call(ToolCall("c1", name, arguments))


def test_all_fact_tools_are_registered_read_only(registry):
    names = {tool.name for tool in registry.tools()}
    assert names == set(TOOLS)
    assert all(registry.is_read_only(name) for name in names)


def test_list_columns(registry):
    assert json.loads(_call(registry, "list_columns").content) == ["baseline"]


def test_kpis_of_a_column(registry):
    result = json.loads(_call(registry, "kpis", column="baseline").content)
    assert result["orders_finished"] == 20


def test_waiting_times_with_limit(registry):
    result = _call(registry, "waiting_times", column="baseline", limit=2)
    assert len(json.loads(result.content)["resources"]) == 2


def test_compare_two_columns(registry):
    result = _call(registry, "compare", column_a="baseline", column_b="baseline")
    assert not result.error


def test_unknown_column_is_an_error_with_the_available_labels(registry):
    result = _call(registry, "kpis", column="variant")
    assert result.error and "baseline" in result.content


def test_utilization_of_a_plan_only_column_uses_the_plan():
    with contextlib.redirect_stdout(io.StringIO()):
        planned = deserialize_state_model(
            ROOT_DIR / "projects/t_shirt/data/generated_model.pkl",
            dynamics=True,
        )
    registry = ToolRegistry()
    register_fact_tools(registry, lambda: {"replay": planned})
    result = json.loads(_call(registry, "utilization", column="replay").content)
    assert result["event_type"] == "PLAN" and result["resources"]
