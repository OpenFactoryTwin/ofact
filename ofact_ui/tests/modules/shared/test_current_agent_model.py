# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test module for the current Agent Model registry (T-0146).

Usage example:
    pytest -q ofact_ui/tests/modules/shared/test_current_agent_model.py
"""

from pathlib import Path

import pytest

from ofact_ui.modules.shared import current_agent_model as registry

_AGENTS = {"order_pool": {"name": "opa"}, "resource_agents": []}


@pytest.fixture(autouse=True)
def _empty_registry():
    registry.clear()
    yield
    registry.clear()


def test_derived_agent_model_is_registered_without_a_path():
    registry.set_current(_AGENTS, label="pipeline")
    current = registry.get_current()
    assert current.label == "pipeline"
    assert current.source_path is None
    assert current.agents == _AGENTS


def test_saved_agent_model_keeps_its_path():
    registry.set_current(
        _AGENTS, "t_shirt", "projects/t_shirt/models/agents/t_shirt_agents_v2.yaml"
    )
    current = registry.get_current()
    assert current.source_path == Path(
        "projects/t_shirt/models/agents/t_shirt_agents_v2.yaml"
    )


def test_new_agent_model_replaces_the_previous_one():
    registry.set_current(_AGENTS, "first")
    registry.set_current({"resource_agents": []}, "second")
    current = registry.get_current()
    assert current.label == "second"
    assert current.agents == {"resource_agents": []}


def test_missing_agents_mapping_is_kept_empty():
    registry.set_current(None, "empty")
    assert registry.get_current().agents == {}
