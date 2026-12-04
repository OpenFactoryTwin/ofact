# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the agent model base file (ADR 0035 §1).

``validate_agent_model``, ``write_agent_model_pl`` and
``save_agent_model_of_current`` — the Control-tab save flow (T-0146).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_configurator/test_agent_model_logic.py
"""

import shutil
from pathlib import Path

import pytest

from ofact.twin.agent_control_v2.config.scenario_config import (
    ScenarioConfig,
    ScenarioConfigError,
)
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.scenario_configurator import logic
from ofact_ui.modules.shared import current_state_model

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "t_shirt_factory.xlsx"
)


@pytest.fixture(scope="module")
def t_shirt():
    return deserialize_state_model(
        source_file_path=_T_SHIRT_XLSX, deserialization_required=True
    )


@pytest.fixture
def project(tmp_path):
    static_file = tmp_path / "models" / "state" / "t_shirt_factory.xlsx"
    static_file.parent.mkdir(parents=True)
    shutil.copy(_T_SHIRT_XLSX, static_file)
    return static_file


@pytest.fixture(autouse=True)
def _empty_registry():
    current_state_model.clear()
    yield
    current_state_model.clear()


def test_valid_agent_model_mapping_passs():
    agents = {
        "order_pool": {"name": "order_pool_agent"},
        "resource_agents": [{"name": "printer_agent", "resources": ["printer"]}],
    }
    assert logic.validate_agent_model(agents) == []


def test_invalid_agent_model_mapping_names_the_path():
    # an empty order_pool is valid (ADR 0035 §2: the loader fills the
    # defaults); the errors are structural: duplicate agent names and a
    # resource of two agents
    assert logic.validate_agent_model("nope") == ["agents: expected a mapping"]
    errors = logic.validate_agent_model(
        {
            "order_pool": {"name": "order_pool_agent"},
            "resource_agents": [
                {"name": "a", "resources": ["printer"]},
                {"name": "a", "resources": ["printer2"]},
            ],
        }
    )
    errors = logic.validate_agent_model(
        {
            "order_pool": {"name": "order_pool_agent"},
            "resource_agents": [
                {"name": "a", "resources": ["printer"]},
                {"name": "a", "resources": ["printer2"]},
            ],
        }
    )
    assert errors and "duplicate" in errors[0]
    errors = logic.validate_agent_model({"order_pool": {}, "bogus": 1})
    assert errors and "unknown key(s)" in errors[0]


def test_write_agent_model_pl_round_trips(tmp_path):
    agents = {
        "order_pool": {"name": "order_pool_agent"},
        "resource_agents": [{"name": "printer_agent", "resources": ["printer"]}],
    }
    target = tmp_path / "agents" / "x_agents_v2.yaml"
    logic.write_agent_model_pl(target, agents)
    config = ScenarioConfig.from_dict(
        {
            "scenario": {
                "name": "x",
                "state_model": "x.xlsx",
                "agent_model": str(target),
                "start": "2025-01-01T00:00:00",
            },
            "release": {"criterion": {"type": "IMMEDIATE"}},
        }
    )
    assert config.agents.resource_agents[0].resources == ("printer",)


def test_write_agent_model_pl_refuses_invalid(tmp_path):
    with pytest.raises(ScenarioConfigError):
        logic.write_agent_model_pl(
            tmp_path / "agents" / "x.yaml",
            {
                "order_pool": {"name": "order_pool_agent"},
                "resource_agents": [
                    {"name": "a", "resources": ["printer"]},
                    {"name": "a", "resources": ["printer2"]},
                ],
            },
        )


def test_save_agent_model_of_current_writes_next_to_the_static(t_shirt, project):
    current_state_model.set_current(t_shirt, "t_shirt", project)
    agents = {"resource_agents": [{"name": "a", "resources": ["b"]}]}
    target = logic.save_agent_model_of_current(agents)
    assert target == project.parents[1] / "agents" / "t_shirt_factory_agents_v2.yaml"
    assert target.is_file()


def test_save_agent_model_without_static_model_is_refused(t_shirt):
    current_state_model.set_current(t_shirt, "t_shirt", None)
    with pytest.raises(ScenarioConfigError, match="save it first"):
        logic.save_agent_model_of_current({"resource_agents": []})


def test_default_agent_model_of_has_one_pool_per_entity_type(t_shirt):
    agents = logic.default_agent_model_of(t_shirt)
    assert agents["order_pool"]["name"] == "order_pool_agent"
    # one ResourceAgent per Entity Type (T-0133): t_shirt has 7 types
    assert len(agents["resource_agents"]) == 7
    types = {agent["name"].rsplit("_", 1)[0] for agent in agents["resource_agents"]}
    assert len(types) == 7
