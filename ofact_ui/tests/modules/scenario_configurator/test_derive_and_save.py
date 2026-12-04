# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for "derive from current model" and "save" (T-0134).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_configurator/test_derive_and_save.py
"""

import shutil
from pathlib import Path

import pytest

from ofact.twin.agent_control_v2.config.scenario_config import (
    ScenarioConfig,
    ScenarioConfigError,
)
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.scenario_configurator import logic, view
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


def test_derived_data_references_the_saved_static_state_model(t_shirt, project):
    data, warnings = logic.derive_from_state_model(t_shirt, "t_shirt", project)
    assert data["scenario"]["state_model"] == "../state/t_shirt_factory.xlsx"
    assert warnings == []
    assert logic.validate(data) == []


def test_derived_data_without_static_state_model_warns(t_shirt):
    data, warnings = logic.derive_from_state_model(t_shirt, "pipeline", None)
    assert data["scenario"]["state_model"] == "../state/pipeline.xlsx"
    assert "Save the Static State Model as pipeline.xlsx" in warnings[0]


def test_dynamic_state_model_file_is_no_static_reference(tmp_path):
    assert logic.static_state_model_file(tmp_path / "data" / "x.pkl") is None


def test_save_writes_the_split_pair_next_to_the_static_state_model(t_shirt, project):
    data, _ = logic.derive_from_state_model(t_shirt, "t_shirt", project)
    target = logic.save_scenario(data, project)
    # ADR 0035: the scenario lands in models/scenarios/ and references the
    # agent model file written next to the static model.
    assert target == project.parents[1] / "scenarios" / "t_shirt.yaml"
    agents_target = project.parents[1] / "agents" / "t_shirt_agents_v2.yaml"
    assert agents_target.is_file()
    config = ScenarioConfig.from_file(target)
    assert config.state_model_path().resolve() == project.resolve()
    assert config.agent_model_path().resolve() == agents_target.resolve()
    assert not config.agents_inline
    config.resolve(t_shirt)


def test_save_without_static_state_model_is_refused(t_shirt):
    data, _ = logic.derive_from_state_model(t_shirt, "pipeline", None)
    with pytest.raises(ScenarioConfigError, match="save it first"):
        logic.save_scenario(data, None)


def test_save_of_invalid_data_is_refused(project):
    with pytest.raises(ScenarioConfigError):
        logic.save_scenario({"scenario": {}}, project)


def test_derive_without_current_model_explains_what_to_do():
    data, message = view.derive_current()
    assert "No current model" in str(message)


def test_derive_uses_the_current_model(t_shirt, project):
    current_state_model.set_current(t_shirt, "t_shirt", project)
    data, _ = view.derive_current()
    assert data["scenario"]["name"] == "t_shirt_factory"
    assert data["agents"]["resource_agents"]


def test_save_current_reports_the_written_file(t_shirt, project):
    current_state_model.set_current(t_shirt, "t_shirt", project)
    data, _ = view.derive_current()
    message = view.save_current(data)
    # ADR 0035 §4: the save flow messages both written files
    assert "t_shirt_factory.yaml" in str(message)
    assert "t_shirt_factory_agents_v2.yaml" in str(message)
    assert (project.parents[1] / "scenarios" / "t_shirt_factory.yaml").is_file()


def test_save_scenario_button_makes_the_card_ids(t_shirt):
    from ofact_ui.modules.scenario_configurator import view as configurator_view

    button = configurator_view.save_scenario_button("sa-s1")
    ids = {
        node.id
        for node in _flatten(button)
        if isinstance(getattr(node, "id", None), str)
    }
    # The message area moved under the Scenario picker of the card
    # header (builder._scenario_pick_row, user, 2026-11-30)
    assert {"sa-s1-sc-save"} == ids


def _flatten(node):
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _flatten(item)
        return
    yield node
    children = getattr(node, "children", None)
    if children is None or isinstance(children, str):
        return
    yield from _flatten(children)
