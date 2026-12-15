# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the scenario configurator logic (T-0115).

Example:
    pytest -q ofact_ui/tests/modules/scenario_configurator
"""

from pathlib import Path

import pytest

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfigError
from ofact_ui.modules.scenario_configurator import logic

_T_SHIRT = Path(__file__).parents[4] / (
    "projects/t_shirt/models/agents/t_shirt_v2.yaml"
)


def test_default_scenario_is_valid():
    assert logic.validate(logic.default_scenario()) == []


def test_default_scenario_fills_in_the_defaults():
    assert logic.default_scenario()["engine"]["start_mode"] == "pull_forward"


def test_section_fields_use_dotted_paths():
    fields = dict(logic.section_fields(logic.default_scenario(), "release"))
    assert fields["release.criterion.target_con_wip"] == "4"


def test_scalar_section_is_one_field():
    assert logic.section_fields(logic.default_scenario(), "profile") == [
        ("profile", "fast")
    ]


def test_apply_fields_parses_yaml_scalars():
    data = logic.apply_fields(
        logic.default_scenario(), {"release.criterion.target_con_wip": "6"}
    )
    assert data["release"]["criterion"]["target_con_wip"] == 6


def test_apply_fields_keeps_durations_as_text():
    data = logic.apply_fields(logic.default_scenario(), {"scenario.tick": "5s"})
    assert data["scenario"]["tick"] == "5s"


def test_empty_field_becomes_null():
    data = logic.apply_fields(logic.default_scenario(), {"engine.max_delay": ""})
    assert data["engine"]["max_delay"] is None


def test_apply_fields_does_not_change_the_input():
    data = logic.default_scenario()
    logic.apply_fields(data, {"profile": "detailed"})
    assert data["profile"] == "fast"


def test_validation_error_names_the_yaml_path():
    data = logic.apply_fields(
        logic.default_scenario(), {"scenario.start": "not a date"}
    )
    assert logic.validate(data)[0].startswith("scenario.start")


def test_agent_rows_round_trip():
    rows = [
        {
            "name": "agv_pool_agent",
            "resources": "agv0, agv1",
            "processes": "",
            "config": "{proposals_per_request: 2}",
        }
    ]
    data = logic.apply_agents(logic.default_scenario(), "order_pool_agent", rows)
    assert logic.agent_rows(data) == rows


def test_agent_without_resources_is_reported():
    rows = [{"name": "empty_agent", "resources": "", "processes": "", "config": ""}]
    data = logic.apply_agents(logic.default_scenario(), "order_pool_agent", rows)
    assert "resources" in logic.validate(data)[0]


def test_load_yaml_rejects_a_list():
    with pytest.raises(ScenarioConfigError):
        logic.load_yaml("- a\n- b\n")


def test_t_shirt_scenario_survives_the_forms():
    if not _T_SHIRT.exists():
        pytest.skip("t_shirt project not present")
    data = logic.normalize(logic.load_yaml(_T_SHIRT.read_text(encoding="utf-8")))
    fields = {
        path: text
        for section in logic.FORM_SECTIONS
        for path, text in logic.section_fields(data, section)
    }
    rebuilt = logic.apply_agents(
        logic.apply_fields(data, fields),
        data["agents"]["order_pool"]["name"],
        logic.agent_rows(data),
    )
    assert logic.normalize(rebuilt) == data


def test_field_help_covers_all_default_section_paths():
    data = logic.default_scenario()
    paths = [
        path
        for section in logic.FORM_SECTIONS
        for path, _ in logic.section_fields(data, section)
    ]
    missing = [path for path in paths if logic.field_help(path) is None]
    assert missing == []


def test_field_help_texts_are_single_line_and_nonempty():
    for path, text in logic.FIELD_HELP.items():
        assert text.strip(), path
        assert "\n" not in text, path


def test_section_label_renames_engine():
    assert logic.section_label("engine") == "Simulation Execution"
    # every section has a user-facing label now (tab label / box title);
    # unknown keys fall back to the key itself
    assert logic.section_label("release") == "Release Agent"
    assert logic.section_label("no-such-section") == "no-such-section"


def test_simulation_execution_shows_the_route_planning_switch():
    fields = dict(logic.section_fields(logic.default_scenario(), "engine"))

    assert fields["engine.route_planning.enabled"] == "false"
    assert fields["engine.route_planning.horizon"] == "600"
    options = logic.field_options("engine.route_planning.enabled", "false")
    assert [option.value for option in options] == ["false", "true"]


def test_route_planning_switched_on_is_a_valid_scenario():
    data = logic.apply_fields(
        logic.default_scenario(), {"engine.route_planning.enabled": "true"}
    )

    assert logic.validate(data) == []
    assert logic.normalize(data)["engine"]["route_planning"]["enabled"] is True
