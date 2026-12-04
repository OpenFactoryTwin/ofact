# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the default v2 scenario derivation (T-0133).

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_default_scenario.py
"""

from datetime import datetime
from pathlib import Path

import pytest

from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.default_scenario import (
    add_resource_to_scenario,
    derive_scenario_config,
)
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.repository_services.persistence import deserialize_state_model

_STATE_DIR = (
    Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "models" / "state"
)


def _load(file_name):
    return deserialize_state_model(
        source_file_path=_STATE_DIR / file_name, deserialization_required=True
    )


@pytest.fixture(scope="module")
def t_shirt():
    return _load("t_shirt_factory.xlsx")


@pytest.fixture(scope="module")
def pipeline_result():
    return _load("generated_model.xlsx")


@pytest.fixture(scope="module")
def t_shirt_config(t_shirt):
    return derive_scenario_config(t_shirt, "t_shirt", "../state/t_shirt_factory.xlsx")


def _performing_resources(state_model):
    return [
        resource
        for resource in state_model.get_all_resources()
        if any(
            process.check_ability_to_perform_process_as_main_resource(resource)
            for process in state_model.get_all_processes()
        )
    ]


def test_derived_scenario_resolves_against_the_state_model(t_shirt, t_shirt_config):
    resolved = t_shirt_config.resolve(t_shirt)
    assert resolved.warnings == []


def test_every_performing_resource_belongs_to_exactly_one_agent(
    t_shirt, t_shirt_config
):
    resolved = t_shirt_config.resolve(t_shirt)
    owners = [r for agent in resolved.resource_agents for r in agent.resources]
    for resource in _performing_resources(t_shirt):
        assert owners.count(resource) == 1, resource.name


def test_one_agent_per_entity_type(t_shirt, t_shirt_config):
    resolved = t_shirt_config.resolve(t_shirt)
    entity_types = [
        {resource.entity_type for resource in agent.resources}
        for agent in resolved.resource_agents
    ]
    assert all(len(types) == 1 for types in entity_types)
    assert len({next(iter(types)) for types in entity_types}) == len(entity_types)


def test_resources_of_one_entity_type_form_a_pool(t_shirt_config):
    agv_agent = next(
        agent
        for agent in t_shirt_config.agents.resource_agents
        if agent.name == "main_part_agv_agent"
    )
    assert len(agv_agent.resources) == 6


def test_defaults_are_fast_profile_in_process_and_conwip_4(t_shirt_config):
    assert t_shirt_config.profile == "fast"
    assert t_shirt_config.runtime.time_provider.value == "in_process"
    assert t_shirt_config.release.criterion.type.value == "CONWIP"
    assert t_shirt_config.release.criterion.target_con_wip == 4


def test_start_is_the_earliest_order_date(t_shirt, t_shirt_config):
    dates = [o.order_date for o in t_shirt.get_orders() if o.order_date is not None]
    assert t_shirt_config.scenario.start == min(dates)


def test_explicit_start_wins(t_shirt):
    start = datetime(2025, 7, 4, 7)
    config = derive_scenario_config(t_shirt, "t", "x.xlsx", start=start)
    assert config.scenario.start == start


def test_start_falls_back_to_the_earliest_release_date():
    state_model = _load("t_shirt_factory.xlsx")
    orders = state_model.get_orders()
    for order in orders:
        order.order_date, order.release_date_planned = None, order.order_date
    config = derive_scenario_config(state_model, "t", "x.xlsx")
    expected = min(
        order.release_date_planned
        for order in orders
        if order.release_date_planned is not None
    )
    assert config.scenario.start == expected


def test_undated_orders_derive_with_the_scenario_frame_default():
    state_model = _load("t_shirt_factory.xlsx")
    for order in state_model.get_orders():
        order.order_date = None
        order.release_date_planned = None
    config = derive_scenario_config(state_model, "t", "x.xlsx")
    assert isinstance(config.scenario.start, datetime)
    assert "start" in config.to_dict()["scenario"]


def test_yaml_round_trip_is_lossless(t_shirt_config):
    reloaded = ScenarioConfig.from_yaml(t_shirt_config.to_yaml())
    assert reloaded.to_dict() == t_shirt_config.to_dict()


def test_pipeline_result_derives_and_reports_data_gaps_as_warnings(pipeline_result):
    config = derive_scenario_config(
        pipeline_result, "pipeline", "../state/generated_model.xlsx"
    )
    resolved = config.resolve(pipeline_result)
    assert resolved.resource_agents
    assert all("cannot be performed" in warning for warning in resolved.warnings)


# ---------- add_resource_to_scenario (T-0138) ----------


def test_duplicated_resource_joins_the_pool_of_its_source():
    t_shirt = _load("t_shirt_factory.xlsx")
    config = derive_scenario_config(t_shirt, "t", "x.xlsx")
    StateModelAdaption(t_shirt).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    extended = add_resource_to_scenario(
        config, "screen_printer_ws", "screen_printer2_ws"
    )
    agent = next(
        a for a in extended.agents.resource_agents if "screen_printer_ws" in a.resources
    )
    assert agent.resources[-1] == "screen_printer2_ws"
    extended.resolve(t_shirt)


def test_other_agents_and_overrides_stay_unchanged(t_shirt_config):
    extended = add_resource_to_scenario(
        t_shirt_config, "dtg_printer_ws", "dtg_printer2_ws"
    )
    before = {a.name: a for a in t_shirt_config.agents.resource_agents}
    for agent in extended.agents.resource_agents:
        if "dtg_printer_ws" not in agent.resources:
            assert agent == before[agent.name]
    assert extended.release == t_shirt_config.release


def test_unknown_source_or_covered_copy_is_refused(t_shirt_config):
    with pytest.raises(ValueError, match="no ResourceAgent"):
        add_resource_to_scenario(t_shirt_config, "missing", "x")
    with pytest.raises(ValueError, match="already belongs"):
        add_resource_to_scenario(t_shirt_config, "dtg_printer_ws", "screen_printer_ws")


# ── Agent model reference form (ADR 0035, T-0145) ─────────────────────────────


def test_derive_can_reference_an_agent_model_file(t_shirt, tmp_path):
    """agent_model_path writes a reference, not an inline agents section."""
    from ofact.twin.agent_control_v2.config.scenario_config import (
        AgentModel,
        write_agent_model,
    )

    write_agent_model(AgentModel(), tmp_path / "x_agents_v2.yaml")
    config = derive_scenario_config(
        t_shirt,
        "x",
        "../state/t_shirt_factory.xlsx",
        start=datetime(2025, 7, 4, 7),
        agent_model_path="x_agents_v2.yaml",
        base_path=tmp_path,
    )
    assert config.scenario.agent_model == "x_agents_v2.yaml"
    assert not config.agents_inline
    assert config.to_dict().get("agents") is None


def test_derive_without_reference_keeps_the_inline_agents(t_shirt):
    config = derive_scenario_config(
        t_shirt,
        "x",
        "../state/t_shirt_factory.xlsx",
        start=datetime(2025, 7, 4, 7),
    )
    assert config.scenario.agent_model is None
    assert config.agents_inline
    assert config.to_dict()["agents"]["resource_agents"]
