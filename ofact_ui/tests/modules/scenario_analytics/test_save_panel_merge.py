# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the merge of the Agents Model Adaption panel into the saved scenario (5a).

The column's "Save scenario" button collects the panel editor of its column
(ADR 0039) and merges it into ``models/scenarios/<name>.yaml`` — the panel
wins for its sections, ``release.termination`` only when configured, the
existing-order cap otherwise.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_save_panel_merge.py
"""

from pathlib import Path

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig

from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
    ScenarioCreationInput,
    agent_variant_of,
    scenario_yaml_from_creation,
)
from ofact_ui.modules.scenario_configurator import logic


def _inp(
    order_source="generator", order_count=10, stop_criterion="time_limit_or_order_count"
):
    return ScenarioCreationInput(
        factory_file="t_shirt_factory.xlsx",
        agents_file="t_shirt_v2.yaml",
        order_source=order_source,
        order_notification_file="orders.xlsx" if order_source == "existing" else None,
        order_count=order_count,
        start_datetime="2025-07-04T07:00",
        stop_criterion=stop_criterion,
        time_limit=2,
        time_limit_unit="h",
    )


def test_without_a_panel_the_pure_column_form_is_written():
    notes = []
    data = scenario_yaml_from_creation(
        _inp(), "S1", "../agents/t_shirt_v2.yaml", notes=notes
    )
    assert notes == []
    assert data["release"]["criterion"]["type"] == "CONWIP"
    assert "termination" not in data["release"]
    assert "agents" not in data


def test_untouched_panel_keeps_the_existing_order_cap():
    notes = []
    data = scenario_yaml_from_creation(
        _inp(order_source="existing", order_count=7),
        "S1",
        "../agents/t_shirt_v2.yaml",
        panel=logic.default_scenario(),
        notes=notes,
    )
    assert data["release"]["termination"] == {"max_released_orders": 7}
    assert any("capped at 7 existing orders" in note for note in notes)
    # untouched panel sections are the editor defaults — same file as today
    assert data["runtime"] == logic.default_scenario()["runtime"]
    assert not any(
        "taken over from the Agents Model Adaption panel" in n for n in notes
    )


def test_state_model_orders_keep_the_release_cap_too():
    notes = []
    data = scenario_yaml_from_creation(
        _inp(order_source="state_model", order_count=7),
        "S1",
        "../agents/t_shirt_v2.yaml",
        panel=logic.default_scenario(),
        notes=notes,
    )
    assert data["release"]["termination"] == {"max_released_orders": 7}
    assert any("capped at 7 existing orders" in note for note in notes)


def test_panel_termination_wins_over_the_existing_order_cap():
    panel = logic.apply_fields(
        logic.default_scenario(), {"release.termination.max_released_orders": "10"}
    )
    notes = []
    data = scenario_yaml_from_creation(
        _inp(order_source="existing", order_count=7),
        "S1",
        "../agents/t_shirt_v2.yaml",
        panel=panel,
        notes=notes,
    )
    assert data["release"]["termination"]["max_released_orders"] == 10
    assert any("overrides the existing-orders cap" in note for note in notes)


def test_panel_criterion_replaces_the_hardcoded_conwip_gate():
    panel = logic.apply_fields(
        logic.default_scenario(), {"release.criterion.type": "IMMEDIATE"}
    )
    notes = []
    data = scenario_yaml_from_creation(
        _inp(), "S1", "../agents/t_shirt_v2.yaml", panel=panel, notes=notes
    )
    assert data["release"]["criterion"]["type"] == "IMMEDIATE"
    taken = [n for n in notes if "taken over from" in n]
    assert taken and "release.criterion" in taken[0]


def test_panel_sections_are_written_but_never_inline_agents():
    panel = logic.apply_fields(
        logic.default_scenario(),
        {"resource_agent.proposals_per_request": "5"},
    )
    notes = []
    data = scenario_yaml_from_creation(
        _inp(), "S1", "../agents/t_shirt_v2.yaml", panel=panel, notes=notes
    )
    assert data["resource_agent"]["proposals_per_request"] == 5
    # the agents table is agent model content (step 5b), never inline
    assert "agents" not in data


def test_panel_engine_merges_key_wise_with_the_failure_switch():
    panel = logic.apply_fields(
        logic.default_scenario(), {"engine.max_pull_forward": "5"}
    )
    notes = []
    data = scenario_yaml_from_creation(
        _inp(),
        "S1",
        "../agents/t_shirt_v2.yaml",
        engine={"failures": {"enabled": True, "seed": 1}},
        panel=panel,
        notes=notes,
    )
    # column owns the failure switch, the panel adds its engine fields
    assert data["engine"]["failures"] == {"enabled": True, "seed": 1}
    assert data["engine"]["max_pull_forward"] == 5


def test_vap_selection_of_the_order_agent_tab_reaches_the_run():
    panel = logic.apply_fields(
        logic.default_scenario(),
        {
            "order_agent.vap_selection_rule": "least_utilized",
            "order_agent.utilization_horizon": "30min",
        },
    )
    data = scenario_yaml_from_creation(
        _inp(), "S1", "../agents/t_shirt_v2.yaml", panel=panel
    )
    assert data["order_agent"]["vap_selection_rule"] == "least_utilized"
    assert data["order_agent"]["utilization_horizon"] == "30min"
    # the run reads the saved scenario back — from_dict parses both fields
    # (the former Simulation-card VAP panel is gone, user 2026-11-18).
    # The agent_model reference is a version-1 monolith (t_shirt_v2.yaml)
    # — the loader reads its inline agents section (ADR 0035 §4).
    scenarios_dir = (
        Path(__file__).resolve().parents[4] / "projects/t_shirt/models/scenarios"
    )
    config = ScenarioConfig.from_dict(data, base_path=scenarios_dir)
    assert config.order_agent.vap_selection_rule.value == "least_utilized"
    assert config.order_agent.utilization_horizon.total_seconds() == 30 * 60
    assert config.order_agent.vap_selection_rule.value == "least_utilized"
    assert config.order_agent.utilization_horizon.total_seconds() == 30 * 60


# ── 5b — the panel's Agents table vs. the referenced agent model ───────────────


def _panel_with_rows(pool, rows):
    return logic.apply_agents({}, pool, rows)


_BASE_AGENTS = {
    "order_pool": {"name": "order_pool_agent"},
    "resource_agents": [
        {"name": "screen_printer_agent", "resources": ["screen_printer_ws"]}
    ],
}


def test_untouched_agents_table_never_writes_a_variant():
    panel = _panel_with_rows(None, [])
    assert agent_variant_of(panel, _BASE_AGENTS) is None


def test_table_equal_to_the_referenced_model_keeps_the_reference():
    panel = _panel_with_rows(
        "order_pool_agent",
        [{"name": "screen_printer_agent", "resources": "screen_printer_ws"}],
    )
    assert agent_variant_of(panel, _BASE_AGENTS) is None


def test_table_differing_from_the_referenced_model_returns_the_variant():
    panel = _panel_with_rows(
        "order_pool_agent",
        [
            {"name": "screen_printer_agent", "resources": "screen_printer_ws"},
            {"name": "packaging_agent", "resources": "packaging_ws"},
        ],
    )
    variant = agent_variant_of(panel, _BASE_AGENTS)
    assert variant == panel["agents"]


def test_monolith_baseline_compares_by_its_inline_agents_section():
    monolith = {"version": 1, "scenario": {"name": "base"}, "agents": _BASE_AGENTS}
    panel = _panel_with_rows(
        "order_pool_agent",
        [{"name": "screen_printer_agent", "resources": "screen_printer_ws"}],
    )
    assert agent_variant_of(panel, monolith) is None
    edited = _panel_with_rows(
        "order_pool_agent",
        [{"name": "renamed_agent", "resources": "screen_printer_ws"}],
    )
    assert agent_variant_of(edited, monolith) is not None


def test_renamed_order_pool_is_a_variant_even_without_resource_agents():
    panel = _panel_with_rows("my_pool", [])
    assert agent_variant_of(panel, _BASE_AGENTS) == panel["agents"]


def test_unreadable_reference_treats_a_configured_table_as_variant():
    panel = _panel_with_rows(
        "order_pool_agent",
        [{"name": "screen_printer_agent", "resources": "screen_printer_ws"}],
    )
    assert agent_variant_of(panel, None) == panel["agents"]
