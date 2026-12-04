# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the parameter areas of the agent panel (T-0269).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_configurator/test_parameter_areas.py
"""

from collections import Counter

import pytest

from ofact_ui.modules.scenario_configurator import logic

_AGENT_SECTIONS = ("release", "system", "order_agent", "resource_agent")


def _paths(data) -> set[str]:
    return {
        path
        for section in _AGENT_SECTIONS
        for path, _ in logic.section_fields(data, section)
    }


def _all_panel_paths() -> set[str]:
    default = logic.default_scenario()
    composite = logic.switch_criterion_type(default, "COMPOSITE")
    return _paths(default) | _paths(composite)


def _area_paths() -> list[str]:
    return [path for area in logic.PARAMETER_AREAS for path, _ in area.parameters]


def test_every_agent_field_belongs_to_exactly_one_area():
    counts = Counter(_area_paths())

    assert set(counts) == _all_panel_paths()
    assert all(count == 1 for count in counts.values())


def test_there_are_fifteen_areas_in_three_agent_columns():
    agents = Counter(area.agent for area in logic.PARAMETER_AREAS)

    assert len(logic.PARAMETER_AREAS) == 15
    assert agents == {"release_agent": 6, "order_agent": 5, "resource_agent": 4}


def test_the_layers_split_the_fifty_seven_fields():
    layers = Counter(
        layer for area in logic.PARAMETER_AREAS for _, layer in area.parameters
    )

    assert layers == {"procedure": 25, "sizing": 19, "run_limits": 4, "fixed": 9}


def test_every_field_knows_its_area_and_layer():
    area = logic.area_of("order_agent.request_timing.lead_time")

    assert area.title == "Request Timing"
    assert logic.layer_of("order_agent.request_timing.lead_time") == "sizing"
    assert logic.layer_of("order_agent.feasibility_strategy") == "fixed"


@pytest.mark.parametrize(
    "gate, hidden_with, shown_with, dependent",
    [
        ("release.trigger.mode", "event", "periodic", "release.trigger.interval"),
        ("release.priority.strategy", "fifo", "urgency", "release.priority.descending"),
        ("system.oa_mode", "per_order", "pool", "system.oa_pool_size"),
        (
            "order_agent.request_timing.anchor",
            "commit",
            "end_minus_lead_time",
            "order_agent.request_timing.lead_time",
        ),
        (
            "order_agent.vap_selection_rule",
            "id",
            "least_utilized",
            "order_agent.utilization_horizon",
        ),
    ],
)
def test_a_dependent_field_follows_its_gate(gate, hidden_with, shown_with, dependent):
    hidden = logic.apply_fields(logic.default_scenario(), {gate: hidden_with})
    shown = logic.apply_fields(logic.default_scenario(), {gate: shown_with})

    assert dependent not in logic.visible_fields(hidden)
    assert dependent in logic.visible_fields(shown)


def test_fields_without_a_gate_are_always_visible():
    visible = logic.visible_fields(logic.default_scenario())

    assert "order_agent.retry_budget" in visible
    assert "resource_agent.proposals_per_request" in visible


def test_both_templates_preset_the_same_fields():
    fast = logic.TEMPLATE_PRESETS["fast"]
    market = logic.TEMPLATE_PRESETS["market"]

    assert set(fast) == set(market)
    assert len(market) == 11


def test_the_fast_template_presets_the_defaults_and_market_its_own_values():
    defaults = dict(logic.section_fields(logic.default_scenario(), "system"))

    assert (
        logic.TEMPLATE_PRESETS["fast"]["system.oa_mode"] == defaults["system.oa_mode"]
    )
    assert logic.TEMPLATE_PRESETS["market"]["system.oa_mode"] == "pool"


def test_applying_a_template_overwrites_only_its_preset_fields():
    edited = logic.apply_fields(
        logic.default_scenario(), {"order_agent.retry_budget": "5"}
    )

    result = logic.apply_template(edited, "market")

    assert result["profile"] == "market"
    assert result["system"]["oa_mode"] == "pool"
    assert result["order_agent"]["retry_budget"] == 5


def test_switching_back_to_fast_restores_the_preset_fields():
    market = logic.apply_template(logic.default_scenario(), "market")

    result = logic.apply_template(market, "fast")

    assert result["profile"] == "fast"
    assert result["system"]["oa_mode"] == "per_order"


def test_an_unknown_template_is_refused():
    with pytest.raises(ValueError, match="unknown"):
        logic.apply_template(logic.default_scenario(), "custom")
