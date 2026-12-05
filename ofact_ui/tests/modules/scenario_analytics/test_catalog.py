# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the Use Case Template building-block catalog.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_catalog.py
"""

import pytest

from ofact_ui.modules.scenario_analytics.config.catalog import (
    building_blocks,
    parse_building_blocks,
)
from ofact_ui.modules.scenario_analytics.utils.templates import area_prefixes


def test_area_prefixes_letter_the_hierarchy():
    prefixes = area_prefixes(building_blocks().areas)
    assert prefixes == {
        "base_models": "A.",
        "state_model_adaption": "B.",
        "sales": "B.1",
        "resource": "B.2",
        "process": "B.3",
        "agents_model": "C.",
        "simulation_parameters": "D.",
    }


def test_areas_in_display_order():
    assert building_blocks().area_ids() == (
        "base_models",
        "state_model_adaption",
        "sales",
        "resource",
        "process",
        "agents_model",
        "simulation_parameters",
    )


def test_base_models_area_is_not_assignable():
    assert "base_models" not in building_blocks().area_ids(assignable_only=True)


def test_grouping_area_is_not_assignable_and_children_carry_it():
    blocks = building_blocks()
    assert "state_model_adaption" not in blocks.area_ids(assignable_only=True)
    by_id = {a.id: a for a in blocks.areas}
    for child in ("sales", "resource", "process"):
        assert by_id[child].parent == "state_model_adaption"
    assert by_id["state_model_adaption"].parent is None
    assert by_id["agents_model"].parent is None


def test_unknown_parent_area_is_rejected():
    raw = {
        "use_case_catalog": {"areas": [{"id": "sales", "parent": "nope"}]},
        "sections": [],
    }
    with pytest.raises(ValueError, match="Unknown parent area of 'sales': nope"):
        parse_building_blocks(raw)


def test_two_level_nesting_is_rejected():
    raw = {
        "use_case_catalog": {
            "areas": [
                {"id": "a", "assignable": False},
                {"id": "b", "assignable": False, "parent": "a"},
                {"id": "c", "parent": "b"},
            ]
        },
        "sections": [],
    }
    with pytest.raises(ValueError, match="nests two levels deep"):
        parse_building_blocks(raw)


def test_assignable_parent_is_rejected():
    raw = {
        "use_case_catalog": {"areas": [{"id": "group", "parent": "x"}, {"id": "x"}]},
        "sections": [],
    }
    with pytest.raises(ValueError, match="Parent area must not be assignable"):
        parse_building_blocks(raw)


@pytest.mark.parametrize("input_id", ["factory-file", "agents-file"])
def test_base_model_inputs_are_fixed(input_id):
    element = building_blocks().elements[input_id]
    assert element.fixed_area == "base_models"
    assert input_id not in building_blocks().assignable()


def test_panels_are_elements():
    assert building_blocks().assignable("panel") == (
        "resource-duplication",
        "resource-failures",
        "process-model",
        "agent-control",
    )


def test_hidden_input_is_not_an_element():
    assert "schedule-name" not in building_blocks().elements


def test_kpis_come_from_the_results_section():
    assert building_blocks().assignable("kpi") == (
        "delivery_reliability",
        "delivery_reliability_finished",
        "orders_completed",
        "actual_hours_display",
        "planned_hours_display",
    )


def test_charts_come_from_the_results_section():
    assert building_blocks().assignable("chart") == (
        "utilization-resource-chart",
        "schedule-timeline",
    )


def test_assignable_inputs_come_from_the_config_section():
    assert set(building_blocks().assignable("input")) == {
        "order-source",
        "order-notification-file",
        "order-amount",
        "availability-plan",
        "start-datetime",
        "time-limit",
        "time-limit-unit",
        "stop-criterion",
    }


def test_every_element_has_a_label_and_a_kind():
    for element in building_blocks().elements.values():
        assert element.label
        assert element.kind in ("input", "panel", "kpi", "chart")


def test_duplicate_element_id_is_rejected():
    raw = {
        "use_case_catalog": {"panels": [{"id": "x"}]},
        "sections": [{"id": "config", "components": [{"id": "x"}]}],
    }
    with pytest.raises(ValueError, match="Duplicate"):
        parse_building_blocks(raw)


def test_unknown_fixed_input_is_rejected():
    raw = {
        "use_case_catalog": {
            "areas": [{"id": "base_models", "assignable": False, "inputs": ["nope"]}]
        },
        "sections": [],
    }
    with pytest.raises(ValueError, match="nope"):
        parse_building_blocks(raw)
