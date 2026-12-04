# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the results of a Use Case Template (T-0173).

The results card of a column shows the KPIs, charts and process visualization of
its Use Case Template; a template change applies at once (ADR 0038 §5, option C).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_config_apply.py
"""

from ofact_ui.modules.scenario_analytics.config_apply import (
    result_styles,
    use_case_styles,
)
from ofact_ui.modules.scenario_analytics.layouts.builder import LayoutBuilder

_HIDE = {"display": "none"}


def test_configured_kpis_are_shown_in_template_order():
    styles = result_styles({"kpis": ["orders_completed", "delivery_reliability"]})
    assert styles["orders_completed-card"] == {"order": 1}
    assert styles["delivery_reliability-card"] == {"order": 2}


def test_other_kpis_are_hidden():
    styles = result_styles({"kpis": ["orders_completed"]})
    assert styles["actual_hours_display-card"] == _HIDE


def test_configured_charts_are_shown_in_template_order():
    styles = result_styles(
        {"charts": ["schedule-timeline", "utilization-resource-chart"]}
    )
    assert styles["schedule-timeline-card"] == {"order": 1}
    assert styles["utilization-resource-chart-card"] == {"order": 2}


def test_process_visualization_can_be_switched_off():
    assert (
        result_styles({"process_visualization": False})["physical-model-wrap"] == _HIDE
    )


def test_process_visualization_is_shown_by_default():
    assert result_styles({})["physical-model-wrap"] == {"display": "block"}


def test_template_change_reaches_an_open_column():
    info = {"mode": "replay", "use_case": "u", "layout": {}}
    before = use_case_styles(info, {"results": {"kpis": ["orders_completed"]}})
    after = use_case_styles(info, {"results": {"kpis": ["delivery_reliability"]}})
    assert before["orders_completed-card"] == {"order": 1}
    assert after["orders_completed-card"] == _HIDE
    assert after["delivery_reliability-card"] == {"order": 1}


def test_results_body_is_a_flex_column():
    card = LayoutBuilder({}, None)._create_section(
        {
            "id": "sa-s1-results",
            "title": "Results",
            "icon": "fa",
            "components": [],
        }
    )
    assert card.children[1].style == {"display": "flex", "flexDirection": "column"}
