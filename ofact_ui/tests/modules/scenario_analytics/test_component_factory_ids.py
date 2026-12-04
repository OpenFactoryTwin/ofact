# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the component ids of the ComponentFactory.

The run callback reads the order source, stopping criterion and time limit
unit by their prefixed ids, so the pickers must carry exactly those ids.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_component_factory_ids.py
"""

import pytest

from ofact_ui.modules.scenario_analytics.components import ComponentFactory


def _ids(node, out):
    if isinstance(node, (list, tuple)):
        for item in node:
            _ids(item, out)
        return out
    component_id = getattr(node, "id", None)
    if isinstance(component_id, str):
        out.add(component_id)
    children = getattr(node, "children", None)
    if children is not None and not isinstance(children, str):
        _ids(children, out)
    return out


@pytest.mark.parametrize(
    ("comp_type", "field"),
    [
        ("radio_order_source", "order-source"),
        ("radio_stop_criterion", "stop-criterion"),
        ("dropdown_input", "time-limit-unit"),
    ],
)
def test_picker_carries_the_prefixed_field_id(comp_type, field):
    component = ComponentFactory.create({"type": comp_type, "id": f"sa-s1-{field}"})
    assert f"sa-s1-{field}" in _ids(component, set())


def test_other_dropdown_keeps_its_own_id():
    component = ComponentFactory.create(
        {"type": "dropdown_input", "id": "sa-s1-availability-plan"}
    )
    assert _ids(component, set()) == {"sa-s1-availability-plan"}
