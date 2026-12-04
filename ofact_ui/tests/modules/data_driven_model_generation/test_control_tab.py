# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the Control tab of the Data-Driven page (agent model).

The agent model adaption module (ADR 0039 — on the scenario configurator
editor core) renders the Control tab instead of an own sidebar page.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_control_tab.py
"""

from ofact_ui.modules.data_driven_model_generation.ui.layout import create_layout


def _find(node, component_id):
    if isinstance(node, (list, tuple)):
        return next(
            (f for f in (_find(item, component_id) for item in node) if f), None
        )
    if getattr(node, "id", None) == component_id:
        return node
    children = getattr(node, "children", None)
    if children is None or isinstance(children, str):
        return None
    return _find(children, component_id)


def _ids(node) -> set[str]:
    if isinstance(node, (list, tuple)):
        return set().union(*(_ids(item) for item in node)) if node else set()
    found = {node.id} if isinstance(getattr(node, "id", None), str) else set()
    children = getattr(node, "children", None)
    if children is not None and not isinstance(children, str):
        found |= _ids(children)
    return found


def test_control_tab_renders_the_editor_without_the_scenario_section():
    control = _find(create_layout(standalone=False), "mg-view-control")
    ids = _ids(control)
    # Every editor control (load/derive/validate/download) is mounted …
    assert {
        "mg-ctl-sc-derive",
        "mg-ctl-sc-validate",
        "mg-ctl-sc-download-button",
    } <= ids
    # … but no "Save to scenario": the button was never wired on the
    # Control tab (scenario files are written by the Scenario Analytics
    # columns); ADR 0039 drops the dead button.
    assert "mg-ctl-sc-save" not in ids


def test_control_tab_groups_its_boxes_into_collapsible_areas():
    """The Control tab shows the same areas/boxes as the SA panels."""
    from ofact_ui.modules.agent_model_adaption import (
        create_layout as adaption_create_layout,
    )
    from ofact_ui.modules.scenario_configurator import view as configurator_view

    control = adaption_create_layout(standalone=False)
    forms = next(
        node
        for node in _wrap(control)
        if isinstance(getattr(node, "id", None), str) and node.id.endswith("-sc-forms")
    )
    nodes = forms.children.children
    areas = [node for node in nodes if type(node).__name__ == "Details"]
    assert [area.children[0].children.children[-1] for area in areas] == [
        "C.1 Agent Specification",
        "C.2 Simulation Execution",
        "C.3 Technical Staff",
    ]
    boxes = [
        node
        for node in _wrap(forms.children.children, [])
        if getattr(node, "className", None) == configurator_view._SECTION_BOX_CLASSES
    ]
    titles = [box.children[0].children for box in boxes]
    # no scenario section on adaption mounts; no separate agents box —
    # its pieces ride inside the role boxes (user, 2026-11-19)
    assert titles == [
        "Release Agent",
        "Order Agent",
        "Resource Agent",
        "Simulation Execution",
        "Runtime",
    ]
    # the Agent Template (profile) heads the agent areas (ADR 0048)
    assert "Profile" not in titles
    table_ids = {
        node.id
        for node in _wrap(boxes[2], [])
        if isinstance(getattr(node, "id", None), str)
    }
    assert {"mg-ctl-sc-order-pool"} <= {
        node.id
        for node in _wrap(boxes[0], [])
        if isinstance(getattr(node, "id", None), str)
    }
    assert {"mg-ctl-sc-agents", "mg-ctl-sc-add-agent"} <= table_ids


def _wrap(node, out=None):
    out = [] if out is None else out
    if isinstance(node, (list, tuple)):
        for item in node:
            _wrap(item, out)
        return out
    out.append(node)
    children = getattr(node, "children", None)
    if children is None or isinstance(children, str):
        return out
    return _wrap(children, out)


def test_standalone_editor_shows_the_scenario_section():
    from ofact_ui.modules.agent_model_adaption import CONTROL_SECTIONS
    from ofact_ui.modules.scenario_configurator import logic

    assert "scenario" in logic.FORM_SECTIONS
    assert "scenario" not in CONTROL_SECTIONS
    assert len(CONTROL_SECTIONS) == len(logic.FORM_SECTIONS) - 1


def test_agent_model_is_no_sidebar_entry_or_route():
    import index
    from layout import NAV_ROUTES

    assert ("/agent-model" in index.ROUTE_TO_NAV, "nav-agent-model" in NAV_ROUTES) == (
        False,
        False,
    )
