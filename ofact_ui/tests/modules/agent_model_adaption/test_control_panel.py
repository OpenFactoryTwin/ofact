# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the "agent-control" panel of a Scenario Analytics column.

The Agents Model Adaption area mounts the agent model adaption editor
(ADR 0039 sections, ADR 0038 panel) in its own ``{prefix}-ctl-sc-*`` id
namespace, so the column's "Save scenario" button keeps its plain
``{prefix}-sc-*`` ids (E-021, ADR 0039).

Usage example:
    pytest -q ofact_ui/tests/modules/agent_model_adaption/test_control_panel.py
"""

import dash

from ofact_ui.modules.agent_model_adaption import (
    control_panel,
    register_control_panels,
)


def _flatten(node, out):
    if isinstance(node, (list, tuple)):
        for item in node:
            _flatten(item, out)
        return out
    out.append(node)
    children = getattr(node, "children", None)
    if children is None or isinstance(children, str):
        return out
    return _flatten(children, out)


def _ids(fragment) -> set[str]:
    return {
        node.id
        for node in _flatten(fragment, [])
        if isinstance(getattr(node, "id", None), str)
    }


def test_control_panel_mounts_the_control_editor_ids():
    ids = _ids(control_panel("sa-s1"))
    assert {
        "sa-s1-ctl-sc-upload",
        "sa-s1-ctl-sc-derive",
        "sa-s1-ctl-sc-validate",
        "sa-s1-ctl-sc-download-button",
        "sa-s1-ctl-sc-store-loaded",
        "sa-s1-ctl-sc-order-pool",
        "sa-s1-ctl-sc-agents",
        "sa-s1-ctl-sc-add-agent",
        "sa-s1-ctl-sc-messages",
    } <= ids


def test_control_panel_keeps_the_save_button_ids_free():
    ids = _ids(control_panel("sa-s1"))
    assert not [i for i in ids if i.startswith("sa-s1-sc-")]


def test_control_panel_fields_carry_the_ctl_prefix():
    prefixes = {
        node.id["pfx"]
        for node in _flatten(control_panel("sa-s1"), [])
        if isinstance(getattr(node, "id", None), dict) and "pfx" in node.id
    }
    assert prefixes == {"sa-s1-ctl"}


def test_control_panel_groups_its_boxes_into_collapsible_areas():
    """Collapsible "C." areas (collapsed by default) with one box per section.

    The former Agents box splits across its role boxes (user,
    2026-11-19): the order pool field and Order Pool card ride in the
    Release box, the Order Agent card in its box, the ResourceAgent
    table + button + card in the Resource Agent box. The system fields
    ride inside the Release box too; no scenario section on adaption
    mounts.
    """
    from ofact_ui.modules.scenario_configurator import view

    nodes = _forms_of(control_panel("sa-s1")).children.children
    areas = [node for node in nodes if type(node).__name__ == "Details"]
    assert [area.children[0].children.children[-1] for area in areas] == [
        "C.1 Agent Specification",
        "C.2 Simulation Execution",
        "C.3 Technical Staff",
    ]
    # default collapsed
    assert all(not area.to_plotly_json()["props"].get("open") for area in areas)

    boxes = [
        node
        for node in _flatten(nodes, [])
        if getattr(node, "className", None) == view._SECTION_BOX_CLASSES
    ]
    titles = [box.children[0].children for box in boxes]
    assert titles == [
        "Release Agent",
        "Order Agent",
        "Resource Agent",
        "Simulation Execution",
        "Runtime",
    ]
    # the Agent Template (profile) heads the agent areas (ADR 0048)
    assert "Profile" not in titles
    assert "Agents" not in titles
    assert "Scenario" not in titles
    assert "System" not in titles

    def _ids_in(box):
        return {
            node.id
            for node in _flatten(box, [])
            if isinstance(getattr(node, "id", None), str)
        }

    # the Release box carries the system fields + the order pool field
    release_ids = {
        node.id["path"]
        for node in _flatten(boxes[0], [])
        if isinstance(getattr(node, "id", None), dict)
    }
    assert any(path.startswith("system.") for path in release_ids)
    assert "sa-s1-ctl-sc-order-pool" in _ids_in(boxes[0])
    # the Resource Agent box carries the agents table and its add button
    table_ids = _ids_in(boxes[2])
    assert {"sa-s1-ctl-sc-agents", "sa-s1-ctl-sc-add-agent"} <= table_ids
    # each of the three role boxes shows its overview card
    cards = {
        box.children[0].children: {
            node.children
            for node in _flatten(box, [])
            if isinstance(getattr(node, "style", None), dict)
            and "fontWeight" in node.style
            and "margin" in node.style  # the role name; chips have none
        }
        for box in boxes[:3]
    }
    assert cards["Release Agent"] == {"Order Pool"}
    assert cards["Order Agent"] == {"Order Agent"}
    assert cards["Resource Agent"] == {"Resource Agent"}

    # the card sits directly under the box title, before the section fields
    card_index = next(
        i
        for i, node in enumerate(_flatten(boxes[0], []))
        if isinstance(getattr(node, "style", None), dict)
        and "fontWeight" in node.style
        and "margin" in node.style
    )
    first_field_index = next(
        i
        for i, node in enumerate(_flatten(boxes[0], []))
        if isinstance(getattr(node, "id", None), dict)
        and str(node.id.get("path", "")).startswith("release.")
    )
    assert card_index < first_field_index


def test_stacked_boxes_render_the_same_fields_as_the_tabs():
    from ofact_ui.modules.agent_model_adaption import CONTROL_SECTIONS
    from ofact_ui.modules.scenario_configurator import logic, view

    data = logic.default_scenario()

    def _field_ids(fragment):
        return {
            repr(node.id)
            for node in _flatten(fragment, [])
            if isinstance(getattr(node, "id", None), dict) and "path" in node.id
        }

    tabs = view.build_forms("sa-s1-ctl", data, CONTROL_SECTIONS)
    boxes = view.build_forms("sa-s1-ctl", data, CONTROL_SECTIONS, stacked=True)
    # same fields, same ids — collect() and the save flows are unaffected
    assert _field_ids(tabs) == _field_ids(boxes)


def _forms_of(fragment):
    """The editor's forms container (``{prefix}-sc-forms``)."""
    return next(
        node
        for node in _flatten(fragment, [])
        if isinstance(getattr(node, "id", None), str) and node.id.endswith("-sc-forms")
    )


def test_store_rerender_keeps_the_box_design():
    """The store→forms callback re-renders stacked, not tabs.

    On mount the ``store-loaded`` input fires and replaces the initial
    DOM (the bug the user saw: boxes flash briefly, then tabs overwrite
    them). The re-render must build the same one box per section design.
    """
    import json

    from dash import html

    from ofact_ui.modules.scenario_configurator import view as editor_view

    app = dash.Dash("test-store-rerender", suppress_callback_exceptions=True)
    app.layout = html.Div("test")
    register_control_panels(app, ["sa-s1"])
    client = app.server.test_client()
    deps = json.loads(client.get("/_dash-dependencies").data)
    dep = next(d for d in deps if d["output"] == "sa-s1-ctl-sc-forms.children")

    body = {
        "output": dep["output"],
        # single-output callbacks take the outputs spec as a dict (only
        # multi-output callbacks take a list)
        "outputs": {"id": "sa-s1-ctl-sc-forms", "property": "children"},
        "inputs": [
            {"id": "sa-s1-ctl-sc-store-loaded", "property": "data", "value": None}
        ],
        "changedPropIds": ["sa-s1-ctl-sc-store-loaded.data"],
        "state": [],
    }
    resp = client.post("/_dash-update-component", json=body)
    assert resp.status_code == 200
    children = json.loads(resp.data)["response"]["sa-s1-ctl-sc-forms"]["children"]

    types = set()
    boxes = 0
    headers = 0
    str_ids = set()

    def walk(node):
        nonlocal boxes, headers
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return
        types.add(node.get("type"))
        props = node.get("props") or {}
        if props.get("className") == "border rounded p-2":
            boxes += 1
        if props.get("className") == editor_view._AREA_HEADER_CLASSES:
            headers += 1
        if isinstance(props.get("id"), str):
            str_ids.add(props["id"])
        for value in props.values():
            walk(value)

    walk(children)
    assert "Tabs" not in types
    # three collapsible areas, collapsed by default
    assert types >= {"Details", "Summary"}
    # C.1: Release (system + order pool folded in), Order Agent,
    # Resource Agent (with the agents table) — C.2: Simulation
    # Execution — C.3: Runtime (no agents box anymore; the Agent Template
    # moved into the header above the areas, ADR 0048)
    assert boxes == 5
    assert headers == 3
    # the agents-area ids keep existing wherever they sit — collect()
    # and the add-agent callback read them
    assert "sa-s1-ctl-sc-order-pool" in str_ids
    assert "sa-s1-ctl-sc-agents" in str_ids
    assert "sa-s1-ctl-sc-add-agent" in str_ids


def test_register_control_panels_wires_the_editor_callbacks():
    app = dash.Dash("test-register", suppress_callback_exceptions=True)
    register_control_panels(app, ["sa-s1"])

    referenced = set()
    for key, entry in app.callback_map.items():
        referenced |= {output.split(".")[0] for output in key.strip(".").split("...")}
        referenced |= {
            item["id"]
            for item in entry["inputs"] + entry.get("state", [])
            if isinstance(item.get("id"), str)
        }
    assert {
        "sa-s1-ctl-sc-store-loaded",
        "sa-s1-ctl-sc-forms",
        "sa-s1-ctl-sc-validate",
    } <= referenced


def test_register_control_panels_wires_no_save_per_scenario():
    app = dash.Dash("test-register", suppress_callback_exceptions=True)
    register_control_panels(app, ["sa-s1"])

    referenced = set()
    for key, entry in app.callback_map.items():
        referenced |= {output.split(".")[0] for output in key.strip(".").split("...")}
        referenced |= {
            item["id"]
            for item in entry["inputs"] + entry.get("state", [])
            if isinstance(item.get("id"), str)
        }
    # The scenario file is written by the column's "Save scenario" button
    # (analytics.callbacks.simulation), not by the Control panel
    assert "sa-s1-ctl-sc-save" not in referenced
    assert "sa-s1-sc-save" not in referenced
