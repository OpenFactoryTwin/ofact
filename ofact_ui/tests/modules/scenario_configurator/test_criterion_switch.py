# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the live switch of the release criterion type (b5).

Selecting another ``release.criterion.type`` in the form collects the
current values, re-seeds the criterion fields for the new type and
re-renders the form via the store (COMPOSITE keeps the previous
criterion as its first sub-criterion).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_configurator/test_criterion_switch.py
"""

import json

import dash

from ofact_ui.modules.scenario_configurator import logic, view


def test_switch_to_immediate_drops_the_conwip_fields():
    result = logic.switch_criterion_type(logic.default_scenario(), "IMMEDIATE")
    assert result["release"]["criterion"]["type"] == "IMMEDIATE"
    assert "target_con_wip" not in result["release"]["criterion"]
    assert logic.validate(result) == []


def test_switch_back_to_conwip_seeds_the_target():
    immediate = logic.switch_criterion_type(logic.default_scenario(), "IMMEDIATE")
    result = logic.switch_criterion_type(immediate, "CONWIP")
    criterion = result["release"]["criterion"]
    assert criterion["type"] == "CONWIP"
    assert criterion["target_con_wip"] == 4  # like default_scenario()
    assert logic.validate(result) == []


def test_switch_to_composite_keeps_the_previous_criterion():
    result = logic.switch_criterion_type(logic.default_scenario(), "COMPOSITE")
    criterion = result["release"]["criterion"]
    assert criterion["type"] == "COMPOSITE"
    assert criterion["mode"] == "AND_STRICT"
    assert criterion["criteria"] == [
        {
            "type": "CONWIP",
            "target_con_wip": 4,
            "wip_measure": "RELEASED_ORDERS_IN_PROGRESS",
        }
    ]
    paths = [path for path, _ in logic.section_fields(result, "release")]
    assert {"release.criterion.mode", "release.criterion.criteria"} <= set(paths)
    assert logic.validate(result) == []


def test_switch_to_conwip_keeps_an_edited_target():
    edited = logic.apply_fields(
        logic.default_scenario(), {"release.criterion.target_con_wip": "7"}
    )
    result = logic.switch_criterion_type(edited, "CONWIP")
    assert result["release"]["criterion"]["target_con_wip"] == 7


def test_unknown_type_leaves_the_data_unchanged():
    data = logic.default_scenario()
    assert logic.switch_criterion_type(data, "CUSTOM") is data


def test_the_switch_callback_is_wired_per_editor_prefix():
    from ofact_ui.modules.agent_model_adaption import (
        view as adaption_view,
    )

    app = dash.Dash("test-wiring", suppress_callback_exceptions=True)
    view.register_callbacks(app, standalone=False, prefixes=[""])
    adaption_view.register_callbacks(app, standalone=False)
    wired = []
    for entry in app.callback_map.values():
        for item in entry["inputs"]:
            component_id = item.get("id")
            if not isinstance(component_id, str) or not component_id.startswith("{"):
                continue
            try:
                parsed = json.loads(component_id)
            except ValueError:
                continue
            if parsed.get("path") == "release.criterion.type":
                wired.append(parsed["pfx"])
    assert sorted(wired) == ["", "mg-ctl"]


def _ids_of(component, found=None):
    found = set() if found is None else found
    component_id = getattr(component, "id", None)
    if isinstance(component_id, str):
        found.add(component_id)
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, str):
            _ids_of(child, found)
    return found


def _outputs_by_trigger(prefix):
    app = dash.Dash("test-baseline", suppress_callback_exceptions=True)
    view.register_editors(app, [prefix], sections=None, save_to_scenario=False)
    outputs = {}
    for key, entry in app.callback_map.items():
        for item in entry["inputs"]:
            outputs.setdefault(item.get("id"), []).append(key)
    return outputs


def test_the_editor_keeps_a_baseline_store():
    layout = view.create_layout(standalone=False, prefix="sa-s1-ctl")

    assert "sa-s1-ctl-sc-store-baseline" in _ids_of(layout)


def test_the_criterion_switch_leaves_the_baseline_alone():
    outputs = _outputs_by_trigger("sa-s1-ctl")
    switch = json.dumps(
        {"path": "release.criterion.type", "pfx": "sa-s1-ctl", "type": "sc-field"},
        separators=(",", ":"),
        sort_keys=True,
    )

    switch_keys = [
        key for item_id, keys in outputs.items() if item_id == switch for key in keys
    ]
    assert switch_keys
    assert all("store-baseline" not in key for key in switch_keys)


def test_upload_and_derive_write_the_baseline():
    outputs = _outputs_by_trigger("sa-s1-ctl")

    for trigger in ("sa-s1-ctl-sc-upload", "sa-s1-ctl-sc-derive"):
        assert any("sa-s1-ctl-sc-store-baseline" in key for key in outputs[trigger])
