# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the Agent Template and Agent Variants of the panel (T-0269).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_configurator/test_template_switch.py
"""

import dash
from dash import no_update

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact_ui.modules.agent_model_adaption.view import CONTROL_SECTIONS
from ofact_ui.modules.scenario_configurator import logic, view

_PREFIX = "sa-t-ctl"


def _ids(component, found=None):
    found = set() if found is None else found
    component_id = getattr(component, "id", None)
    if component_id is not None:
        found.add(str(component_id) if isinstance(component_id, dict) else component_id)
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and not isinstance(child, str):
            _ids(child, found)
    return found


def _find(component, component_id):
    if getattr(component, "id", None) == component_id:
        return component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and not isinstance(child, str):
            hit = _find(child, component_id)
            if hit is not None:
                return hit
    return None


def _stacked_forms(data=None):
    return view.build_forms(
        _PREFIX, data or logic.default_scenario(), CONTROL_SECTIONS, stacked=True
    )


def _profile_id():
    return str({"type": "sc-field", "path": "profile", "pfx": _PREFIX})


def test_a_switched_scenario_runs_with_the_market_values():
    data = logic.normalize(logic.default_scenario())

    config = ScenarioConfig.from_dict(logic.apply_template(data, "market"))

    assert config.profile == "market"
    assert config.system.oa_mode.value == "pool"
    assert config.system.oa_pool_size == 3


def test_the_header_carries_the_template_and_each_agent_box_its_variant():
    forms = _stacked_forms()
    header_ids = _ids(_find(forms, f"{_PREFIX}-sc-agent-header"))
    all_ids = _ids(forms)

    assert _profile_id() in header_ids
    for agent in ("release_agent", "order_agent", "resource_agent"):
        # the variants sit in the agent boxes (user, 2026-12-02)
        assert f"{_PREFIX}-sc-variant-{agent}" not in header_ids
        assert f"{_PREFIX}-sc-variant-{agent}" in all_ids


def test_every_agent_box_can_be_collapsed():
    from dash import html

    def details(node, found):
        if isinstance(node, (list, tuple)):
            for item in node:
                details(item, found)
            return found
        if isinstance(node, html.Details):
            found.append(node)
        children = getattr(node, "children", None)
        if children is not None and not isinstance(children, str):
            details(children, found)
        return found

    titles = [
        node.children[0].children
        for node in details(_stacked_forms(), [])
        if isinstance(node.children[0], html.Summary)
        and isinstance(node.children[0].children, str)
    ]

    assert {"Release Agent", "Order Agent", "Resource Agent"} <= set(titles)


def test_the_agent_variants_offer_only_default():
    variant = _find(_stacked_forms(), f"{_PREFIX}-sc-variant-order_agent")

    assert [option["value"] for option in variant.options] == ["Default"]


def test_the_template_shows_how_many_fields_it_presets():
    count = _find(_stacked_forms(), f"{_PREFIX}-sc-template-count")

    assert count.children == "11 / 57"


def test_the_profile_field_is_no_longer_in_technical_staff():
    forms = _stacked_forms()
    header = _find(forms, f"{_PREFIX}-sc-agent-header")

    all_profile = [i for i in _ids(forms) if i == _profile_id()]
    assert all_profile == [_profile_id()]
    assert _profile_id() in _ids(header)


def _switch_template():
    app = dash.Dash("test-template", suppress_callback_exceptions=True)
    view.register_editors(
        app,
        [_PREFIX],
        sections=CONTROL_SECTIONS,
        save_to_scenario=False,
        stacked=True,
    )
    profile_input = '{"path":"profile","pfx":"' + _PREFIX + '","type":"sc-field"}'
    return next(
        entry["callback"].__wrapped__
        for entry in app.callback_map.values()
        if any(item["id"] == profile_input for item in entry["inputs"])
    )


def test_switching_the_template_writes_its_preset_fields():
    switch = _switch_template()
    loaded = logic.default_scenario()

    result = switch("market", [], [], None, None, loaded)

    assert result["profile"] == "market"
    assert result["system"]["oa_mode"] == "pool"


def test_selecting_the_current_template_changes_nothing():
    switch = _switch_template()
    loaded = logic.default_scenario()

    assert switch(loaded["profile"], [], [], None, None, loaded) is no_update


def _paths_in(component):
    found = []
    component_id = getattr(component, "id", None)
    if isinstance(component_id, dict) and component_id.get("type") == "sc-field":
        found.append(component_id["path"])
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and not isinstance(child, str):
            found += _paths_in(child)
    return found


def _controls(component):
    found = {}
    component_id = getattr(component, "id", None)
    if isinstance(component_id, dict) and component_id.get("type") == "sc-field":
        found[component_id["path"]] = component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and not isinstance(child, str):
            found.update(_controls(child))
    return found


def _rows(component):
    found = {}
    component_id = getattr(component, "id", None)
    if isinstance(component_id, dict) and component_id.get("type") == "sc-field-row":
        found[component_id["path"]] = component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and not isinstance(child, str):
            found.update(_rows(child))
    return found


def test_the_agent_boxes_show_all_fifteen_areas():
    forms = _stacked_forms()

    found = [
        number
        for number in range(1, 16)
        if _find(forms, f"{_PREFIX}-sc-area-{number}") is not None
    ]

    assert found == list(range(1, 16))


def test_an_area_lists_procedure_before_sizing():
    area = _find(_stacked_forms(), f"{_PREFIX}-sc-area-9")

    paths = _paths_in(area)

    assert paths.index("order_agent.request_timing.anchor") < paths.index(
        "order_agent.request_timing.depth_n"
    )


def test_fixed_fields_are_read_only():
    controls = _controls(_stacked_forms())

    assert controls["order_agent.feasibility_strategy"].disabled
    assert not controls["order_agent.retry_budget"].disabled


def test_a_dependent_field_starts_hidden_when_its_gate_does_not_match():
    rows = _rows(_stacked_forms())

    assert rows["order_agent.utilization_horizon"].style == {"display": "none"}


def test_a_dependent_field_appears_when_its_gate_matches():
    data = logic.apply_fields(
        logic.default_scenario(), {"order_agent.vap_selection_rule": "least_utilized"}
    )

    rows = _rows(_stacked_forms(data))

    assert rows["order_agent.utilization_horizon"].style == {}


def test_changing_a_gate_updates_the_dependent_rows():
    ids = [{"type": "sc-field", "path": "order_agent.request_timing.anchor"}]
    row_ids = [{"type": "sc-field-row", "path": "order_agent.request_timing.lead_time"}]

    assert view.dependent_row_styles(["end_minus_lead_time"], ids, row_ids) == [{}]
    assert view.dependent_row_styles(["commit"], ids, row_ids) == [{"display": "none"}]


def _field_values(component):
    found = []
    component_id = getattr(component, "id", None)
    if isinstance(component_id, dict) and component_id.get("type") == "sc-field":
        found.append((component_id, component.value))
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and not isinstance(child, str):
            found += _field_values(child)
    return found


def test_an_unchanged_stacked_form_collects_the_same_data_as_the_tabs():
    data = logic.normalize(logic.default_scenario())
    stacked = _field_values(view.build_forms(_PREFIX, data, CONTROL_SECTIONS, True))
    tabs = _field_values(view.build_forms(_PREFIX, data, CONTROL_SECTIONS, False))

    def collected(fields):
        ids = [field_id for field_id, _ in fields]
        values = [value for _, value in fields]
        return view.collect(_PREFIX, data, ids, values, None, None)

    assert collected(stacked) == collected(tabs)
