# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the dropdown options of the scenario configurator forms.

Fields with a fixed value list (:data:`logic.FIELD_OPTIONS`, values from
the domain enums) render as dropdowns; the others stay free-text inputs.
Loaded values outside the known options stay selectable so no data is
lost; locked options (concepts only) render disabled.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_configurator/test_field_options.py
"""

import dash_bootstrap_components as dbc

from ofact_ui.modules.scenario_configurator import logic, view
from ofact_ui.modules.scenario_configurator.logic import FieldOption
from ofact.twin.agent_control_v2.config.release_config import CriterionType


def test_enum_fields_carry_the_domain_values():
    options = logic.field_options("release.criterion.type")
    assert [o.value for o in options] == [m.value for m in CriterionType]
    assert all(option.locked is False for option in options)


def test_free_text_fields_have_no_options():
    assert logic.field_options("scenario.start") is None
    assert logic.field_options("order_agent.negotiation.reply_deadline") is None
    assert logic.field_options("resource_agent.supported_commitments") is None
    assert logic.field_options("engine.failure_policy_overrides") is None


def test_unknown_current_value_stays_selectable():
    options = logic.field_options("profile", "custom_profile")
    assert [o.value for o in options[:2]] == ["custom_profile", "fast"]
    # empty and YAML-null values add nothing
    assert logic.field_options("profile", "")[0].value == "fast"
    assert logic.field_options("profile", "null")[0].value == "fast"


def test_option_fields_render_as_dropdowns_free_fields_as_inputs():
    select = view._field_control("", "release.trigger.mode", "event")
    assert isinstance(select, dbc.Select)
    assert select.options[0]["value"] == "periodic"

    text_input = view._field_control("", "scenario.tick", "1s")
    assert isinstance(text_input, dbc.Input)


def test_locked_options_render_disabled():
    select = view._field_control(
        "",
        "order_agent.feasibility_strategy",
        "rule",
        options=[FieldOption("rule"), FieldOption("ml", locked=True)],
    )
    assert select.options[1] == {
        "label": "ml",
        "value": "ml",
        "disabled": True,
    }


def test_strategy_kinds_are_locked_until_implemented():
    strategy_paths = [
        path
        for path, options in logic.FIELD_OPTIONS.items()
        if options is logic.STRATEGY_OPTIONS
    ]
    assert len(strategy_paths) == 7
    for path in strategy_paths:
        options = logic.field_options(path)
        assert [(o.value, o.locked) for o in options] == [
            ("rule", False),
            ("preference", True),
            ("ml", True),
        ]


def test_release_trigger_has_the_concepts_only_entry():
    options = logic.field_options("release.trigger.mode")
    assert [(o.value, o.locked) for o in options] == [
        ("periodic", False),
        ("event", False),
        ("parameter_change", True),
    ]


def test_field_info_names_the_locked_concepts():
    info = logic.field_info("release.trigger.mode")
    assert "periodic = review every interval" in info
    assert "parameter_change" in info
    assert "not implemented yet" in info
    # without locked options the plain help text stays
    assert logic.field_info("scenario.start") == logic.field_help("scenario.start")


def test_form_renders_locked_entries_and_their_tooltip():
    release = view._section_form("", logic.default_scenario(), "release")
    selects = [
        node
        for node in _flatten(release, [])
        if type(node).__name__ == "Select" and node.id["path"] == "release.trigger.mode"
    ]
    assert [o["disabled"] for o in selects[0].options] == [False, False, True]
    tooltips = [n for n in _flatten(release, []) if type(n).__name__ == "Tooltip"]
    assert any("parameter_change" in str(t.children) for t in tooltips)
    assert any("not implemented yet" in str(t.children) for t in tooltips)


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


def test_dropdown_values_collect_into_the_scenario_data():
    data = logic.default_scenario()
    fields = dict(logic.section_fields(data, "release"))
    fields["release.trigger.mode"] = "event"
    fields["release.priority.strategy"] = "due_date"
    result = logic.apply_fields(logic.default_scenario(), fields)
    assert result["release"]["trigger"]["mode"] == "event"
    assert result["release"]["priority"]["strategy"] == "due_date"
    assert logic.validate(result) == []


def test_all_option_fields_exist_in_the_default_scenario():
    data = logic.default_scenario()
    paths = {
        path
        for section in logic.FORM_SECTIONS
        for path, _ in logic.section_fields(data, section)
    }
    # the mode of a composite release gate exists only when
    # criterion.type is COMPOSITE (the form follows the loaded type)
    type_followed = {"release.criterion.mode"}
    unknown = sorted(set(logic.FIELD_OPTIONS) - paths - type_followed)
    assert unknown == []


def test_all_option_values_validate_against_the_domain():
    data = logic.default_scenario()
    for path, options in logic.FIELD_OPTIONS.items():
        for option in options:
            if option.locked:
                continue  # concepts only — not accepted by validate()
            if path == "release.criterion.type" and option.value == "COMPOSITE":
                # COMPOSITE needs mode + criteria fields besides the type;
                # the form follows the loaded criterion type (known gap)
                continue
            fields = dict(logic.section_fields(data, path.split(".", 1)[0]))
            fields[path] = option.value
            errors = logic.validate(logic.apply_fields(data, fields))
            assert errors == [], f"{path} = {option.value}: {errors}"
