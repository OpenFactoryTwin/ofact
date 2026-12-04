# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Tests for manual_model_generation editor UI components.

This file is a collection of unit tests for the reusable editor components
in ``manual_model_generation/components/``.

Usage example:
    pytest manual_model_generation/tests/test_components.py -q
"""

import pytest
from dash import dcc, html

from ofact_ui.modules.manual_model_generation.components.base import (
    EditorComponent,
    INPUT_FULL,
    field,
)
from ofact_ui.modules.manual_model_generation.components.form import ParameterForm
from ofact_ui.modules.manual_model_generation.components.selection.object_selector import (
    ObjectSelector,
)


# ── base.py ──────────────────────────────────────────────────────────────────


def test_field_helper_returns_div_with_label():
    """field() wraps a label and a Dash component inside an html.Div."""
    comp = dcc.Input(id="test-input", style=INPUT_FULL)
    result = field("My Label", comp)
    assert isinstance(result, html.Div)
    assert len(result.children) == 2
    assert isinstance(result.children[0], html.Label)
    assert result.children[0].children == "My Label"
    assert result.children[1] is comp


def test_field_helper_with_tooltip():
    """field() attaches a tooltip via the title attribute when provided."""
    result = field("Name", dcc.Input(id="test-input"), tooltip="Help text")
    assert result.children[0].title == "Help text"


def test_field_helper_without_tooltip():
    """field() sets no title when tooltip is None."""
    result = field("Name", dcc.Input(id="test-input"))
    assert result.children[0].title is None


def test_editor_component_render_raises():
    """EditorComponent.render() is abstract and raises NotImplementedError."""
    comp = EditorComponent("test-id")
    with pytest.raises(NotImplementedError):
        comp.render()


# ── object_selector.py ────────────────────────────────────────────────────────


def test_object_selector_no_state_model():
    """ObjectSelector with state_model=None renders an empty dropdown."""
    selector = ObjectSelector(None, "Part", "select-part")
    rendered = selector.render()
    assert rendered is not None
    assert isinstance(rendered, html.Div)


def test_object_selector_get_options_empty():
    """get_options() returns an empty list when no StateModel is provided."""
    selector = ObjectSelector(None, "Part", "select-part")
    assert selector.get_options() == []


def test_object_selector_label_defaults_to_class_name():
    """ObjectSelector.label defaults to class_name when not specified."""
    selector = ObjectSelector(None, "Part", "select-part")
    assert selector.label == "Part"


def test_object_selector_custom_label():
    """ObjectSelector.label uses the provided label argument."""
    selector = ObjectSelector(None, "Part", "select-part", label="Choose Part")
    assert selector.label == "Choose Part"


# ── form.py — pure helpers ────────────────────────────────────────────────────


def test_parameter_form_field_id_returns_dict():
    """_field_id returns a pattern-matching dict with type and param keys."""
    form = ParameterForm.__new__(ParameterForm)
    form.id_prefix = "edit-gen"
    fid = form._field_id("name")
    assert fid == {"type": "edit-gen-param", "param": "name"}


def test_parameter_form_format_default_none():
    """_format_default returns None for None and 'empty'."""
    assert ParameterForm._format_default(None) is None
    assert ParameterForm._format_default("empty") is None


def test_parameter_form_format_default_str():
    """_format_default returns string representation for non-empty values."""
    assert ParameterForm._format_default("hello") == "hello"
    assert ParameterForm._format_default(42) == "42"


def test_parameter_form_format_tuple_default():
    """_format_tuple_default joins tuple/list values with commas."""
    assert ParameterForm._format_tuple_default((1, 2, 3)) == "1, 2, 3"
    assert ParameterForm._format_tuple_default(["a", "b"]) == "a, b"


def test_parameter_form_format_tuple_default_none():
    """_format_tuple_default returns None for None and 'empty'."""
    assert ParameterForm._format_tuple_default(None) is None
    assert ParameterForm._format_tuple_default("empty") is None


def test_parameter_form_format_datetime_default():
    """_format_datetime_default formats datetime as ISO string."""
    from datetime import datetime

    dt = datetime(2026, 9, 8, 14, 30, 0)
    assert ParameterForm._format_datetime_default(dt) == "2026-09-08 14:30:00"


def test_parameter_form_format_datetime_default_none():
    """_format_datetime_default returns None for None and 'empty'."""
    assert ParameterForm._format_datetime_default(None) is None
    assert ParameterForm._format_datetime_default("empty") is None


# ── form.py — rendering ────────────────────────────────────────────────────────


def test_parameter_form_render_unknown_class():
    """ParameterForm for an unknown class shows 'No editable parameters'."""
    form = ParameterForm("NonExistentClassXYZ", id_prefix="edit-gen")
    rendered = form.render()
    assert isinstance(rendered, html.Div)
    assert "No editable parameters" in rendered.children


def test_parameter_form_render_part():
    """ParameterForm for Part renders a Div with form fields."""
    form = ParameterForm("Part", id_prefix="edit-part")
    rendered = form.render()
    assert isinstance(rendered, html.Div)
    assert rendered.id == "edit-part-form"


def test_parameter_form_render_has_dict_ids():
    """ParameterForm field IDs are pattern-matching dicts."""
    form = ParameterForm("Part", id_prefix="edit-gen")
    rendered = form.render()
    for child in rendered.children:
        inner = child.children[1]
        comp_id = getattr(inner, "id", None)
        if comp_id is not None:
            assert isinstance(comp_id, dict)
            assert "type" in comp_id
            assert "param" in comp_id
            assert comp_id["type"] == "edit-gen-param"
