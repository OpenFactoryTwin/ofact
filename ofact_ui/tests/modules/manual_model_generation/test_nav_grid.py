# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the manual-creation nav grid.

The nav grid is owned by manual_model_generation (``components/nav_grid.py``)
and rendered inside data_driven_model_generation's pipeline panel in manual
creation mode. The grid is styled with dash-bootstrap-components and
Bootstrap utility classes only, so these tests pin component types and
raw component properties (column breakpoints, button colour and size,
pattern-matching ids) — dbc generates the Bootstrap class names
client-side, so only the raw properties are observable from Python. The
second-level data per domain area and the ``nav_selection_text`` lookup
used by the accordion callback are pinned here too. The shared Manually
header mounted above the cards is pinned in its own suite,
``test_manually_header.py``; here only its position and its grid mount
title/actions are asserted.

Usage example:
    pytest -q ofact_ui/tests/modules/manual_model_generation/test_nav_grid.py
"""

import dash_bootstrap_components as dbc
import pytest
from dash import html

from ofact_ui.modules.manual_model_generation.components.nav_grid import (
    _NAV_ITEMS,
    nav_grid,
    nav_selection_text,
    subpanel_visibility,
    tile_route,
)

_AREA_ORDER = ["sales", "processes", "resources", "parts", "basic_elements"]


def _cols(scene):
    """Return the ``dbc.Col`` grid cells of the scene card."""
    return scene.children.children.children


def _area_buttons(scene):
    """Return the area-card buttons, one per grid cell."""
    return [cell.children[0] for cell in _cols(scene)]


def _subpanels_by_area():
    panels = {}
    for cell in _cols(nav_grid().children[1]):
        for child in cell.children:
            if getattr(child, "id", {}).get("type") == "mg-nav-subpanel":
                panels[child.id["index"]] = child
    return panels


def test_domain_areas_and_labels():
    assert [(i["key"], i["label"]) for i in _NAV_ITEMS] == [
        ("sales", "Sales"),
        ("processes", "Processes"),
        ("resources", "Resources"),
        ("parts", "Parts"),
        ("basic_elements", "Basic Elements"),
    ]


def test_second_level_keys_per_area():
    children = {i["key"]: [c["key"] for c in i["children"]] for i in _NAV_ITEMS}
    assert children["sales"] == [
        "feature",
        "feature_cluster",
        "customer",
        "order",
    ]
    assert children["processes"] == [
        "process",
        "process_model",
        "process_time_model",
        "quality_model",
        "transition_model",
        "resource_model",
        "transformation_model",
    ]
    assert children["resources"] == [
        "stationary_resources",
        "non_stationary_resources",
    ]
    assert children["parts"] == []
    assert children["basic_elements"] == ["entity_part_type"]


def test_second_level_labels_match_the_nav_items():
    labels = {c["key"]: c["label"] for i in _NAV_ITEMS for c in i["children"]}
    assert labels == {
        "feature": "Feature",
        "feature_cluster": "Feature Cluster",
        "customer": "Customer",
        "order": "Order",
        "process": "Process",
        "process_model": "Priority Chart/ Model",
        "process_time_model": "Process Time Model",
        "quality_model": "Quality Model",
        "transition_model": "Transition Model",
        "resource_model": "Resource Model",
        "transformation_model": "Transformation Model",
        "stationary_resources": "Stationary Resources",
        "non_stationary_resources": "Non Stationary Resources",
        "entity_part_type": "Entity / Part Type",
    }


def test_grid_starts_hidden_with_card_scene_and_selection():
    grid = nav_grid()
    assert grid.id == "mg-manual-nav-grid"
    assert grid.style == {"display": "none"}
    assert isinstance(grid.children[1], dbc.Card)


def test_header_mounts_first_and_pins_header_ids():
    header, scene, selection = nav_grid().children
    assert getattr(header, "id", None) is None
    assert getattr(header, "className", "") == ""
    assert isinstance(scene, dbc.Card)
    assert selection.id == "mg-nav-grid-selection"
    assert [getattr(c, "id", None) for c in header.children] == [
        None,
        "mg-ma-store-refresh",
        "mg-ma-store-loaded-ref",
    ]


def test_header_title_is_manually_and_actions_stay_off():
    header = nav_grid().children[0]
    title_row = header.children[0]
    assert title_row.children[0].children == "Manual Model Generation"
    assert title_row.children[1].id == "mg-ma-msg"
    cluster = title_row.children[2]
    assert [getattr(c, "id", None) for c in cluster.children] == [
        None,
        "mg-ma-dd-state-model",
        "mg-ma-panel-new",
    ]
    assert "mg-ma-btn-save" not in [getattr(c, "id", None) for c in cluster.children]


def test_picker_is_right_flex_cluster():
    cluster = nav_grid().children[0].children[0].children[2]
    assert cluster.style["display"] == "flex"
    assert cluster.style["gap"] == "8px"
    assert cluster.style["alignItems"] == "center"


def test_scene_is_a_card_body_row_grid():
    scene = nav_grid().children[1]
    assert isinstance(scene, dbc.Card)
    assert "className" not in scene.to_plotly_json()["props"]
    body = scene.children
    assert isinstance(body, dbc.CardBody)
    row = body.children
    assert isinstance(row, dbc.Row)
    assert row.className == "g-3"
    assert len(row.children) == 5


def test_columns_realise_the_pyramid_breakpoints():
    for cell, area in zip(_cols(nav_grid().children[1]), _AREA_ORDER):
        expected = {
            "sales": {"width": 12},
            "processes": {"width": 12},
            "resources": {"md": 6},
            "parts": {"md": 6},
            "basic_elements": {"width": 12},
        }[area]
        props = cell.to_plotly_json()["props"]
        assert {key: props[key] for key in expected} == expected
        assert not (set(props) - set(expected) - {"children"})


def test_cells_carry_area_cards_in_pyramid_order():
    buttons = _area_buttons(nav_grid().children[1])
    assert [button.id["index"] for button in buttons] == _AREA_ORDER
    assert all(isinstance(button, dbc.Button) for button in buttons)


def test_area_cards_are_full_width_light_buttons():
    for button, area in zip(_area_buttons(nav_grid().children[1]), _AREA_ORDER):
        props = button.to_plotly_json()["props"]
        assert props["id"] == {"type": "mg-nav-button", "index": area}
        assert props["n_clicks"] == 0
        assert props["type"] == "button"
        assert props["color"] == "light"
        assert "w-100" in props["className"]
        assert "text-start" in props["className"]
        assert "bg-secondary-subtle" in props["className"]


def _components(component):
    yield component
    children = getattr(component, "children", None)
    if not isinstance(children, list):
        children = [children]
    for child in children:
        if hasattr(child, "to_plotly_json"):
            yield from _components(child)


def test_tree_carries_no_custom_nav_classnames():
    for component in _components(nav_grid()):
        assert not (getattr(component, "className", None) or "").startswith("mg-nav")


def test_subpanels_start_hidden_and_carry_area_index():
    panels = _subpanels_by_area()
    assert set(panels) == {"sales", "processes", "resources", "basic_elements"}
    for area, panel in panels.items():
        assert isinstance(panel, html.Div)
        assert panel.hidden is True
        assert panel.id == {"type": "mg-nav-subpanel", "index": area}


def test_subpanel_wrapper_stays_clear_of_display_utilities():
    # Bootstrap display utilities are !important and would override the
    # [hidden] reboot rule the exclusive accordion depends on
    for panel in _subpanels_by_area().values():
        assert getattr(panel, "className", None) is None


def test_parts_area_has_no_subpanel():
    assert "parts" not in _subpanels_by_area()
    parts_cell = _cols(nav_grid().children[1])[3]
    assert len(parts_cell.children) == 1


def test_sub_button_ids_combine_area_and_child_key():
    panel = _subpanels_by_area()["resources"]
    ids = [button.id["index"] for button in panel.children]
    assert ids == [
        "resources:stationary_resources",
        "resources:non_stationary_resources",
    ]


def test_sub_buttons_are_outlined_small_and_secondary():
    panel = _subpanels_by_area()["processes"]
    for button in panel.children:
        assert isinstance(button, dbc.Button)
        props = button.to_plotly_json()["props"]
        assert props["n_clicks"] == 0
        assert props["type"] == "button"
        assert props["color"] == "secondary"
        assert props["outline"] is True
        assert props["size"] == "sm"


def test_selection_text_for_area_card_click():
    assert nav_selection_text({"type": "mg-nav-button", "index": "sales"}) == "sales"


def test_selection_text_for_second_level_click():
    assert (
        nav_selection_text(
            {"type": "mg-nav-sub-button", "index": "processes:process_time_model"}
        )
        == "Processes / Process Time Model"
    )


def test_selection_text_for_unknown_second_level_index():
    assert (
        nav_selection_text({"type": "mg-nav-sub-button", "index": "sales:unknown"})
        == "sales:unknown"
    )


def test_tile_route_targets_process_model_only():
    assert (
        tile_route({"type": "mg-nav-sub-button", "index": "processes:process_model"})
        == "/model-generation/manually"
    )


def test_tile_route_returns_none_for_other_second_level_tiles():
    assert (
        tile_route({"type": "mg-nav-sub-button", "index": "processes:process"}) is None
    )


def test_tile_route_returns_none_for_area_card_clicks():
    assert tile_route({"type": "mg-nav-button", "index": "processes"}) is None


def _all_hidden():
    return [True] * 4


def _sales_open():
    return [False, True, True, True]


def test_visibility_opens_only_clicked_area():
    visible = subpanel_visibility(
        {"type": "mg-nav-button", "index": "sales"}, _all_hidden()
    )
    assert visible == [False, True, True, True]


def test_visibility_toggle_closes_open_area():
    closed = subpanel_visibility(
        {"type": "mg-nav-button", "index": "sales"}, _sales_open()
    )
    assert closed == [True, True, True, True]


def test_visibility_is_exclusive():
    switched = subpanel_visibility(
        {"type": "mg-nav-button", "index": "processes"}, _sales_open()
    )
    assert switched == [True, False, True, True]


def test_visibility_closes_all_for_area_without_second_level():
    closed = subpanel_visibility(
        {"type": "mg-nav-button", "index": "parts"}, _sales_open()
    )
    assert closed == [True, True, True, True]


def test_visibility_rejects_second_level_id():
    with pytest.raises(ValueError):
        subpanel_visibility(
            {"type": "mg-nav-sub-button", "index": "sales:feature"}, _all_hidden()
        )
