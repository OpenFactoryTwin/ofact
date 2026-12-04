# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the shared Manually header component.

The header is mounted exactly once per route (nav-grid mount on
/model-generation, panel mount on /model-generation/manually), so all its
literal IDs must be unique inside one instance and must not depend on the
show_actions parameter. These tests pin that structure before the component
is mounted anywhere.

Usage example:
    pytest ofact_ui/tests/modules/manual_model_generation/test_manually_header.py -q
"""

from __future__ import annotations

import pytest
from dash import dcc, html
from dash.development.base_component import Component

from ofact_ui.modules.manual_model_generation.components.manually_header import (
    manually_header,
)

_LITERAL_IDS = (
    "mg-ma-dd-state-model",
    "mg-ma-panel-new",
    "mg-ma-input-new-name",
    "mg-ma-btn-new-create",
    "mg-ma-msg",
    "mg-ma-store-refresh",
)

_ACTION_IDS = ("mg-ma-btn-save", "btn-back-from-model-adaption")


@pytest.fixture(params=[False, True])
def header(request) -> html.Div:
    """Return one header per show_actions variant (parametrized)."""
    return manually_header("Manually", show_actions=request.param)


def _walk(component: Component) -> list[Component]:
    """Return all Dash components in the subtree, depth-first."""
    found = [component]
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            if isinstance(child, Component):
                found.extend(_walk(child))
    elif isinstance(children, Component):
        found.extend(_walk(children))
    return found


def _ids(tree: list[Component]) -> list[str]:
    return [c.id for c in tree if isinstance(getattr(c, "id", None), str)]


def test_header_stacks_header_row_and_store(header: html.Div):
    assert [type(c) for c in header.children] == [html.Div, dcc.Store, dcc.Store]
    assert header.children[1].id == "mg-ma-store-refresh"
    # ADR 0049: the loader's loaded-ref marker (T-0248, picker bounce)
    assert header.children[2].id == "mg-ma-store-loaded-ref"


def test_title_sits_left_in_bordered_header_row(header: html.Div):
    row = header.children[0]
    assert row.style["justifyContent"] == "space-between"
    assert row.style["borderBottom"].startswith("2px solid")
    assert row.children[0].children == "Manually"
    assert type(row.children[0]) is html.H3


def test_msg_line_sits_inline_between_title_and_cluster(header: html.Div):
    row = header.children[0]
    msg = row.children[1]
    cluster = row.children[2]
    assert msg.id == "mg-ma-msg"
    assert msg.style["minHeight"] == "16px"
    assert cluster.style["display"] == "flex"


def test_picker_cluster_sits_right(header: html.Div):
    cluster = header.children[0].children[2]
    assert cluster.style["display"] == "flex"
    label, dropdown, create_row, *rest = cluster.children
    assert label.children == "State Model"
    assert label.htmlFor == "mg-ma-dd-state-model"
    assert dropdown.id == "mg-ma-dd-state-model"
    dropdown: dcc.Dropdown
    assert dropdown.options == []
    assert dropdown.value is None
    assert dropdown.placeholder == "Select or Create the State Model…"
    assert dropdown.clearable is False
    assert create_row.id == "mg-ma-panel-new"
    assert create_row.style["display"] == "none"
    assert [c.id for c in create_row.children] == [
        "mg-ma-input-new-name",
        "mg-ma-btn-new-create",
    ]


def test_factotum_widget_mounts_only_when_given():
    without = manually_header("Process Model", show_actions=True)
    with_widget = manually_header(
        "Process Model", show_actions=True, factotum=html.Div(id="sentinel-widget")
    )
    cluster_without = without.children[0].children[2]
    cluster_with = with_widget.children[0].children[2]
    assert "sentinel-widget" not in _ids(_walk(without))
    assert cluster_with.children[-1].id == "sentinel-widget"
    assert cluster_without.children[-1].id != "sentinel-widget"


def test_literal_ids_are_unique(header: html.Div):
    ids = _ids(_walk(header))
    assert len(ids) == len(set(ids))


def test_core_ids_present_in_both_variants(header: html.Div):
    assert set(_LITERAL_IDS) <= set(_ids(_walk(header)))


@pytest.mark.parametrize(
    ("show_actions", "expected"),
    [(False, []), (True, list(_ACTION_IDS))],
)
def test_actions_mount_only_with_show_actions(show_actions, expected):
    ids = _ids(_walk(manually_header("Process Model", show_actions)))
    assert set(_ACTION_IDS) & set(ids) == set(expected)
    assert len(ids) == len(set(ids))


def test_title_changes_but_ids_do_not():
    first = _ids(_walk(manually_header("Manually", show_actions=False)))
    second = _ids(_walk(manually_header("Process Model", show_actions=True)))
    assert set(first) <= set(second)
