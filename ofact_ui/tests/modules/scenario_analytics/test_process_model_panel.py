# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the process model panel (E-019 T-0156).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_process_model_panel.py
"""

import pytest

from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.manual_model_generation import process_editing
from ofact_ui.modules.manual_model_generation.resource_duplication import save_variant
from ofact_ui.modules.scenario_analytics.layouts import process_model
from ofact_ui.tests.modules.manual_model_generation import (
    test_resource_duplication as duplication_tests,
)

# fixtures of the duplication tests (t_shirt project, loaded StateModel)
project = duplication_tests.project
loaded = duplication_tests.loaded
_copy_pair = duplication_tests._copy_pair

_SCREEN = "screen printing (basic)"
_DTG = "direct to garment printing (detailed)"
_UNLOADING = "main part unloading"


def _ids(component):
    found = []
    if getattr(component, "id", None):
        found.append(component.id)
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, str):
            found += _ids(child)
    return found


def _groups(state_model, name):
    return process_editing.predecessor_group_summary(
        process_editing.find_process(state_model, name)
    )


def test_process_options_list_the_value_added_processes(loaded):
    names = [o["value"] for o in process_model.process_options(loaded)]

    assert _SCREEN in names and names == sorted(names)


def test_panel_ids_use_the_column_prefix():
    ids = _ids(process_model.process_panel("sa-s3"))

    assert ids and all(i.startswith("sa-s3-proc-") for i in ids)


def test_panel_carries_the_network_graph():
    """The panel shows the process network (same graph as the Manually page)."""
    panel = process_model.process_panel("sa-s3")

    graphs = [
        child
        for child in panel.children
        if getattr(child, "id", None) == "sa-s3-proc-network"
    ]
    assert len(graphs) == 1
    assert type(graphs[0]).__name__ == "Graph"


def test_network_figure_hints_without_a_model():
    figure = process_model._network_figure(None)

    assert figure.layout.annotations[0].text == "Load a State Model first."


def test_network_figure_draws_the_column_model(loaded):
    figure = process_model._network_figure(loaded)

    assert figure.data
    assert "Priority Chart" in figure.layout.title.text


def test_every_operation_of_process_editing_is_offered():
    editing = set(process_model.OPERATIONS) - set(process_model.ALTERNATIVE_OPERATIONS)

    assert editing == set(process_editing.CONTEXT_MENU_OPERATIONS)


def test_add_and_delete_successor(loaded):
    assert process_model.apply_operation(
        loaded, "add_successor", _SCREEN, [_DTG], None
    )[1]
    assert any(_DTG in line for line in process_model.process_info(loaded, _SCREEN))

    assert process_model.apply_operation(
        loaded, "delete_successor", _SCREEN, [_DTG], None
    )[1]


def test_predecessor_group_operations(loaded):
    groups_before = len(_groups(loaded, _UNLOADING))
    assert process_model.apply_operation(
        loaded, "add_predecessor_group", _UNLOADING, [_SCREEN], None
    )[1]
    new_group = groups_before

    assert process_model.apply_operation(
        loaded, "add_predecessor_to_group", _UNLOADING, [_DTG], new_group
    )[1]
    assert _groups(loaded, _UNLOADING)[new_group] == f"{_SCREEN} or {_DTG}"
    assert process_model.apply_operation(
        loaded, "remove_predecessor_from_group", _UNLOADING, [_SCREEN], new_group
    )[1]
    assert process_model.apply_operation(
        loaded, "delete_predecessor_group", _UNLOADING, [], new_group
    )[1]
    assert len(_groups(loaded, _UNLOADING)) == groups_before


def test_group_options_follow_the_predecessor_groups(loaded):
    options = process_model.group_options(loaded, _UNLOADING)

    assert [o["value"] for o in options] == list(range(len(options)))


@pytest.mark.parametrize(
    "operation, targets, group",
    [
        (None, [_DTG], None),
        ("add_successor", [], None),
        ("delete_predecessor_group", [], None),
        ("add_successor", ["no such process"], None),
    ],
)
def test_invalid_input_leaves_the_model_unchanged(loaded, operation, targets, group):
    before = (
        process_model.process_info(loaded, _SCREEN),
        _groups(loaded, _SCREEN),
    )

    message, changed = process_model.apply_operation(
        loaded, operation, _SCREEN, targets, group
    )

    assert not changed and message
    assert (
        process_model.process_info(loaded, _SCREEN),
        _groups(loaded, _SCREEN),
    ) == before


def test_variant_reloads_with_the_edited_predecessor_groups(loaded, project):
    _copy_pair(project, "t_shirt")
    process_model.apply_operation(
        loaded, "add_predecessor_group", _UNLOADING, [_SCREEN, _DTG], None
    )
    edited = _groups(loaded, _UNLOADING)

    static_path, _ = save_variant(
        loaded, project, "t_shirt_factory", "edited", [], model_changed=True
    )

    reloaded = deserialize_state_model(
        source_file_path=static_path, deserialization_required=True
    )
    assert _groups(reloaded, _UNLOADING) == edited
