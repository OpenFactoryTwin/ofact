# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the slot header options (ADR 0052, T-0283).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_management/test_slot_header.py
"""

import pytest

from ofact_ui.modules.scenario_management.slot_header import (
    NEW_VALUE,
    OPEN_HEADER,
    SAVED_HEADER,
    column_file,
    file_value,
    open_value,
    parse_value,
    slot_options,
)

_FILES = {
    "simulation": ["new_scenario.yaml", "flex.yaml"],
    "replay": ["t_shirt_factory"],
}


def _labels(options):
    return [o["label"] for o in options]


def _values(options):
    return [o["value"] for o in options]


def test_open_columns_come_first_then_saved_files_then_new():
    created = {"sa-s1": {"label": "new_scenario", "mode": "simulation"}}

    options = slot_options(created, {}, _FILES)

    assert _values(options) == [
        OPEN_HEADER,
        open_value("sa-s1"),
        SAVED_HEADER,
        file_value("simulation", "flex.yaml"),
        file_value("replay", "t_shirt_factory"),
        NEW_VALUE,
    ]
    assert options[0]["disabled"] and options[2]["disabled"]


def test_an_open_file_is_listed_once():
    created = {"sa-s1": {"label": "flex", "mode": "simulation"}}

    values = _values(slot_options(created, {}, _FILES))

    assert file_value("simulation", "flex.yaml") not in values
    assert open_value("sa-s1") in values


def test_a_dirty_column_is_marked():
    created = {"sa-s1": {"label": "new_scenario", "mode": "simulation"}}

    options = slot_options(created, {"sa-s1-sc-save": True}, _FILES)

    assert options[1]["label"] == "🕐 new_scenario ●"


def test_a_column_without_saved_file_is_marked():
    created = {"sa-s1": {"label": "new_scenario_2", "mode": "simulation"}}

    options = slot_options(created, {}, _FILES)

    assert options[1]["label"].endswith("●")


def test_a_replay_column_lists_its_model_once():
    created = {
        "sa-s1": {"label": "10:01:02", "mode": "replay", "file": "t_shirt_factory"}
    }

    options = slot_options(created, {}, _FILES)

    assert options[1]["label"] == "⏮ 10:01:02"
    assert file_value("replay", "t_shirt_factory") not in _values(options)


def test_without_columns_the_open_group_is_left_out():
    values = _values(slot_options({}, {}, {"simulation": ["a.yaml"]}))

    assert values == [SAVED_HEADER, file_value("simulation", "a.yaml"), NEW_VALUE]


def test_a_simulation_column_stands_for_its_label_file():
    assert column_file({"label": "flex", "mode": "simulation"}) == "flex.yaml"
    assert column_file({"label": "x", "mode": "replay"}) is None
    assert column_file({"label": "x", "file": "f.yaml"}) == "f.yaml"


@pytest.mark.parametrize(
    "value, parsed",
    [
        ("open:sa-s2", ("open", None, "sa-s2")),
        ("file:simulation:flex.yaml", ("file", "simulation", "flex.yaml")),
        ("file:replay:a:b", ("file", "replay", "a:b")),
        ("new", ("new", None, None)),
        (OPEN_HEADER, (None, None, None)),
        ("file:unknown:x", (None, None, None)),
        (None, (None, None, None)),
    ],
)
def test_values_parse_back(value, parsed):
    assert parse_value(value) == parsed


def _ids(component):
    found = []
    if isinstance(getattr(component, "id", None), str):
        found.append(component.id)
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and not isinstance(child, (str, int, float)):
            found += _ids(child)
    return found


@pytest.mark.parametrize("slot", [1, 2])
def test_the_slot_header_is_one_row_with_separate_name_fields(slot):
    from ofact_ui.modules.scenario_analytics.layouts.builder import (
        slot_header_controls,
    )

    header = slot_header_controls(slot)
    ids = _ids(header)

    assert [i for i in ids if i.startswith(f"sa-slot{slot}-")] == [
        f"sa-slot{slot}-slot-header-controls",
        f"sa-slot{slot}-scenario",
        f"sa-slot{slot}-rename-btn",
        f"sa-slot{slot}-duplicate-btn",
        f"sa-slot{slot}-remove-confirm",
        f"sa-slot{slot}-remove-btn",
        f"sa-slot{slot}-rename-panel",
        f"sa-slot{slot}-rename-name",
        f"sa-slot{slot}-rename-create",
        f"sa-slot{slot}-duplicate-panel",
        f"sa-slot{slot}-duplicate-name",
        f"sa-slot{slot}-duplicate-create",
        f"sa-slot{slot}-new-panel",
        f"sa-slot{slot}-new-name",
        f"sa-slot{slot}-new-create",
        f"sa-slot{slot}-slot-msg",
    ]
    assert header.style == {}
    assert slot_header_controls(slot, shown=False).style == {"display": "none"}


def test_saved_files_list_scenarios_and_models_once(tmp_path):
    from ofact_ui.modules.scenario_management.slot_header import saved_files

    (tmp_path / "models" / "scenarios").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "models" / "scenarios" / "flex.yaml").write_text("version: 1\n")
    (tmp_path / "data" / "t_shirt_factory.pkl").write_bytes(b"")

    assert saved_files(tmp_path) == {
        "simulation": ["flex.yaml"],
        "replay": ["t_shirt_factory"],
        "plan_validation": [],
    }
    assert saved_files(None) == {}


def _texts(component):
    found = []
    if isinstance(component, str):
        return [component]
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None:
            found += _texts(child)
    return found


def test_the_summary_names_mode_name_and_unsaved_state():
    from ofact_ui.modules.scenario_management.slot_header import summary_children

    info = {"label": "flex", "mode": "simulation"}
    texts = [
        t
        for c in summary_children(
            "sa-s1", info, {"sa-s1-sc-save": True}, ["flex.yaml"], []
        )
        for t in _texts(c)
    ]

    assert "Simulation Mode" in texts and "flex" in texts and "● unsaved" in texts


def test_a_saved_column_reads_saved():
    from ofact_ui.modules.scenario_management.slot_header import summary_children

    info = {"label": "flex", "mode": "simulation"}
    texts = [
        t
        for c in summary_children("sa-s1", info, {}, ["flex.yaml"], [])
        for t in _texts(c)
    ]

    assert "saved" in texts and "● unsaved" not in texts


def test_the_changes_are_counted_with_the_list_as_tooltip():
    from ofact_ui.modules.scenario_management.slot_header import summary_children

    info = {"label": "flex", "mode": "simulation"}
    changes = [
        "Failure model screen_printer_ws: MTTF 60 min, MTTR 30 min",
        "Failures on, seed 0",
    ]
    children = summary_children("sa-s1", info, {}, ["flex.yaml"], changes)

    count = next(
        c for c in children if getattr(c, "id", None) == "sa-s1-summary-changes"
    )
    tooltip = children[-1]
    assert count.children == "2 changes"
    assert tooltip.target == "sa-s1-summary-changes"
    assert changes[0] in _texts(tooltip)


def test_a_replay_column_has_no_saved_state():
    from ofact_ui.modules.scenario_management.slot_header import summary_children

    info = {"label": "10:00:01", "mode": "replay", "file": "m"}
    texts = [t for c in summary_children("sa-s1", info, {}, [], []) for t in _texts(c)]

    assert "Replay Mode" in texts and "saved" not in texts and "● unsaved" not in texts


def test_copy_sources_are_simulation_columns_and_files():
    from ofact_ui.modules.scenario_management.slot_header import copy_source_options

    created = {
        "sa-s1": {"label": "new_scenario", "mode": "simulation"},
        "sa-s2": {"label": "r", "mode": "replay", "file": "t_shirt_factory"},
    }

    values = _values(copy_source_options(created, {}, _FILES))

    assert values == [
        OPEN_HEADER,
        open_value("sa-s1"),
        SAVED_HEADER,
        file_value("simulation", "flex.yaml"),
    ]


def test_the_copy_name_follows_the_source():
    from ofact_ui.modules.scenario_management.slot_header import copy_name

    created = {"sa-s1": {"label": "new_scenario"}}

    assert copy_name(open_value("sa-s1"), created) == "new_scenario"
    assert copy_name(file_value("simulation", "flex.yaml"), created) == "flex"
    assert copy_name(OPEN_HEADER, created) is None


@pytest.mark.parametrize("slot", [1, 2])
def test_the_header_buttons_are_icons_named_on_hover(slot):
    import dash_bootstrap_components as dbc

    from ofact_ui.modules.scenario_analytics.layouts.builder import (
        slot_header_controls,
    )

    def walk(node):
        if isinstance(node, (list, tuple)):
            for item in node:
                yield from walk(item)
            return
        yield node
        children = getattr(node, "children", None)
        if children is not None and not isinstance(children, str):
            yield from walk(children)

    tooltips = {
        node.target: node.children
        for node in walk(slot_header_controls(slot))
        if isinstance(node, dbc.Tooltip)
    }

    assert tooltips == {
        f"sa-slot{slot}-rename-btn": "Rename",
        f"sa-slot{slot}-duplicate-btn": "Duplicate",
        f"sa-slot{slot}-remove-btn": "Delete",
    }


def _state(label="flex", file=None):
    info = {"mode": "simulation", "label": label}
    if file:
        info["file"] = file
    return {
        "created": {"sa-s1": info, "sa-s2": {"mode": "simulation", "label": "base"}}
    }


def test_renaming_renames_the_saved_file_and_its_scenario_name(tmp_path):
    from ofact_ui.modules.scenario_management.slot_header import rename_column

    (tmp_path / "flex.yaml").write_text(
        "# Changes\nversion: 1\nscenario:\n  name: flex\n  start: x\n"
    )

    state, message = rename_column(
        _state(file="flex.yaml"), "sa-s1", "flex_v2", tmp_path
    )

    assert message == ""
    assert state["created"]["sa-s1"]["label"] == "flex_v2"
    assert state["created"]["sa-s1"]["file"] == "flex_v2.yaml"
    assert not (tmp_path / "flex.yaml").exists()
    assert (tmp_path / "flex_v2.yaml").read_text() == (
        "# Changes\nversion: 1\nscenario:\n  name: flex_v2\n  start: x\n"
    )


def test_an_unsaved_column_is_renamed_without_file(tmp_path):
    from ofact_ui.modules.scenario_management.slot_header import rename_column

    state, message = rename_column(_state(), "sa-s1", "flex_v2", tmp_path)

    assert message == "" and state["created"]["sa-s1"]["label"] == "flex_v2"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "name, existing, expected",
    [
        ("base", None, "already open"),
        ("taken", "taken.yaml", "already exists"),
        ("../x", None, "no file name"),
        ("", None, "no file name"),
    ],
)
def test_a_rename_is_refused(tmp_path, name, existing, expected):
    from ofact_ui.modules.scenario_management.slot_header import rename_column

    if existing:
        (tmp_path / existing).write_text("version: 1\n")

    state, message = rename_column(_state(), "sa-s1", name, tmp_path)

    assert state is None and expected in message


def test_the_scenario_pills_row_shows_its_frame_only_with_a_pill():
    from ofact_ui.modules.scenario_analytics.layouts.builder import (
        scenario_pills_row_style,
    )

    assert scenario_pills_row_style(False) == {"display": "none"}
    assert scenario_pills_row_style(True)["border"] == "1px solid #e9ecef"
