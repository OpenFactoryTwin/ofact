# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the change list of the Scenario Analytics columns (T-0270).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_column_changes.py
"""

import logging
from pathlib import Path

import dash
import pytest

from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.scenario_analytics import column_changes
from ofact_ui.modules.scenario_analytics.layouts import process_model
from ofact_ui.modules.scenario_analytics.layouts import resource_duplication
from ofact_ui.modules.scenario_configurator import logic
from ofact_ui.modules.shared.context import Ctx

_T_SHIRT = (Path(__file__).resolve().parents[4] / "projects") / "t_shirt"
_COLUMN = "sa-test-changes"
_PATH = "order_agent.vap_selection_rule"


@pytest.fixture(autouse=True)
def _clean():
    column_changes.reset(_COLUMN)
    resource_duplication._COLUMN_MODELS.pop(_COLUMN, None)
    resource_duplication._ADAPTED.discard(_COLUMN)
    yield
    column_changes.reset(_COLUMN)
    resource_duplication._COLUMN_MODELS.pop(_COLUMN, None)
    resource_duplication._ADAPTED.discard(_COLUMN)


def _panel_value(loaded, path):
    section = path.split(".")[0]
    return dict(logic.section_fields(loaded, section))[path]


def test_recorded_changes_keep_their_order():
    column_changes.add(_COLUMN, "first")
    column_changes.add(_COLUMN, "second")

    assert column_changes.entries(_COLUMN) == ["first", "second"]


def test_reset_forgets_the_changes_of_the_column():
    column_changes.add(_COLUMN, "first")

    column_changes.reset(_COLUMN)

    assert column_changes.entries(_COLUMN) == []


def test_the_failures_switch_is_a_change_only_when_on():
    assert column_changes.failures_entry({"enabled": False, "seed": 3}) is None
    assert (
        column_changes.failures_entry({"enabled": True, "seed": 3})
        == "Failures on, seed 3"
    )


def test_an_unchanged_agent_panel_lists_nothing():
    loaded = logic.default_scenario()
    ids = [{"type": "sc-field", "path": _PATH, "pfx": f"{_COLUMN}-ctl"}]

    lines = column_changes.agent_panel_entries(
        loaded, ids, [_panel_value(loaded, _PATH)]
    )

    assert lines == []


def test_a_changed_agent_panel_field_is_listed_with_old_and_new_value():
    loaded = logic.default_scenario()
    ids = [{"type": "sc-field", "path": _PATH, "pfx": f"{_COLUMN}-ctl"}]
    old = _panel_value(loaded, _PATH)
    new = "least_utilized" if old != "least_utilized" else "id"

    lines = column_changes.agent_panel_entries(loaded, ids, [new])

    assert lines == [f"{_PATH}: {old} → {new}"]


def test_only_changed_panel_fields_go_into_the_run():
    loaded = logic.default_scenario()
    other = "release.trigger.mode"
    ids = [
        {"type": "sc-field", "path": _PATH, "pfx": f"{_COLUMN}-ctl"},
        {"type": "sc-field", "path": other, "pfx": f"{_COLUMN}-ctl"},
    ]
    old = _panel_value(loaded, _PATH)
    new = "least_utilized" if old != "least_utilized" else "id"

    fields = column_changes.changed_panel_fields(
        loaded, ids, [new, _panel_value(loaded, other)]
    )

    assert fields == {_PATH: new}


def test_change_lines_list_recorded_edits_before_the_switch():
    column_changes.add(_COLUMN, "Failure model DTG Printer")

    lines = column_changes.change_lines(_COLUMN, failures={"enabled": True, "seed": 0})

    assert lines == ["Failure model DTG Printer", "Failures on, seed 0"]


def test_the_yaml_comment_names_every_change():
    header = column_changes.as_yaml_comment(["one", "two"])

    assert header == (
        "# Changes compared with the base models:\n#   - one\n#   - two\n"
    )


def test_no_changes_give_no_yaml_comment():
    assert column_changes.as_yaml_comment([]) == ""


def test_the_summary_counts_the_changes():
    assert column_changes.summary([]) == "Run without model changes"
    assert column_changes.summary(["one"]) == "Run with 1 model change"
    assert column_changes.summary(["one", "two"]) == "Run with 2 model changes"


def test_a_process_model_edit_is_recorded():
    app = dash.Dash("test-column-changes", suppress_callback_exceptions=True)
    ctx = Ctx(
        app=app,
        config={},
        logger=logging.getLogger("test"),
        project_root=Path("."),
        projects_base=Path("."),
        engine=None,
    )
    process_model._register_column(ctx, _COLUMN)
    resource_duplication._COLUMN_MODELS[_COLUMN] = deserialize_state_model(
        source_file_path=_T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx",
        deserialization_required=True,
    )
    apply = next(
        entry["callback"].__wrapped__
        for key, entry in app.callback_map.items()
        if f"{_COLUMN}-proc-msg.children" in key
    )

    apply(
        1,
        "add_predecessor_group",
        "main part unloading",
        ["screen printing (basic)", "direct to garment printing (detailed)"],
        None,
    )

    [line] = column_changes.entries(_COLUMN)
    assert "main part unloading" in line


def test_a_field_the_baseline_lacks_counts_as_changed():
    loaded = logic.default_scenario()
    ids = [
        {"type": "sc-field", "path": "release.criterion.type", "pfx": "x"},
        {"type": "sc-field", "path": "release.criterion.mode", "pfx": "x"},
    ]

    lines = column_changes.agent_panel_entries(loaded, ids, ["COMPOSITE", "AND_STRICT"])

    assert "release.criterion.mode:  → AND_STRICT" in lines
    assert any(line.startswith("release.criterion.type:") for line in lines)


def test_the_availability_plan_is_a_change_of_the_state_model():
    lines = column_changes.change_lines(_COLUMN, availability_plan="schedule_s1.xlsx")

    assert "Availability Plan schedule_s1.xlsx" in lines
