# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for duplicating a Scenario Analytics column (T-0271).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_management/test_duplicate_column.py
"""

import logging
from datetime import datetime
from pathlib import Path

import dash
import pytest
from dash.exceptions import PreventUpdate

from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.manual_model_generation.resource_duplication import (
    duplications_of,
)
from ofact_ui.modules.scenario_analytics import column_changes
from ofact_ui.modules.scenario_analytics.layouts import resource_duplication
from ofact_ui.modules.shared.context import Ctx
from ofact_ui.modules.scenario_management.callbacks import scenarios
from ofact_ui.modules.scenario_management.callbacks.scenarios import (
    COPY_FIELDS,
    copied_field_values,
    copy_label,
    duplicate_column_state,
)

_T_SHIRT = (Path(__file__).resolve().parents[4] / "projects") / "t_shirt"
_SOURCE, _TARGET = "sa-test-src", "sa-test-dst"
_POOL = ["#0d6efd", "#dc3545", "#198754"]
_MARKER = datetime(2031, 1, 2, 3, 4)


@pytest.fixture(autouse=True)
def _clean():
    for pfx in (_SOURCE, _TARGET):
        resource_duplication._COLUMN_MODELS.pop(pfx, None)
        resource_duplication._ADAPTED.discard(pfx)
        resource_duplication._KEEP_ON_LOAD.discard(pfx)
        column_changes.reset(pfx)
    yield
    for pfx in (_SOURCE, _TARGET):
        resource_duplication._COLUMN_MODELS.pop(pfx, None)
        resource_duplication._ADAPTED.discard(pfx)
        resource_duplication._KEEP_ON_LOAD.discard(pfx)
        column_changes.reset(pfx)


def _state(mode="simulation", slot1="sa-s1", slot2=None):
    return {
        "created": {
            "sa-s1": {
                "label": "Scenario 1",
                "color": _POOL[0],
                "mode": mode,
                "use_case": "flex",
                "layout": {"resource": ["resource-failures"]},
            }
        },
        "slot1": slot1,
        "slot2": slot2,
        "next_id": 2,
    }


def _source_model():
    model = deserialize_state_model(
        source_file_path=_T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx",
        deserialization_required=True,
    )
    resource_duplication._COLUMN_MODELS[_SOURCE] = model
    return model


def test_the_copy_is_proposed_with_a_copy_suffix():
    assert copy_label("Scenario 1") == "Scenario 1 (copy)"


def test_the_copy_takes_mode_use_case_and_layout_of_the_original():
    before = _state()
    state, new = duplicate_column_state(before, "sa-s1", "Scenario 2", _POOL)

    copy = state["created"][new]
    original = before["created"]["sa-s1"]
    assert new == "sa-s2"
    assert copy["label"] == "Scenario 2"
    assert (copy["mode"], copy["use_case"], copy["layout"]) == (
        original["mode"],
        original["use_case"],
        original["layout"],
    )
    assert copy["copy_of"] == "sa-s1"
    assert copy["color"] in _POOL  # the rule of a new column (pick_color)
    assert state["next_id"] == 3


def test_the_copy_replaces_the_original_in_its_slot():
    state, new = duplicate_column_state(_state(), "sa-s1", "Scenario 2", _POOL)

    assert state["slot1"] == new
    assert "sa-s1" not in state["created"]  # the copy replaces the original


def _two_column_state():
    state = _state()
    state["created"]["sa-s2"] = {
        "label": "Scenario 2",
        "color": _POOL[1],
        "mode": "simulation",
        "use_case": "flex",
        "layout": {},
    }
    state["slot2"] = "sa-s2"
    state["next_id"] = 3
    return state


def test_duplicating_the_slot2_column_replaces_it_and_keeps_the_first():
    """The copy takes the slot where "Duplicate" was pressed (user, 2026-12-01)."""
    new_state, new = duplicate_column_state(
        _two_column_state(), "sa-s2", "Scenario 2 (copy)", _POOL
    )

    assert (new_state["slot1"], new_state["slot2"]) == ("sa-s1", new)
    assert set(new_state["created"]) == {"sa-s1", new}


def test_duplicating_the_slot1_column_replaces_it_and_keeps_the_second():
    new_state, new = duplicate_column_state(
        _two_column_state(), "sa-s1", "Scenario 1 (copy)", _POOL
    )

    assert (new_state["slot1"], new_state["slot2"]) == (new, "sa-s2")
    assert set(new_state["created"]) == {new, "sa-s2"}


def test_a_hidden_original_gives_the_copy_no_occupied_slot():
    state = _two_column_state()
    state["created"]["sa-s3"] = dict(state["created"]["sa-s2"], label="Hidden")
    state["next_id"] = 4

    new_state, new = duplicate_column_state(state, "sa-s3", "Hidden (copy)", _POOL)

    assert (new_state["slot1"], new_state["slot2"]) == ("sa-s1", "sa-s2")
    assert {"sa-s3", new} <= set(new_state["created"])


def test_a_copy_of_a_shown_column_needs_no_slot_hint():
    callback = _registered("sa-s1")
    create = callback("sa-scenarios-state-store.data")
    values = {field: None for field in COPY_FIELDS}

    try:
        _, message = create(
            {"prefix": "sa-s1", "name": "Scenario 1 (copy)", "n": 1},
            _two_column_state(),
            *[values[field] for field in COPY_FIELDS],
            None,
            [],
            [],
            None,
            None,
            None,
        )

        assert message == ""
    finally:
        scenarios._PENDING_COPIES.pop("sa-s3", None)
        column_changes.reset("sa-s1")
        column_changes.reset("sa-s3")


def test_the_original_state_is_not_changed():
    original = _state()

    duplicate_column_state(original, "sa-s1", "Scenario 2", _POOL)

    assert list(original["created"]) == ["sa-s1"]
    assert original["next_id"] == 2


def test_a_full_page_refuses_a_copy():
    with pytest.raises(ValueError, match="at most 1"):
        duplicate_column_state(_state(), "sa-s1", "Scenario 2", _POOL, max_scenarios=1)


def test_only_simulation_columns_are_duplicated():
    with pytest.raises(ValueError, match="simulation"):
        duplicate_column_state(_state(mode="replay"), "sa-s1", "Copy", _POOL)


def test_the_copy_takes_the_field_values_and_the_failures_switch():
    values = {
        "factory-file": "t_shirt_factory_flexibility",
        "agents-file": "t_shirt_flexibility.yaml",
        "order-source": "existing",
        "fail-enabled": ["on"],
        "fail-seed": 0,
        "start-datetime": None,
        "unrelated": "x",
    }

    copied = copied_field_values(values)

    assert copied == {
        "factory-file": "t_shirt_factory_flexibility",
        "agents-file": "t_shirt_flexibility.yaml",
        "order-source": "existing",
        "fail-enabled": ["on"],
        "fail-seed": 0,
    }


def test_the_copied_model_is_an_independent_object():
    model = _source_model()
    resource_duplication.mark_adapted(_SOURCE)

    assert resource_duplication.copy_column_model(_SOURCE, _TARGET)

    copy = resource_duplication.column_model(_TARGET)
    assert copy is not model
    assert resource_duplication.is_adapted(_TARGET)
    next(iter(copy.get_orders())).delivery_date_planned = _MARKER
    assert _MARKER not in {o.delivery_date_planned for o in model.get_orders()}


def test_the_copied_model_keeps_the_duplication_bookkeeping():
    model = _source_model()
    duplications_of(model).append(("screen_printer_ws", "Screen Printer 2"))

    resource_duplication.copy_column_model(_SOURCE, _TARGET)

    copy = resource_duplication.column_model(_TARGET)
    assert duplications_of(copy) == [("screen_printer_ws", "Screen Printer 2")]
    assert duplications_of(copy) is not duplications_of(model)


def test_the_copied_model_survives_the_first_load_of_the_copy():
    _source_model()
    resource_duplication.copy_column_model(_SOURCE, _TARGET)
    copy = resource_duplication.column_model(_TARGET)

    assert resource_duplication.take_kept_model(_TARGET) is copy
    assert resource_duplication.take_kept_model(_TARGET) is None


def test_a_column_without_model_copies_nothing():
    assert not resource_duplication.copy_column_model(_SOURCE, _TARGET)
    assert resource_duplication.column_model(_TARGET) is None


def test_the_copy_lists_the_original_changes_and_where_it_came_from():
    column_changes.add(_SOURCE, "Failure model DTG Printer")

    column_changes.copy_changes(_SOURCE, _TARGET, "Scenario 1")

    assert column_changes.entries(_TARGET) == [
        "Failure model DTG Printer",
        'Duplicated from "Scenario 1"',
    ]


def test_a_later_change_of_the_copy_leaves_the_original_list_alone():
    column_changes.add(_SOURCE, "first")
    column_changes.copy_changes(_SOURCE, _TARGET, "Scenario 1")

    column_changes.add(_TARGET, "only in the copy")

    assert column_changes.entries(_SOURCE) == ["first"]


def _registered(*prefixes):
    app = dash.Dash("test-duplicate", suppress_callback_exceptions=True)
    ctx = Ctx(
        app=app,
        config={"scenarios": {"color_pool": _POOL}},
        logger=logging.getLogger("test"),
        project_root=Path("."),
        projects_base=Path("."),
        engine=None,
    )
    for prefix in prefixes:
        scenarios._register_single_duplicate(ctx, prefix)

    def callback(output_id):
        return next(
            entry["callback"].__wrapped__
            for key, entry in app.callback_map.items()
            if key.lstrip(".").startswith(output_id)
        )

    return callback


def test_create_copy_adds_the_column_and_keeps_the_values_pending():
    callback = _registered("sa-s1")
    create = callback("sa-scenarios-state-store.data")
    values = {field: None for field in COPY_FIELDS} | {
        "factory-file": "t_shirt_factory_flexibility",
        "order-source": "existing",
    }
    column_changes.add("sa-s1", "Failure model DTG Printer")

    try:
        new_state, message = create(
            {"prefix": "sa-s1", "name": "Scenario 2", "n": 1},
            _state(),
            *[values[field] for field in COPY_FIELDS],
            None,
            [],
            [],
            None,
            None,
            {"order_agent": {"vap_selection_rule": "id"}},
        )

        assert message == ""
        assert new_state["created"]["sa-s2"]["label"] == "Scenario 2"
        assert scenarios._PENDING_COPIES["sa-s2"]["values"] == {
            "factory-file": "t_shirt_factory_flexibility",
            "order-source": "existing",
        }
        assert column_changes.entries("sa-s2")[-1] == 'Duplicated from "Scenario 1"'
        assert scenarios._PENDING_COPIES["sa-s2"]["baseline"] == {
            "order_agent": {"vap_selection_rule": "id"}
        }
    finally:
        scenarios._PENDING_COPIES.pop("sa-s2", None)
        column_changes.reset("sa-s1")
        column_changes.reset("sa-s2")


def test_the_rendered_copy_is_filled_once():
    callback = _registered("sa-s2")
    apply = callback("sa-s2-factory-file.value")
    scenarios._PENDING_COPIES["sa-s2"] = {
        "values": {"factory-file": "t_shirt_factory_flexibility"},
        "panel": {"order_agent": {"vap_selection_rule": "id"}},
        "baseline": {"order_agent": {"vap_selection_rule": "least_utilized"}},
    }

    options = [{"label": "x", "value": "x"}]
    with pytest.raises(PreventUpdate):
        apply([], ["column"], {})  # options not loaded yet: the copy waits

    outs = apply(options, ["column"], {})

    assert outs[COPY_FIELDS.index("factory-file")] == "t_shirt_factory_flexibility"
    assert outs[len(COPY_FIELDS)] == {"order_agent": {"vap_selection_rule": "id"}}
    assert outs[len(COPY_FIELDS) + 1] == {
        "order_agent": {"vap_selection_rule": "least_utilized"}
    }
    assert outs[-1] == {"sa-s2-sc-save": True}
    with pytest.raises(PreventUpdate):
        apply(options, ["column"], {})


def test_the_replaced_original_leaves_no_unsaved_mark():
    callback = _registered("sa-s2")
    apply = callback("sa-s2-factory-file.value")
    scenarios._PENDING_COPIES["sa-s2"] = {
        "values": {},
        "panel": None,
        "baseline": None,
        "source": "sa-s1",
    }

    outs = apply([{"label": "x", "value": "x"}], ["column"], {"sa-s1-sc-save": True})

    assert outs[-1] == {"sa-s2-sc-save": True}


def test_the_rendered_copy_takes_the_original_panel_baseline():
    app = dash.Dash("test-duplicate-baseline", suppress_callback_exceptions=True)
    ctx = Ctx(
        app=app,
        config={"scenarios": {"color_pool": _POOL}},
        logger=logging.getLogger("test"),
        project_root=Path("."),
        projects_base=Path("."),
        engine=None,
    )
    scenarios._register_single_duplicate(ctx, "sa-s2")

    apply_keys = [key for key in app.callback_map if "sa-s2-factory-file.value" in key]

    assert apply_keys and "sa-s2-ctl-sc-store-baseline.data" in apply_keys[0]


def test_a_second_click_during_a_copy_makes_no_second_copy():
    callback = _registered("sa-s1")
    create = callback("sa-scenarios-state-store.data")
    scenarios._PENDING_COPIES["sa-s9"] = {"values": {}, "source": "sa-s1"}
    values = {field: None for field in COPY_FIELDS}
    try:
        with pytest.raises(PreventUpdate):
            create(
                {"prefix": "sa-s1", "name": "Scenario 1 (copy)", "n": 2},
                _state(),
                *[values[field] for field in COPY_FIELDS],
                None,
                [],
                [],
                None,
                None,
                None,
            )
    finally:
        scenarios._PENDING_COPIES.pop("sa-s9", None)


def test_a_copy_request_of_another_column_is_ignored():
    callback = _registered("sa-s1")
    create = callback("sa-scenarios-state-store.data")
    values = {field: None for field in COPY_FIELDS}

    with pytest.raises(PreventUpdate):
        create(
            {"prefix": "sa-s2", "name": "x", "n": 1},
            _state(),
            *[values[field] for field in COPY_FIELDS],
            None,
            [],
            [],
            None,
            None,
            None,
        )


def test_a_copy_with_a_target_opens_next_to_the_original():
    new_state, new = duplicate_column_state(
        _state(), "sa-s1", "Scenario 1 (copy)", _POOL, target="slot2"
    )

    assert (new_state["slot1"], new_state["slot2"]) == ("sa-s1", new)
    assert {"sa-s1", new} <= set(new_state["created"])


def test_a_copy_request_reaches_only_its_column():
    ids = [
        {"type": "sa-dup-request", "index": "sa-s1"},
        {"type": "sa-dup-request", "index": "sa-s3"},
    ]

    outs = scenarios.copy_request_outputs(ids, {"prefix": "sa-s3", "name": "x"})

    assert outs[0] is dash.no_update
    assert outs[1] == {"prefix": "sa-s3", "name": "x"}


def test_every_column_carries_its_copy_request_store():
    from ofact_ui.modules.scenario_analytics.layout import _engine
    from ofact_ui.modules.scenario_analytics.layouts.builder import LayoutBuilder

    config = _engine().config
    per_scenario = [s for s in config["sections"] if s.get("per_scenario")]
    column = LayoutBuilder(config, None)._build_scenario_column(
        "sa-s7", per_scenario, "simulation", None
    )

    assert column[0].id == {"type": "sa-dup-request", "index": "sa-s7"}
