# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for "save before run" in a scenario column (T-0280).

A simulation column starts only without unsaved changes; loading a scenario or a
copy is no change, editing the column model is one.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_save_before_run.py
"""

import logging
from pathlib import Path

import dash
import pytest
from dash import no_update

from ofact_ui.modules.analytics.callbacks import simulation
from ofact_ui.modules.scenario_management.callbacks import files, scenarios
from ofact_ui.modules.scenario_management.callbacks.scenarios import (
    COPY_FIELDS,
    keep_order_amount,
    order_amount_kept,
)
from ofact_ui.modules.shared.context import Ctx

_PFX = "sa-s1"
_SETTINGS = {"path_segments": ["t_shirt"], "simulation_enabled": True}
_SCENARIOS = {"created": {_PFX: {"mode": "simulation"}}}


def _app():
    app = dash.Dash("test-save-before-run", suppress_callback_exceptions=True)
    ctx = Ctx(
        app=app,
        config={},
        logger=logging.getLogger("test"),
        project_root=Path("."),
        projects_base=Path("."),
        engine=None,
        prefixes=[_PFX],
    )
    return app, ctx


def _callback(app, output_id):
    return next(
        entry["callback"].__wrapped__
        for key, entry in app.callback_map.items()
        if output_id in key
    )


@pytest.fixture(autouse=True)
def _clean():
    yield
    scenarios._KEEP_ORDER_AMOUNT.clear()


def _button(dirty, mode="simulation"):
    app, ctx = _app()
    simulation._register_button_state(ctx)
    update = _callback(app, f"{_PFX}-run-simulation-btn.disabled")
    return update(
        ["column"],
        False,
        _SETTINGS,
        {"created": {_PFX: {"mode": mode}}},
        dirty,
    )


def test_unsaved_changes_block_the_start():
    disabled, children = _button({f"{_PFX}-sc-save": True})

    assert disabled is True
    assert children[1] == "Save scenario first"


def test_a_saved_column_starts():
    disabled, _ = _button({})

    assert disabled is False


def test_another_column_s_changes_do_not_block_this_one():
    disabled, _ = _button({"sa-s2-sc-save": True})

    assert disabled is False


def test_a_load_mode_column_has_nothing_to_save():
    disabled, _ = _button({f"{_PFX}-sc-save": True}, mode="replay")

    assert disabled is False


def test_the_panel_loaded_from_the_agents_file_is_no_change():
    data = {"release": {"trigger": {"mode": "event"}}}

    assert simulation.panel_loaded_from_file(f"{_PFX}-ctl-sc-store-loaded", data, data)


@pytest.mark.parametrize(
    "triggered, loaded, baseline",
    [
        # a template or criterion switch changes the panel, not its baseline
        (f"{_PFX}-ctl-sc-store-loaded", {"profile": "market"}, {"profile": "fast"}),
        (f"{_PFX}-order-amount", {"a": 1}, {"a": 1}),
        (f"{_PFX}-ctl-sc-store-loaded", None, None),
    ],
)
def test_other_changes_count(triggered, loaded, baseline):
    assert not simulation.panel_loaded_from_file(triggered, loaded, baseline)


def test_model_edit_buttons_mark_the_column_unsaved():
    app, ctx = _app()
    simulation._register_column_dirty_watchdog(ctx, _PFX)
    watched = [
        key
        for key in app.callback_map
        if "shared-dirty" in key
        and any(
            f"{_PFX}-{b}" in str(app.callback_map[key]["inputs"])
            for b in simulation.MODEL_EDIT_BUTTONS
        )
    ]

    assert len(watched) == len(simulation.MODEL_EDIT_BUTTONS)


def test_a_copy_takes_the_order_options():
    assert {"order-amount", "reset-orders", "avisierungen-dropdown"} <= set(COPY_FIELDS)


def test_filling_a_column_keeps_the_order_count_once():
    keep_order_amount(_PFX, "state_model")

    assert order_amount_kept(_PFX, "state_model")
    assert not order_amount_kept(_PFX, "state_model")


def test_a_user_switch_of_the_source_still_resets_the_count():
    keep_order_amount(_PFX, "state_model")

    assert not order_amount_kept(_PFX, "generator")


def _toggle():
    app, ctx = _app()
    files._register_single_prefix_creation_interaction(ctx, _PFX)
    return _callback(app, f"{_PFX}-order-notifications-area.style")


def test_the_source_toggle_keeps_the_filled_count():
    toggle = _toggle()
    keep_order_amount(_PFX, "state_model")

    assert toggle("state_model", 20)[-1] is no_update


def test_the_source_toggle_resets_the_count_on_a_user_switch():
    toggle = _toggle()

    assert toggle("state_model", 20)[-1] is None


def test_a_new_simulation_column_gets_a_free_file_name():
    from ofact_ui.modules.scenario_management.callbacks.scenarios import (
        free_scenario_label,
    )

    assert free_scenario_label({}) == "new_scenario"
    assert (
        free_scenario_label(
            {"sa-s1": {"label": "new_scenario"}, "sa-s2": {"label": "new_scenario_2"}}
        )
        == "new_scenario_3"
    )


def test_the_saved_variant_of_a_column_is_remembered(tmp_path):
    variant = tmp_path / "variant.xlsx"
    simulation.remember_saved_model(_PFX, variant)

    assert simulation.saved_model(_PFX) is None  # not written (anymore)

    variant.write_text("x")

    assert simulation.saved_model(_PFX) == variant
    assert simulation.saved_model("sa-s9") is None
    simulation._SAVED_MODELS.pop(_PFX, None)


def test_generated_orders_without_a_saved_variant_ask_for_the_save():
    from ofact.twin.repository_services.persistence import deserialize_state_model
    from ofact_ui.modules.scenario_analytics.layouts import resource_duplication

    t_shirt = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
    pfx = "sa-test-saved"
    resource_duplication._COLUMN_MODELS[pfx] = deserialize_state_model(
        source_file_path=t_shirt
        / "models"
        / "state"
        / "t_shirt_factory_flexibility.xlsx",
        deserialization_required=True,
    )
    resource_duplication.mark_adapted(pfx)
    params = {
        "prefix": pfx,
        "agents_file": "t_shirt_flexibility.yaml",
        "factory_file": "t_shirt_factory_flexibility",
        "order_amount": 5,
        "hours": 1,
    }
    try:
        with pytest.raises(ValueError, match="save the scenario first"):
            simulation.run_v2_simulation(params, t_shirt)
    finally:
        resource_duplication._COLUMN_MODELS.pop(pfx, None)
        resource_duplication._ADAPTED.discard(pfx)


@pytest.mark.parametrize(
    "results, running, colour",
    [
        ({"error": "boom"}, False, "danger"),
        ({"orders_finished": 20}, False, "success"),
        ({"error": "boom"}, True, "success"),
        (None, False, no_update),
    ],
)
def test_a_failed_run_turns_the_start_button_red(results, running, colour):
    assert simulation.run_button_color(results, running) == colour


def test_the_changes_info_counts_and_lists_the_changes():
    lines = [
        "Failure model screen_printer_ws: MTTF 60 min, MTTR 30 min",
        "Failures on, seed 1",
    ]

    title, items = scenarios.changes_tooltip(lines)

    assert title.children == "2 model changes"
    assert [li.children for li in items.children] == lines
    assert scenarios.changes_tooltip([]) == "No model changes"


def test_reset_orders_is_a_model_change_of_the_column():
    from ofact.twin.repository_services.persistence import deserialize_state_model
    from ofact_ui.modules.scenario_analytics import column_changes
    from ofact_ui.modules.scenario_analytics.layouts import resource_duplication

    t_shirt = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
    pfx = "sa-test-reset"
    model = deserialize_state_model(
        source_file_path=t_shirt
        / "models"
        / "state"
        / "t_shirt_factory_flexibility.xlsx",
        deserialization_required=True,
    )
    resource_duplication._COLUMN_MODELS[pfx] = model
    try:
        message, changed = scenarios.reset_column_orders(pfx)
        again, changed_again = scenarios.reset_column_orders(pfx)

        assert changed and message.endswith("Orders start fresh.")
        assert column_changes.entries(pfx) == [scenarios.RESET_ORDERS_CHANGE]
        assert resource_duplication.edited_column_model(pfx) is model
        assert not changed_again  # recorded once, e.g. when a copy is filled
    finally:
        resource_duplication._COLUMN_MODELS.pop(pfx, None)
        resource_duplication._ADAPTED.discard(pfx)
        column_changes.reset(pfx)


def test_reset_orders_needs_a_loaded_model():
    assert scenarios.reset_column_orders("sa-test-none") == (
        "Select a State Model first.",
        False,
    )
