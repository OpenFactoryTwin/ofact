# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the Generation view-state callbacks.

It exercises ``toggle_subtab_bar`` as a pure function of (view, filepath).
Importing the module also registers all callbacks, so collection doubles
as an app-import smoke test (same pattern as ``test_column_callbacks.py``).

The key regression case is run-13 defect 2: a state view outside the
Generation sub-tabs must keep the sub-tab bar visible because "Pipeline View"
is the way back for the whole state family (the former factory-layout view
was removed 2026-11-27 — the Factory Visualization now lives in the Step
Results modal's Layout tab — but the whole-state-views-show-the-bar rule
stays).

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_view_callbacks.py
"""

from ofact_ui.modules.data_driven_model_generation.callbacks.view_callbacks import (
    toggle_subtab_bar,
    update_content_visibility,
)


_FILEPATH = "configs/run13.yml"


def test_subtab_bar_hidden_without_filepath():
    assert toggle_subtab_bar("pipeline", "") == {"display": "none"}


def test_subtab_bar_hidden_on_control_view():
    assert toggle_subtab_bar("control", _FILEPATH) == {"display": "none"}


def test_subtab_bar_visible_on_pipeline_view():
    assert toggle_subtab_bar("pipeline", _FILEPATH)["display"] == "flex"


def test_subtab_bar_stays_visible_in_factory_layout():
    style = toggle_subtab_bar("factory-layout", _FILEPATH)
    assert style["display"] == "flex"


# ── update_content_visibility (sixth output: mg-msg-pipeline-init style) ─────


def test_manual_mode_shows_the_grid_and_hides_the_status_line():
    style = update_content_visibility(None, "manual")
    assert style[4] == {"display": "block"}
    assert style[5] == {"display": "none"}


def test_manual_mode_hides_the_dd_header():
    style = update_content_visibility(None, "manual")
    assert style[6] == {"display": "none"}


def test_from_data_keeps_the_dd_header_visible():
    style = update_content_visibility(_FILEPATH, "from_data")
    assert style[6] == {"display": "block"}


def test_from_data_with_config_keeps_the_status_line_visible():
    style = update_content_visibility(_FILEPATH, "from_data")
    assert style[5] == {"fontSize": "13px", "minHeight": "20px", "marginBottom": "8px"}


def test_other_modes_show_a_hint_and_keep_the_status_line_visible():
    style = update_content_visibility("", None)
    assert "Select a project folder" in style[1]
    assert style[5] != {"display": "none"}
    assert style[6] == {"display": "block"}
