# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the Step Results modal callbacks: one tab per pipeline step
(Adapter, Preprocessing, State Model) whose results the dropdown lists, the
content per selected result, and the sync between the pre-built modal responses
and the shared modal outputs list. Importing the module also registers its
callbacks, so collection doubles as an app-import smoke test.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_step_result_callbacks.py
"""

from types import SimpleNamespace

import pandas as pd

from ofact_ui.modules.data_driven_model_generation.callbacks import (
    step_result_callbacks as callbacks,
)

_SHOW = {"padding": "16px 24px"}
_HIDE = {"display": "none"}


def _executor(state_model=None, process_model_done=False):
    frame = pd.DataFrame({"a": [1, 2]})
    return SimpleNamespace(
        _raw_event_logs={"executions": frame, "orders": frame},
        _preprocessed_logs={"executions": frame},
        _state_model=state_model,
        status={"ProcessModelUpdate": "done"} if process_model_done else {},
    )


def _values(options):
    return [option["value"] for option in options]


def test_the_results_are_grouped_by_pipeline_step():
    groups = callbacks.result_groups(
        _executor(state_model=object(), process_model_done=True)
    )

    assert _values(groups["raw"]) == ["raw::executions", "raw::orders"]
    assert _values(groups["prep"]) == ["prep::executions"]
    assert [option["label"] for option in groups["sm"]] == [
        "Overview",
        "Resources",
        "Processes",
        "Process Model Results",
        "Orders",
        "Checks",
        "Layout",
    ]


def test_a_step_without_results_has_an_empty_tab():
    groups = callbacks.result_groups(_executor())

    assert groups["sm"] == []
    assert callbacks.tab_view(groups, "raw") == (
        "mg-subtab-active",
        "mg-subtab-inactive",
        "mg-subtab-inactive",
        False,
        False,
        True,
    )


def test_a_result_belongs_to_its_tab():
    assert callbacks.group_of("raw::executions") == "raw"
    assert callbacks.group_of("prep::executions") == "prep"
    assert callbacks.group_of("sm::summary") == "sm"
    assert callbacks.group_of("pm::results") == "sm"
    assert callbacks.group_of("sm::layout") == "sm"


def test_the_layout_shows_the_factory_visualization_only():
    view = callbacks.section_view("sm::layout", [], [], "")

    assert view[3:] == (_HIDE, _HIDE, _HIDE, _SHOW)


def test_the_process_model_results_show_the_graphs_only():
    view = callbacks.section_view("pm::results", [], [], "")

    assert view[3:] == (_HIDE, _HIDE, _SHOW, _HIDE)


def test_a_table_result_shows_the_table_and_its_size():
    view = callbacks.section_view("raw::executions", [{"a": 1}], [{"id": "a"}], "1 row")

    assert view[:3] == ([{"a": 1}], [{"id": "a"}], "1 row")
    assert view[4:] == (_SHOW, _HIDE, _HIDE)


def test_opening_starts_on_the_tab_of_the_first_result():
    response = callbacks._open_modal(_executor(state_model=object()))

    assert _values(response[1]) == ["raw::executions", "raw::orders"]
    assert response[2] == "raw::executions"


def test_a_preselected_state_model_result_opens_the_state_model_tab():
    response = callbacks._open_modal(
        _executor(state_model=object()), preselect="sm::summary"
    )

    assert _values(response[1])[0] == "sm::summary"
    assert _values(response[1])[-1] == "sm::layout"
    assert response[2] == "sm::summary"


def test_modal_responses_match_the_outputs_list():
    # every pre-built response tuple must fill exactly the shared modal outputs
    outputs = len(callbacks._MODAL_OUTPUTS)
    assert len(callbacks._MODAL_CLOSE) == outputs
    assert len(callbacks._MODAL_NO_EXEC) == outputs
    assert len(callbacks._MODAL_NO_DATA) == outputs
    assert len(callbacks._open_modal(_executor(state_model=object()))) == outputs


def test_a_view_that_fails_leaves_the_modal_usable():
    records, columns, shape = callbacks._load_table(
        "sm::resources", _executor(state_model=object())
    )

    assert (records, columns) == ([], [])
    assert shape.startswith("This view is not available")
