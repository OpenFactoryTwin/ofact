# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the project status of the page header.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_management/test_project_status.py
"""

import logging
from pathlib import Path

import dash
import pytest

from ofact_ui.modules.scenario_management.callbacks import project
from ofact_ui.modules.shared.context import Ctx

_SETTINGS = {"path_segments": ["t_shirt"], "simulation_enabled": True}


def _status():
    app = dash.Dash("test-project-status", suppress_callback_exceptions=True)
    ctx = Ctx(
        app=app,
        config={},
        logger=logging.getLogger("test"),
        project_root=Path("."),
        projects_base=Path("."),
        engine=None,
    )
    project._register_status_callback(ctx)
    return next(
        entry["callback"].__wrapped__
        for key, entry in app.callback_map.items()
        if "sa-scenario-select-status.children" in key
    )


@pytest.mark.parametrize(
    "use_case_config, text",
    [({"path": "t_shirt.yaml"}, "Ready and valid"), (None, "Ready")],
)
def test_a_valid_use_case_template_joins_the_ready_status(use_case_config, text):
    status = _status()(_SETTINGS, use_case_config)

    assert status.children[1] == text


def _url_sync(projects_base):
    app = dash.Dash("test-url-sync", suppress_callback_exceptions=True)
    ctx = Ctx(
        app=app,
        config={},
        logger=logging.getLogger("test"),
        project_root=Path("."),
        projects_base=projects_base,
        engine=None,
    )
    project._register_url_project_callback(ctx)
    return next(
        entry["callback"].__wrapped__
        for key, entry in app.callback_map.items()
        if "sa-settings-state-store.data" in key
    )


def test_the_same_project_in_the_url_does_not_rewrite_the_settings():
    from dash.exceptions import PreventUpdate

    sync = _url_sync(Path(__file__).resolve().parents[4] / "projects")
    state = sync("?project=t_shirt", None)

    with pytest.raises(PreventUpdate):
        sync("?project=t_shirt", state)


def test_the_slot_count_is_set_once():
    from ofact_ui.modules.scenario_analytics.utils import colors
    from ofact_ui.modules.shared import callback_factory

    assert colors.MAX_SCENARIOS == callback_factory.MAX_SCENARIOS
    assert len(callback_factory._DEFAULT_PREFIXES) == callback_factory.MAX_SCENARIOS


def _config_selected():
    from ofact_ui.modules.scenario_analytics import config_picker

    app = dash.Dash("test-config-picker", suppress_callback_exceptions=True)
    config_picker.register_config_picker(app)
    return next(
        entry["callback"].__wrapped__
        for key, entry in app.callback_map.items()
        if key.startswith("..sa-config-status.children")
    )


def test_no_config_hint_flashes_up_while_the_page_loads():
    status = _config_selected()(None, None)[0]

    assert status == ""


def test_a_missing_project_is_named():
    status = _config_selected()(None, {"path_segments": []})[0]

    assert "Select a project first" in status.children
