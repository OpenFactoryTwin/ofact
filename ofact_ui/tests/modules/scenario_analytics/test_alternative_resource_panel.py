# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the alternative resource in the process model card (T-0279).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_alternative_resource_panel.py
"""

import shutil
from pathlib import Path

import pytest

from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.manual_model_generation.resource_duplication import save_variant
from ofact_ui.modules.scenario_analytics import column_changes
from ofact_ui.modules.scenario_analytics.layouts import (
    process_model,
    resource_duplication,
)

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_BASE = "t_shirt_factory_no_flexibility"
_SCREEN = "screen printing (basic)"
_ADD, _REMOVE = process_model.ALTERNATIVE_OPERATIONS
_SOURCE, _TARGET = "sa-test-alt-src", "sa-test-alt-dst"


@pytest.fixture
def model():
    return deserialize_state_model(
        source_file_path=_T_SHIRT / "models" / "state" / f"{_BASE}.xlsx",
        deserialization_required=True,
    )


@pytest.fixture
def agents():
    return process_model.column_agent_config(
        _T_SHIRT, "t_shirt_no_flexibility_screen_printer_failures.yaml"
    )


@pytest.fixture(autouse=True)
def _clean():
    yield
    for pfx in (_SOURCE, _TARGET):
        resource_duplication._COLUMN_MODELS.pop(pfx, None)
        resource_duplication._ADAPTED.discard(pfx)
        resource_duplication._KEEP_ON_LOAD.discard(pfx)
        column_changes.reset(pfx)


def _values(options):
    return [option["value"] for option in options]


def _add(state_model, agent_config=None):
    return process_model.apply_alternative(
        state_model, _ADD, _SCREEN, "screen_printer_ws", "dtg_printer_ws", agent_config
    )


def test_the_card_carries_resource_and_alternative():
    ids = [getattr(c, "id", None) for c in _walk(process_model.process_panel("sa-s9"))]

    assert {"sa-s9-proc-resource", "sa-s9-proc-alternative"} <= set(ids)


def _walk(component):
    yield component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, str):
            yield from _walk(child)


def test_add_offers_the_main_resource_and_other_stations(model):
    resources = process_model.resource_options(model, _SCREEN, _ADD)
    alternatives = _values(
        process_model.alternative_options(model, _SCREEN, _ADD, "screen_printer_ws")
    )

    assert _values(resources) == ["screen_printer_ws"]
    assert "dtg_printer_ws" in alternatives
    assert "screen_printer_ws" not in alternatives
    assert not any("storage" in name or "warehouse" in name for name in alternatives)


def test_remove_offers_only_added_alternatives(model):
    assert process_model.resource_options(model, _SCREEN, _REMOVE) == []

    _add(model)

    assert _values(process_model.resource_options(model, _SCREEN, _REMOVE)) == [
        "screen_printer_ws"
    ]
    assert _values(
        process_model.alternative_options(model, _SCREEN, _REMOVE, "screen_printer_ws")
    ) == ["dtg_printer_ws"]


def test_add_changes_the_model_and_names_the_change(model, agents):
    message, changed = _add(model, agents)

    assert changed
    assert message == (
        "screen printing (basic): alternative resource Direct to Garment Printer "
        "for Screen Printer"
    )
    info = process_model.process_info(model, _SCREEN)
    assert (
        info[-1]
        == "Resources: Screen Printer + Main Part AGV | DTG Printer + Main Part AGV"
    )


def test_an_alternative_no_agent_holds_is_refused(model):
    config = ScenarioConfig.from_dict(
        {
            "scenario": {"name": "x", "state_model": "../state/x.xlsx"},
            "release": {"criterion": {"type": "IMMEDIATE"}},
            "agents": {
                "order_pool": {"name": "order_pool_agent"},
                "resource_agents": [
                    {"name": "screen_printer_agent", "resources": ["screen_printer_ws"]}
                ],
            },
        },
        base_path=_T_SHIRT / "models" / "scenarios",
    )

    message, changed = _add(model, config)

    assert not changed
    assert "no resource agent holds 'dtg_printer_ws'" in message
    assert StateModelAdaption(model).alternative_resources(_SCREEN) == []


def test_remove_takes_the_alternative_back(model):
    _add(model)

    message, changed = process_model.apply_alternative(
        model, _REMOVE, _SCREEN, "screen_printer_ws", "dtg_printer_ws"
    )

    assert changed and message.endswith("removed")
    assert StateModelAdaption(model).alternative_resources(_SCREEN) == []


def test_the_generic_apply_does_not_run_an_alternative_operation(model):
    assert process_model.apply_operation(model, _ADD, _SCREEN, [], None) == (
        "Select a resource and an alternative.",
        False,
    )


def test_a_duplicated_column_carries_the_alternative_and_its_change(model):
    resource_duplication._COLUMN_MODELS[_SOURCE] = model
    message, _ = _add(model)
    resource_duplication.mark_adapted(_SOURCE)
    column_changes.add(_SOURCE, message)

    resource_duplication.copy_column_model(_SOURCE, _TARGET)
    column_changes.copy_changes(_SOURCE, _TARGET, "Base")

    copy = resource_duplication.column_model(_TARGET)
    assert copy is not model
    assert StateModelAdaption(copy).alternative_resources(_SCREEN) == [
        ("screen_printer_ws", "dtg_printer_ws")
    ]
    assert column_changes.entries(_TARGET)[0] == message
    assert resource_duplication.edited_column_model(_TARGET) is copy


def test_a_saved_variant_reloads_with_the_alternative(model, tmp_path):
    (tmp_path / "models" / "state").mkdir(parents=True)
    (tmp_path / "models" / "agents").mkdir()
    shutil.copy(
        _T_SHIRT / "models" / "state" / f"{_BASE}.xlsx",
        tmp_path / "models" / "state" / f"{_BASE}.xlsx",
    )
    _add(model)

    static_path, _ = save_variant(
        model, tmp_path, _BASE, "flexible", [], model_changed=True
    )

    reloaded = deserialize_state_model(
        source_file_path=static_path, deserialization_required=True
    )
    assert StateModelAdaption(reloaded).alternative_resources(_SCREEN) == [
        ("screen_printer_ws", "dtg_printer_ws")
    ]
