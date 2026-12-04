# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the "New Resource" card of a scenario column (ADR 0043, T-0194).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_new_resource_card.py
"""

import shutil
from pathlib import Path

import pytest

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.manual_model_generation import resource_duplication as dup
from ofact_ui.modules.scenario_analytics.layouts.resource_duplication import (
    duplication_panel,
    new_resource_proposal,
)

_STATE = (
    Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "models" / "state"
)
# frozen copy: Model Generation runs in the UI overwrite models/state (T-0329)
_FROZEN = Path(__file__).resolve().parents[4] / "projects" / "t_shirt" / "test_data"


def _load(path: Path):
    return deserialize_state_model(source_file_path=path, deserialization_required=True)


@pytest.fixture
def generated():
    return _load(_FROZEN / "generated_model.xlsx")


@pytest.fixture
def factory():
    return _load(_STATE / "t_shirt_factory.xlsx")


def _ids(component) -> set:
    found = {getattr(component, "id", None)}
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, str):
            found |= _ids(child)
    return found


def _names(state_model) -> set:
    return {
        r.external_identifications["static_model"][0].lstrip("_")
        for r in state_model.get_all_resources()
    }


def _new_printer(processes=None):
    return new_resource_proposal(
        None,
        "dtg_printer2_ws_sr",
        processes,
        "dtg_printer_et",
        "dtg_printer_ws_ap",
        (5, 5),
        1,
        1,
    )


def test_card_has_the_template_and_the_attribute_inputs():
    ids = _ids(duplication_panel("x"))
    assert {
        "x-dup-source",
        "x-dup-new-name",
        "x-dup-entity-type",
        "x-dup-plan",
        "x-dup-pos-x",
        "x-dup-pos-y",
        "x-dup-length",
        "x-dup-width",
        "x-dup-processes",
        "x-dup-apply",
        "x-dup-msg",
    } <= ids


def test_entity_types_without_template_are_the_plain_stationary_ones(
    generated, factory
):
    assert {"label": "dtg_printer_et", "value": "dtg_printer_et"} in (
        dup.entity_type_options(generated)
    )
    assert "dtg_printer_et" not in {
        o["value"] for o in dup.entity_type_options(factory)
    }


def test_availability_plans_are_listed(generated):
    assert {"label": "dtg_printer_ws_ap", "value": "dtg_printer_ws_ap"} in (
        dup.availability_plan_options(generated)
    )


def test_processes_of_an_entity_type_are_those_its_resource_groups_hold(generated):
    # transports to and from the printer hold only the AGV (T-0324)
    assert {
        o["value"] for o in dup.entity_type_process_options(generated, "dtg_printer_et")
    } == {"dtg_printing_vap", "white_t_shirt_vap"}


def test_card_without_template_adds_and_records_the_resource(generated):
    proposal = _new_printer(["dtg_printing_vap"])
    assert dup.apply_new_resource(generated, proposal) == []
    assert "dtg_printer2_ws_sr" in _names(generated)
    assert dup.duplications_of(generated) == [
        ("dtg_printer_ws_sr", "dtg_printer2_ws_sr")
    ]


def test_card_with_template_duplicates(factory):
    proposal = new_resource_proposal(
        "dtg_printer_ws", "dtg_printer2_ws", None, None, None, (None, None), None, None
    )
    assert dup.apply_new_resource(factory, proposal) == []
    assert dup.duplications_of(factory) == [("dtg_printer_ws", "dtg_printer2_ws")]


def test_card_reports_missing_attributes_and_changes_nothing(generated):
    proposal = new_resource_proposal(
        None, "x_ws", None, "dtg_printer_et", None, (None, None), None, None
    )
    before = _names(generated)
    assert dup.apply_new_resource(generated, proposal) == [
        "without template required: availability_plan, position, length, width"
    ]
    assert _names(generated) == before


def test_saved_variant_puts_the_new_resource_into_the_agent_pool(generated, tmp_path):
    models = tmp_path / "models"
    (models / "state").mkdir(parents=True)
    (models / "agents").mkdir()
    shutil.copy(_FROZEN / "generated_model.xlsx", models / "state")
    dup.apply_new_resource(generated, _new_printer(["dtg_printing_vap"]))
    _, yaml_path = dup.save_variant(
        generated,
        tmp_path,
        "generated_model",
        "dtg2",
        dup.duplications_of(generated),
    )
    config = ScenarioConfig.from_file(yaml_path)
    pools = [
        [name.lstrip("_") for name in agent.resources]
        for agent in config.agents.resource_agents
    ]
    assert ["dtg_printer_ws_sr", "dtg_printer2_ws_sr"] in pools
