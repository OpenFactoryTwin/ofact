# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the static State Model views of the Step Results modal.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_state_model_views.py
"""

from pathlib import Path

import pytest

from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.data_driven_model_generation.utils import state_model_views

_MODEL = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "t_shirt_factory_no_flexibility.xlsx"
)


@pytest.fixture(scope="module")
def state_model():
    return deserialize_state_model(
        source_file_path=_MODEL, deserialization_required=True
    )


def test_the_overview_counts_the_static_elements(state_model):
    counts = state_model_views.overview(state_model).set_index("element")["count"]

    assert counts["Orders"] == len(state_model.get_orders())
    assert counts["Value added processes"] == len(
        state_model.get_value_added_processes()
    )
    assert "ProcessExecutions" not in counts.index


def test_the_parts_are_counted_per_entity_type(state_model):
    table = state_model_views.parts(state_model)

    assert table["parts"].sum() == len(state_model.get_parts())
    assert table["entity type"].is_unique


def test_the_resources_show_their_place_and_processes(state_model):
    table = state_model_views.resources(state_model)
    agvs = table[table["class"] == "ActiveMovingResource"]

    assert len(table) == len(state_model.get_all_resources())
    assert set(agvs["mobility"]) == {"moving"}
    assert (agvs["processes"] > 0).all()


def test_the_processes_show_their_time_model(state_model):
    table = state_model_views.processes(state_model).set_index("name")
    row = table.loc["label attaching black shirt"]

    assert row["kind"] == "value added"
    assert row["time model"] == "Normal"
    assert "mue=300.0" in row["parameters"]
    assert "Label Attacher" in row["resource types"]


def test_the_orders_show_planned_dates_only(state_model):
    table = state_model_views.orders(state_model)

    assert len(table) == len(state_model.get_orders())
    assert "delivery planned" in table.columns
    assert not any("actual" in column for column in table.columns)


def test_the_checks_accept_one_name_at_different_places(state_model):
    table = state_model_views.checks(state_model)

    assert "Resource name used more than once" not in set(table["check"])


def test_the_checks_name_a_resource_without_process(state_model):
    from ofact.twin.state_model.entities import EntityType

    resource = state_model.get_work_stations()[0]
    original = resource.entity_type
    resource.entity_type = EntityType(name="no process uses this type")
    try:
        table = state_model_views.checks(state_model)
    finally:
        resource.entity_type = original

    found = table[table["check"] == "Resource without process"]
    assert resource.name in set(found["element"])
