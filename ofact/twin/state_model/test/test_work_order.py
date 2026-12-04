# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2022-2026
# This file was developed with AI assistance.
"""This file tests the bill of materials and the finished part of a WorkOrder.

Uses the first Order of the t_shirt model (formerly a random Order of
``files/mini.xlsx`` in an old format).

Usage example:
    pytest -q ofact/twin/state_model/test/test_work_order.py
"""

from pathlib import Path

import pytest

import ofact.twin.state_model.entities as e
import ofact.twin.state_model.processes as p
from ofact.twin.repository_services.persistence import deserialize_state_model

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "t_shirt_factory.xlsx"
)


@pytest.fixture(scope="module")
def work_order():
    state_model = deserialize_state_model(
        source_file_path=_T_SHIRT_XLSX, deserialization_required=True
    )
    order = state_model.get_orders()[0]
    requested = p.WorkOrder.convert_features_to_value_added_processes_requested(
        order.get_features_with_value_added_processes(),
        state_model.get_feature_process_mapper(),
    )
    return p.WorkOrder(
        value_added_processes_completed={},
        value_added_processes_requested=requested,
        order=order,
    )


def test_the_bill_of_materials_lists_entity_types(work_order):
    bill_of_materials = work_order.create_bill_of_materials()

    assert bill_of_materials
    assert all(
        isinstance(entity_type, e.EntityType) for entity_type in bill_of_materials
    )


def test_the_finished_part_has_an_entity_type(work_order):
    assert isinstance(work_order.get_finished_part_entity_type(), e.EntityType)
