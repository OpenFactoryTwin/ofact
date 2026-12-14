# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2022-2026
# This file was developed with AI assistance.
"""This file tests the StateModel: saving and loading, queries and changes.

Static State Model (xlsx) and Dynamic State Model (pkl): after a round trip the
model holds the same number of objects of every kind; the pkl round trip keeps
every object as it was. Queries and changes run on the t_shirt model. The rewrite replaces a script that ran at import and
needed ``projects/tutorial/models/twin/mini.xlsx`` (no longer in the repository).

Usage example:
    pytest -q ofact/twin/state_model/test/test_model.py
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)
from ofact.twin.state_model.basic_elements import DigitalTwinObject
from ofact.twin.state_model.entities import Part
from ofact.twin.state_model.model import process_execution_data_type

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "t_shirt_factory.xlsx"
)

# attributes of the StateModel that are indices, not model content
_INDICES = {
    "dt_objects_directory",
    "_objects_by_external_identification",
    "state_model_class_mapper",
    "processes_by_main_parts",
    "processes_by_main_resource",
}


def _object_lists(state_model) -> dict[str, list]:
    return {
        name: value
        for name, value in vars(state_model).items()
        if name not in _INDICES and isinstance(value, list)
    }


@pytest.fixture(scope="module")
def state_model():
    return deserialize_state_model(
        source_file_path=_T_SHIRT_XLSX, deserialization_required=True
    )


def _round_trip(state_model, target: Path, dynamics: bool):
    serialize_state_model(
        state_model=state_model, target_file_path=target, dynamics=dynamics
    )
    if dynamics:
        return deserialize_state_model(
            source_file_path=target, persistence_format="pkl", dynamics=True
        )
    return deserialize_state_model(
        source_file_path=target, deserialization_required=True
    )


def test_the_static_round_trip_keeps_the_number_of_objects(state_model, tmp_path):
    reloaded = _round_trip(state_model, tmp_path / "model.xlsx", dynamics=False)

    before = {
        name: len(objects) for name, objects in _object_lists(state_model).items()
    }
    after = {name: len(objects) for name, objects in _object_lists(reloaded).items()}

    assert after == before


def test_the_dynamic_round_trip_keeps_every_object(state_model, tmp_path):
    reloaded = _round_trip(state_model, tmp_path / "model.pkl", dynamics=True)
    reloaded_lists = _object_lists(reloaded)

    for name, objects in _object_lists(state_model).items():
        by_id = {
            obj.identification: obj
            for obj in reloaded_lists[name]
            if isinstance(obj, DigitalTwinObject)
        }
        for obj in objects:
            if isinstance(obj, DigitalTwinObject):
                assert by_id[obj.identification].representation() == (
                    obj.representation()
                ), f"{name}: {obj.identification}"


@pytest.fixture
def changeable_state_model():
    return deserialize_state_model(
        source_file_path=_T_SHIRT_XLSX, deserialization_required=True
    )


# queries


def test_an_object_is_found_by_its_identification(state_model):
    work_station = state_model.get_work_stations()[0]
    process = state_model.get_all_processes()[0]

    assert state_model.get_object_by_id(work_station.identification) is work_station
    assert state_model.get_object_by_id(process.identification) is process


def test_an_unknown_identification_finds_no_object(state_model):
    assert state_model.get_object_by_id(10**9) is None
    assert state_model.get_object_by_id("no id") is None


def test_an_object_is_found_by_its_external_identification(state_model):
    work_station = state_model.get_work_stations()[0]
    external_id = work_station.external_identifications["static_model"][0]

    assert state_model.get_object_by_external_identification(
        external_id=external_id, class_name="WorkStation"
    ) == [work_station]
    assert (
        state_model.get_object_by_external_identification(external_id=external_id) == []
    )


def test_objects_are_found_by_their_class_name(state_model):
    assert state_model.get_objects_by_class_name("WorkStation") == (
        state_model.get_work_stations()
    )


def test_all_resources_are_the_stationary_and_the_non_stationary_ones(state_model):
    all_resources = state_model.get_all_resources()

    assert len(all_resources) == len(state_model.get_stationary_resources()) + len(
        state_model.get_non_stationary_resources()
    )


def test_all_processes_are_the_processes_and_the_value_added_processes(state_model):
    assert len(state_model.get_all_processes()) == len(
        state_model.get_processes()
    ) + len(state_model.get_value_added_processes())


def test_resources_are_found_by_their_entity_type(state_model):
    work_station = state_model.get_work_stations()[0]
    entity_type = work_station.entity_type

    resources = state_model.get_all_resources_by_entity_types([entity_type])

    assert work_station in resources[entity_type]


def test_no_order_of_a_static_model_is_finished(state_model):
    orders = state_model.get_orders()

    assert orders
    assert state_model.get_orders_not_finished() == list(orders)
    assert state_model.get_number_of_orders_finished() == 0


def test_the_first_unassigned_identification_is_above_every_object(state_model):
    first_unassigned = state_model.get_first_unassigned_identification()

    assert all(
        resource.identification < first_unassigned
        for resource in state_model.get_all_resources()
    )


# changes


def test_a_part_is_added_once_and_deleted(changeable_state_model):
    part_type = changeable_state_model.get_part_types()[0]
    part = Part("added part", part_type)
    before = len(changeable_state_model.get_parts())

    changeable_state_model.add_part(part)
    changeable_state_model.add_part(part)
    assert len(changeable_state_model.get_parts()) == before + 1

    changeable_state_model.delete_part(part)
    assert len(changeable_state_model.get_parts()) == before


def test_an_order_is_deleted_and_added_again(changeable_state_model):
    order = changeable_state_model.get_orders()[0]
    before = len(changeable_state_model.get_orders())

    changeable_state_model.delete_order(order)
    assert order not in list(changeable_state_model.get_orders())

    changeable_state_model.add_order(order)
    assert len(changeable_state_model.get_orders()) == before
    assert changeable_state_model.get_orders()[-1] is order


def test_a_duplicate_has_the_same_identifications_but_own_objects(state_model):
    duplicate = state_model.duplicate()

    def identifications(model):
        return sorted(resource.identification for resource in model.get_all_resources())

    assert identifications(duplicate) == identifications(state_model)
    assert not any(
        original is copied
        for original in state_model.get_all_resources()
        for copied in duplicate.get_all_resources()
    )


def test_consideration_period_ignores_missing_end_times(state_model, monkeypatch):
    process_executions = np.array(
        [
            (
                np.datetime64("2026-12-07T07:00"),
                np.datetime64("2026-12-07T08:00"),
                None,
                None,
            ),
            (np.datetime64("2026-12-07T09:00"), np.datetime64("NaT"), None, None),
        ],
        dtype=process_execution_data_type,
    )
    monkeypatch.setattr(state_model, "process_executions", process_executions)

    assert state_model.get_consideration_period() == (
        datetime(2026, 12, 7, 7, 0),
        datetime(2026, 12, 7, 8, 0),
    )


def test_capacity_utilization_ignores_a_missing_last_end_time(
    state_model, monkeypatch
):
    process_executions = np.array(
        [
            (
                np.datetime64("2026-12-07T07:00"),
                np.datetime64("2026-12-07T08:00"),
                None,
                None,
            ),
            (np.datetime64("2026-12-07T09:00"), np.datetime64("NaT"), None, None),
        ],
        dtype=process_execution_data_type,
    )
    monkeypatch.setattr(state_model, "process_executions", process_executions)
    names = [resource.name for resource in state_model.get_all_resources()]

    utilization = state_model.get_resource_capacity_utilization_dict(names)

    assert utilization
    assert not any(np.isnan(value) for value in utilization.values())
