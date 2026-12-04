# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for StateModelAdaption (T-0137).

Characterisation of the existing ``duplicate_stationary_resource`` first, then
``duplicate_resource`` (ADR 0026 rule 4). Uses the t_shirt StateModel.

Usage example:
    pytest -q ofact/planning_services/tests/test_state_model_adaption.py
"""

from pathlib import Path

import pytest

from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)
from ofact.twin.state_model.probabilities import (
    NormalDistribution,
    SingleValueDistribution,
)

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "t_shirt_factory.xlsx"
)


@pytest.fixture
def state_model():
    return deserialize_state_model(
        source_file_path=_T_SHIRT_XLSX, deserialization_required=True
    )


def _static_name(obj):
    return obj.external_identifications["static_model"][0].lstrip("_")


def _resource(state_model, static_name):
    return next(
        r for r in state_model.get_all_resources() if _static_name(r) == static_name
    )


def _users(state_model, resource):
    """Process static name -> (as origin, as destination)."""
    users = {}
    for process in state_model.get_all_processes():
        transition_model = process.get_transition_model()
        if transition_model is None:
            continue
        origin = resource in transition_model.possible_origins
        destination = resource in transition_model.possible_destinations
        if origin or destination:
            users[_static_name(process)] = (origin, destination)
    return users


# ---------- characterisation: duplicate_stationary_resource (legacy) ----------


def test_legacy_duplicate_adds_the_copy_to_the_state_model(state_model):
    source = _resource(state_model, "screen_printer_ws")
    copy = StateModelAdaption(state_model).duplicate_stationary_resource(source.name)
    assert copy is not None
    assert copy in state_model.get_all_resources()
    assert copy.entity_type is source.entity_type


def test_legacy_duplicate_binds_the_copy_only_as_destination(state_model):
    source = _resource(state_model, "screen_printer_ws")
    copy = StateModelAdaption(state_model).duplicate_stationary_resource(source.name)
    copy_users = _users(state_model, copy)
    assert copy_users
    assert all(not origin for origin, _ in copy_users.values())


def test_legacy_duplicate_of_an_unknown_name_returns_none(state_model):
    assert StateModelAdaption(state_model).duplicate_stationary_resource("x") is None


# ---------- duplicate_resource ----------


def test_duplicate_keeps_entity_type_and_gets_the_new_name(state_model):
    source = _resource(state_model, "screen_printer_ws")
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    assert copy in state_model.get_all_resources()
    assert copy.entity_type is source.entity_type
    assert _static_name(copy) == "screen_printer2_ws"
    assert _static_name(source) == "screen_printer_ws"


def test_duplicate_is_bound_like_the_source_in_every_using_process(state_model):
    source = _resource(state_model, "screen_printer_ws")
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    assert _users(state_model, copy) == _users(state_model, source)


def test_duplicate_is_bound_only_into_the_selected_transition_models(state_model):
    source = _resource(state_model, "screen_printer_ws")
    selected = sorted(_users(state_model, source))[0]
    selected_model = next(
        p.get_transition_model()
        for p in state_model.get_all_processes()
        if _static_name(p) == selected
    )
    sharing = {
        _static_name(p)
        for p in state_model.get_all_processes()
        if p.get_transition_model() is selected_model
    }
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws", processes=[selected]
    )
    assert set(_users(state_model, copy)) == sharing


def test_duplicate_can_perform_the_processes_of_the_source(state_model):
    source = _resource(state_model, "screen_printer_ws")
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    for process in state_model.get_all_processes():
        if process.check_ability_to_perform_process_as_main_resource(source):
            assert process.check_ability_to_perform_process_as_main_resource(copy)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"source_resource": "missing", "new_name": "x"}, "unknown resource"),
        (
            {"source_resource": "screen_printer_ws", "new_name": "dtg_printer_ws"},
            "already in use",
        ),
        (
            {
                "source_resource": "screen_printer_ws",
                "new_name": "x",
                "processes": ["missing"],
            },
            "unknown process",
        ),
    ],
)
def test_invalid_input_raises_and_leaves_the_state_model_unchanged(
    state_model, kwargs, message
):
    before = len(state_model.get_all_resources())
    with pytest.raises(ValueError, match=message):
        StateModelAdaption(state_model).duplicate_resource(**kwargs)
    assert len(state_model.get_all_resources()) == before


def test_process_not_using_the_source_is_refused(state_model):
    source = _resource(state_model, "screen_printer_ws")
    unused = next(
        _static_name(p)
        for p in state_model.get_all_processes()
        if _static_name(p) and _static_name(p) not in _users(state_model, source)
    )
    with pytest.raises(ValueError, match="does not use"):
        StateModelAdaption(state_model).duplicate_resource(
            "screen_printer_ws", "x", processes=[unused]
        )


def test_duplicate_survives_a_static_round_trip_with_its_name(state_model, tmp_path):
    from ofact.twin.repository_services.persistence import serialize_state_model

    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    assert copy.name == "Screen Printer (screen_printer2_ws)"
    target = tmp_path / "variant.xlsx"
    serialize_state_model(state_model=state_model, target_file_path=target)
    reloaded = deserialize_state_model(
        source_file_path=target, deserialization_required=True
    )
    assert _resource(reloaded, "screen_printer2_ws").name == copy.name


# ---------- T-0144: duplicated resource must not disturb the model ----------


def _storage_ids(resource):
    return {
        entity_type: [id(storage) for storage in storages]
        for entity_type, storages in resource._buffer_stations._storage_places.items()
    }


def test_duplicate_leaves_the_buffer_storages_of_the_source_unchanged(state_model):
    source = _resource(state_model, "screen_printer_ws")
    before = _storage_ids(source)
    StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    assert _storage_ids(source) == before


def test_buffer_storages_of_the_copy_are_known_to_the_state_model(state_model):
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    resources = set(state_model.get_all_resources())
    assert all(s in resources for s in copy._buffer_stations.get_all_storages())


def _registrations(state_model, resource):
    return [
        entity_type
        for entity_type, resources in state_model.stationary_resources.items()
        if any(r is resource for r in resources)
    ]


def test_copy_is_registered_like_the_source_under_its_entity_type(state_model):
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    assert _registrations(state_model, copy) == [copy.entity_type]


def test_storages_of_the_copy_are_registered_like_the_source_storages(state_model):
    source = _resource(state_model, "screen_printer_ws")
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    source_storages = source._buffer_stations.get_all_storages()
    copy_storages = copy._buffer_stations.get_all_storages()
    assert [len(_registrations(state_model, s)) for s in copy_storages] == [
        len(_registrations(state_model, s)) for s in source_storages
    ]


def test_copy_keeps_position_and_size_after_a_static_round_trip(state_model, tmp_path):
    from ofact.twin.repository_services.persistence import serialize_state_model

    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    expected = (copy.position, copy.length, copy.width)
    target = tmp_path / "variant.xlsx"
    serialize_state_model(state_model=state_model, target_file_path=target)
    reloaded = deserialize_state_model(
        source_file_path=target, deserialization_required=True
    )
    body = _resource(reloaded, "screen_printer2_ws").physical_body
    assert (body.position, body.length, body.width) == expected


# ---------- Q13 (a): the copy and its storages move to a free area ----------


def _stations(state_model):
    return [
        r
        for r in state_model.get_all_resources()
        if r.__class__.__name__ in ("WorkStation", "Warehouse", "ConveyorBelt")
    ]


def _shifted(points, offset):
    return [(x + offset[0], y + offset[1]) for x, y in points]


def test_copy_moves_to_an_area_free_of_other_stations(state_model):
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    others = [s for s in _stations(state_model) if s is not copy]
    assert not any(copy.check_intersection_base_areas(s) for s in others)


def test_copy_stays_inside_the_plant(state_model):
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    xs = [x for x, _ in state_model.plant.corners]
    ys = [y for _, y in state_model.plant.corners]
    (x, y), half_w, half_l = copy.position, copy.width / 2, copy.length / 2
    assert min(xs) <= x - half_w and x + half_w <= max(xs)
    assert min(ys) <= y - half_l and y + half_l <= max(ys)


def test_storages_and_edges_of_the_copy_move_with_it(state_model):
    source = _resource(state_model, "screen_printer_ws")
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    offset = (
        copy.position[0] - source.position[0],
        copy.position[1] - source.position[1],
    )
    storages = copy._buffer_stations.get_all_storages()
    assert offset != (0, 0)
    assert {s.position for s in storages} == {copy.position}
    assert copy.entry_edge == _shifted(source.entry_edge, offset)
    assert copy.exit_edge == _shifted(source.exit_edge, offset)


def test_source_and_its_storages_keep_their_position(state_model):
    source = _resource(state_model, "screen_printer_ws")
    before = [source.position, list(source.entry_edge)]
    before += [s.position for s in source._buffer_stations.get_all_storages()]
    StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    after = [source.position, list(source.entry_edge)]
    after += [s.position for s in source._buffer_stations.get_all_storages()]
    assert after == before


# ---------- not only WorkStations: every resource type can be duplicated ----------


def _storages(resource):
    holder = getattr(resource, "_buffer_stations", None) or getattr(
        resource, "_storage_places", None
    )
    return holder.get_all_storages() if holder is not None else []


@pytest.mark.parametrize(
    "source",
    ["main_warehouse_w", "black_t_shirt_storage_s", "main_part_agv0_nsr"],
)
def test_other_resource_types_can_be_duplicated(state_model, source):
    copy = StateModelAdaption(state_model).duplicate_resource(source, "copy_x")
    assert _resource(state_model, "copy_x") is copy


def test_warehouse_copy_gets_own_storages_at_a_free_area(state_model):
    source = _resource(state_model, "main_warehouse_w")
    copy = StateModelAdaption(state_model).duplicate_resource(
        "main_warehouse_w", "main_warehouse2_w"
    )
    others = [s for s in _stations(state_model) if s is not copy]
    assert not any(copy.check_intersection_base_areas(s) for s in others)
    assert not set(map(id, _storages(copy))) & set(map(id, _storages(source)))
    offset = (
        copy.position[0] - source.position[0],
        copy.position[1] - source.position[1],
    )
    assert {s.position for s in _storages(copy)} == set(
        _shifted([s.position for s in _storages(source)], offset)
    )


def test_parts_of_a_duplicated_storage_are_own_and_known(state_model):
    source = _resource(state_model, "black_t_shirt_storage_s")
    copy = StateModelAdaption(state_model).duplicate_resource(
        "black_t_shirt_storage_s", "black_t_shirt_storage2_s"
    )
    parts = set(map(id, state_model.get_parts()))
    copied = [p for p in copy.stored_entities if p.__class__.__name__ == "Part"]
    assert copied and all(id(p) in parts for p in copied)
    assert not set(map(id, copied)) & set(map(id, source.stored_entities))
    assert all(p.situated_in is copy for p in copied)


# ---------- failure models (E-019 T-0154, ADR 0036) ----------


def _failure_expectations(resource):
    controller = resource.resource_failure_controller
    model = controller.get_model()
    return (
        model.get_time_to_next_failure(),
        model.get_expected_repair_duration(),
    )


def test_set_failure_model_gives_the_resource_mttf_and_mttr(state_model):
    StateModelAdaption(state_model).set_failure_model(
        "screen_printer_ws", SingleValueDistribution(3600), SingleValueDistribution(600)
    )

    resource = _resource(state_model, "screen_printer_ws")
    assert _failure_expectations(resource) == (3600, 600)


def test_set_failure_model_again_replaces_the_failure_behaviour(state_model):
    adaption = StateModelAdaption(state_model)
    adaption.set_failure_model(
        "screen_printer_ws", SingleValueDistribution(3600), SingleValueDistribution(600)
    )

    adaption.set_failure_model(
        "screen_printer_ws", SingleValueDistribution(7200), NormalDistribution(300, 60)
    )

    resource = _resource(state_model, "screen_printer_ws")
    assert _failure_expectations(resource) == (7200, 300)
    assert state_model.get_resource_controllers() == [
        resource.resource_failure_controller
    ]


def test_remove_failure_model_leaves_the_resource_without_failures(state_model):
    adaption = StateModelAdaption(state_model)
    adaption.set_failure_model(
        "screen_printer_ws", SingleValueDistribution(3600), SingleValueDistribution(600)
    )

    adaption.remove_failure_model("screen_printer_ws")

    assert (
        _resource(state_model, "screen_printer_ws").resource_failure_controller is None
    )
    assert state_model.get_resource_controllers() == []


def test_failure_model_survives_the_static_round_trip(state_model, tmp_path):
    StateModelAdaption(state_model).set_failure_model(
        "screen_printer_ws", SingleValueDistribution(3600), SingleValueDistribution(600)
    )
    target = tmp_path / "variant.xlsx"
    serialize_state_model(state_model=state_model, target_file_path=target)

    reloaded = deserialize_state_model(
        source_file_path=target, deserialization_required=True
    )

    assert _failure_expectations(_resource(reloaded, "screen_printer_ws")) == (
        3600,
        600,
    )


@pytest.mark.parametrize(
    "mttf, mttr",
    [
        (SingleValueDistribution(0), SingleValueDistribution(600)),
        (SingleValueDistribution(3600), SingleValueDistribution(-1)),
        (NormalDistribution(3600, -5), SingleValueDistribution(600)),
    ],
)
def test_set_failure_model_rejects_invalid_distributions(state_model, mttf, mttr):
    with pytest.raises(ValueError):
        StateModelAdaption(state_model).set_failure_model(
            "screen_printer_ws", mttf, mttr
        )

    assert (
        _resource(state_model, "screen_printer_ws").resource_failure_controller is None
    )


def test_failure_model_of_an_unknown_resource_raises(state_model):
    with pytest.raises(ValueError, match="unknown resource"):
        StateModelAdaption(state_model).remove_failure_model("no_such_ws")
