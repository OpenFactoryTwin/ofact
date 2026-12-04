# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the state-now ledgers (T-0095).

Example:
    pytest -q ofact/env/simulation/v2/tests/test_ledgers.py
"""

import pytest

from ofact.env.simulation.v2.ledgers import Ledgers, ResourceLedger

PE_A, PE_B = object(), object()  # process executions are only identities here


@pytest.fixture
def ledgers(mini_factory):
    return Ledgers.from_state_model(mini_factory.state_model)


# ---------- ResourceLedger ----------


def test_resource_is_free_initially(mini_factory):
    assert ResourceLedger().is_free(mini_factory.agv)


def test_occupied_resource_is_not_free(mini_factory):
    resources = ResourceLedger()
    resources.occupy(mini_factory.agv, PE_A)
    assert not resources.is_free(mini_factory.agv)


def test_resource_cannot_be_occupied_by_two_process_executions(mini_factory):
    resources = ResourceLedger()
    resources.occupy(mini_factory.agv, PE_A)
    with pytest.raises(ValueError):
        resources.occupy(mini_factory.agv, PE_B)


def test_released_resource_is_free_again(mini_factory):
    resources = ResourceLedger()
    resources.occupy(mini_factory.agv, PE_A)
    resources.release(mini_factory.agv, PE_A)
    assert resources.is_free(mini_factory.agv)


def test_only_holder_can_release_resource(mini_factory):
    resources = ResourceLedger()
    resources.occupy(mini_factory.agv, PE_A)
    with pytest.raises(ValueError):
        resources.release(mini_factory.agv, PE_B)


def test_unavailability_is_recorded_and_cleared(mini_factory):
    resources = ResourceLedger()
    resources.set_unavailable_until(mini_factory.workstation, 120)
    recorded = resources.unavailable_until(mini_factory.workstation)
    resources.set_unavailable_until(mini_factory.workstation, None)
    assert (recorded, resources.unavailable_until(mini_factory.workstation)) == (
        120,
        None,
    )


# ---------- MaterialLedger ----------


def test_part_location_is_the_owning_resource_of_its_storage(mini_factory, ledgers):
    assert ledgers.material.location(mini_factory.shirts[0]) is mini_factory.warehouse


def test_part_is_available_at_its_location(mini_factory, ledgers):
    assert ledgers.material.is_available_at(
        mini_factory.shirts[0], mini_factory.warehouse
    )


def test_part_is_not_available_elsewhere(mini_factory, ledgers):
    assert not ledgers.material.is_available_at(
        mini_factory.shirts[0], mini_factory.workstation
    )


def test_taken_part_is_not_available(mini_factory, ledgers):
    shirt = mini_factory.shirts[0]
    ledgers.material.take(shirt, PE_A)
    assert not ledgers.material.is_available_at(shirt, mini_factory.warehouse)


def test_part_cannot_be_taken_by_two_process_executions(mini_factory, ledgers):
    ledgers.material.take(mini_factory.shirts[0], PE_A)
    with pytest.raises(ValueError):
        ledgers.material.take(mini_factory.shirts[0], PE_B)


def test_moved_and_released_part_is_available_at_destination(mini_factory, ledgers):
    shirt = mini_factory.shirts[0]
    ledgers.material.take(shirt, PE_A)
    ledgers.material.move(shirt, mini_factory.workstation)
    ledgers.material.release(shirt, PE_A)
    assert ledgers.material.is_available_at(shirt, mini_factory.workstation)


def test_pick_returns_free_part_with_lowest_identification(mini_factory, ledgers):
    first = min(mini_factory.shirts, key=lambda s: s.identification)
    assert ledgers.material.pick(mini_factory.t_shirt, mini_factory.warehouse) is first


def test_pick_skips_taken_parts(mini_factory, ledgers):
    first, second = sorted(mini_factory.shirts, key=lambda s: s.identification)
    ledgers.material.take(first, PE_A)
    assert ledgers.material.pick(mini_factory.t_shirt, mini_factory.warehouse) is second


def test_pick_without_free_part_returns_none(mini_factory, ledgers):
    for shirt in mini_factory.shirts:
        ledgers.material.take(shirt, PE_A)
    assert ledgers.material.pick(mini_factory.t_shirt, mini_factory.warehouse) is None


# ---------- StorageLedger ----------


def test_free_slots_follow_state_model_capacity(mini_factory, ledgers):
    assert ledgers.storage.free_slots(mini_factory.warehouse, mini_factory.t_shirt) == (
        mini_factory.warehouse.get_available_capacity_entity_type(mini_factory.t_shirt)
    )


def test_reserved_slot_fills_the_buffer(mini_factory, ledgers):
    ledgers.storage.reserve(mini_factory.workstation, mini_factory.t_shirt)
    assert not ledgers.storage.has_room(mini_factory.workstation, mini_factory.t_shirt)


def test_reserving_without_room_raises(mini_factory, ledgers):
    ledgers.storage.reserve(mini_factory.workstation, mini_factory.t_shirt)
    with pytest.raises(ValueError):
        ledgers.storage.reserve(mini_factory.workstation, mini_factory.t_shirt)


def test_cancelled_reservation_frees_the_slot(mini_factory, ledgers):
    ledgers.storage.reserve(mini_factory.workstation, mini_factory.t_shirt)
    ledgers.storage.cancel_reservation(mini_factory.workstation, mini_factory.t_shirt)
    assert ledgers.storage.has_room(mini_factory.workstation, mini_factory.t_shirt)


def test_arrived_entity_keeps_the_slot_occupied(mini_factory, ledgers):
    ledgers.storage.reserve(mini_factory.workstation, mini_factory.t_shirt)
    ledgers.storage.occupy_reserved(mini_factory.workstation, mini_factory.t_shirt)
    assert (
        ledgers.storage.free_slots(mini_factory.workstation, mini_factory.t_shirt) == 0
    )


def test_vacated_slot_is_free_again(mini_factory, ledgers):
    ledgers.storage.vacate(mini_factory.warehouse, mini_factory.t_shirt)
    assert ledgers.storage.free_slots(mini_factory.warehouse, mini_factory.t_shirt) == 2


def test_storage_of_moving_resource_is_tracked(mini_factory, ledgers):
    assert ledgers.storage.free_slots(mini_factory.agv, mini_factory.t_shirt) == 1


def test_resource_without_storage_for_the_type_has_room(mini_factory, ledgers):
    other_type = mini_factory.agv.entity_type
    assert ledgers.storage.has_room(mini_factory.workstation, other_type)


def test_storage_without_capacity_does_not_constrain_the_resource(mini_factory):
    workstation, t_shirt = mini_factory.workstation, mini_factory.t_shirt
    buffer = next(
        storage
        for storage in mini_factory.state_model.get_storages()
        if storage.name == "buffer"
    )
    buffer.capacity = None

    storage_ledger = Ledgers.from_state_model(mini_factory.state_model).storage
    storage_ledger.reserve(workstation, t_shirt)
    storage_ledger.reserve(workstation, t_shirt)

    assert not storage_ledger.is_constrained(workstation, t_shirt)
    assert storage_ledger.has_room(workstation, t_shirt)
