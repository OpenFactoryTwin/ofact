# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the gates and the all-or-nothing claim (T-0096).

Example:
    pytest -q ofact/env/simulation/v2/tests/test_claim.py
"""

import pytest

from ofact.env.simulation.v2.claim import (
    BlockingReason,
    ClaimEngine,
    PartGate,
    PoolGate,
    ResourceGate,
    ResourceTimeGate,
    StorageGate,
)
from ofact.env.simulation.v2.ledgers import Ledgers

PE_A, PE_B = object(), object()  # process executions are only identities here
NOW = 10


@pytest.fixture
def ledgers(mini_factory):
    return Ledgers.from_state_model(mini_factory.state_model)


def _transport_gates(factory, ledgers, shirt=None):
    """Gates of a transport warehouse -> printer by the AGV."""
    shirt = shirt or factory.shirts[0]
    return ClaimEngine.order(
        [
            StorageGate(factory.workstation, factory.t_shirt, ledgers.storage),
            PartGate(shirt, factory.warehouse, ledgers.material),
            ResourceGate(factory.agv, ledgers.resources),
            ResourceTimeGate(factory.agv, ledgers.resources),
        ]
    )


def test_all_gates_free_claims_everything(mini_factory, ledgers):
    result = ClaimEngine.try_claim(PE_A, _transport_gates(mini_factory, ledgers), NOW)
    assert result.ok and len(result.claimed) == 4


def test_claim_occupies_resource_takes_part_and_reserves_slot(mini_factory, ledgers):
    ClaimEngine.try_claim(PE_A, _transport_gates(mini_factory, ledgers), NOW)
    assert (
        ledgers.resources.holder(mini_factory.agv) is PE_A,
        ledgers.material.taken_by(mini_factory.shirts[0]) is PE_A,
        ledgers.storage.has_room(mini_factory.workstation, mini_factory.t_shirt),
    ) == (True, True, False)


def test_part_not_at_origin_blocks(mini_factory, ledgers):
    gate = PartGate(mini_factory.shirts[0], mini_factory.workstation, ledgers.material)
    result = ClaimEngine.try_claim(PE_A, [gate], NOW)
    assert result.blocker.reason is BlockingReason.PART_NOT_AT_ORIGIN


def test_part_taken_by_running_process_execution_blocks(mini_factory, ledgers):
    ledgers.material.take(mini_factory.shirts[0], PE_B)
    gate = PartGate(mini_factory.shirts[0], mini_factory.warehouse, ledgers.material)
    assert not ClaimEngine.try_claim(PE_A, [gate], NOW).ok


def test_occupied_resource_blocks(mini_factory, ledgers):
    ledgers.resources.occupy(mini_factory.agv, PE_B)
    result = ClaimEngine.try_claim(PE_A, _transport_gates(mini_factory, ledgers), NOW)
    assert result.blocker.reason is BlockingReason.RESOURCE_OCCUPIED


def test_resource_outside_working_time_blocks_with_retry_tick(mini_factory, ledgers):
    ledgers.resources.set_unavailable_until(mini_factory.agv, 60)
    result = ClaimEngine.try_claim(PE_A, _transport_gates(mini_factory, ledgers), NOW)
    assert (result.blocker.reason, result.blocker.retry_at) == (
        BlockingReason.RESOURCE_NOT_AVAILABLE,
        60,
    )


def test_resource_available_again_after_unavailable_until(mini_factory, ledgers):
    ledgers.resources.set_unavailable_until(mini_factory.agv, NOW)
    gate = ResourceTimeGate(mini_factory.agv, ledgers.resources)
    assert ClaimEngine.try_claim(PE_A, [gate], NOW).ok


def test_full_destination_storage_blocks(mini_factory, ledgers):
    ledgers.storage.reserve(mini_factory.workstation, mini_factory.t_shirt)
    result = ClaimEngine.try_claim(PE_A, _transport_gates(mini_factory, ledgers), NOW)
    assert result.blocker.reason is BlockingReason.STORAGE_FULL


def test_missing_stock_for_dispatched_part_blocks(mini_factory, ledgers):
    gate = PoolGate(mini_factory.t_shirt, mini_factory.workstation, ledgers.material)
    result = ClaimEngine.try_claim(PE_A, [gate], NOW)
    assert result.blocker.reason is BlockingReason.PART_NOT_AVAILABLE


def test_pool_gate_binds_free_part_with_lowest_identification(mini_factory, ledgers):
    gate = PoolGate(mini_factory.t_shirt, mini_factory.warehouse, ledgers.material)
    ClaimEngine.try_claim(PE_A, [gate], NOW)
    assert gate.bound_part is min(mini_factory.shirts, key=lambda s: s.identification)


def test_busy_gate_rolls_back_earlier_claims(mini_factory, ledgers):
    ledgers.storage.reserve(mini_factory.workstation, mini_factory.t_shirt)
    ClaimEngine.try_claim(PE_A, _transport_gates(mini_factory, ledgers), NOW)
    assert (
        ledgers.resources.is_free(mini_factory.agv),
        ledgers.material.taken_by(mini_factory.shirts[0]),
    ) == (True, None)


def test_claim_order_is_time_resource_part_pool_storage(mini_factory, ledgers):
    gates = _transport_gates(mini_factory, ledgers)
    assert [type(g).__name__ for g in gates] == [
        "ResourceTimeGate",
        "ResourceGate",
        "PartGate",
        "StorageGate",
    ]


def test_released_gates_free_resource_and_occupy_destination(mini_factory, ledgers):
    result = ClaimEngine.try_claim(PE_A, _transport_gates(mini_factory, ledgers), NOW)
    for gate in result.claimed:
        gate.release(PE_A)
    assert (
        ledgers.resources.is_free(mini_factory.agv),
        ledgers.storage.free_slots(mini_factory.workstation, mini_factory.t_shirt),
    ) == (True, 0)


def test_occupancy_gates_have_watch_keys_time_gate_has_none(mini_factory, ledgers):
    gates = _transport_gates(mini_factory, ledgers)
    assert [g.watch_key is None for g in gates] == [True, False, False, False]
