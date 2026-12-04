# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file characterises the process sequence of the StateModel WorkOrder (T-0149 step 1).

ADR 0030 makes the WorkOrder the source of the v2 process sequence. These tests
record its current behaviour on generated t_shirt and bicycle Orders: possible
ValueAddedProcesses come from the predecessors only (alternatives per tuple),
completing every possible VAP in turn finishes the Order, and the Features are
completed with the given ProcessExecutions.

Usage example:
    pytest -q ofact/twin/state_model/test/test_work_order_sequence.py
"""

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.twin.repository_services.deserialization.order_types import OrderType
from ofact.twin.state_model.processes import ProcessExecution, WorkOrder

_PROJECTS = Path(__file__).resolve().parents[4] / "projects"
_SCENARIOS = _PROJECTS / "bicycle_world" / "scenarios"
_T_SHIRT = _PROJECTS / "t_shirt" / "models" / "state" / "t_shirt_factory.xlsx"
_BICYCLE = _SCENARIOS / "current" / "models" / "state" / "bicycle_factory.xlsx"
_START = datetime(2025, 1, 1)

_BLACK = [
    "produce black t shirt",
    "screen printing (basic)",
    "main part unloading",
    "customer delivery",
]
_WHITE = [
    "produce white t shirt",
    "direct to garment printing (detailed)",
    "main part unloading",
    "customer delivery",
]


def _with_orders(path):
    random.seed(42)
    np.random.seed(42)
    return deserialize_state_model(
        path,
        persistence_format="xlsx",
        deserialization_required=True,
        state_model_generation_settings={
            "order_generation_from_excel": False,
            "customer_generation_from_excel": True,
            "customer_amount": 2,
            "order_amount": 3,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
    )


@pytest.fixture
def t_shirt():
    return _with_orders(_T_SHIRT)


@pytest.fixture(scope="module")
def bicycle():
    return _with_orders(_BICYCLE)


def _work_order(state_model, order):
    requested = WorkOrder.convert_features_to_value_added_processes_requested(
        order.get_features_with_value_added_processes(),
        state_model.get_feature_process_mapper(),
    )
    return WorkOrder(
        value_added_processes_completed={},
        value_added_processes_requested=requested,
        order=order,
    )


def _execution(vap, order, step):
    start = _START + timedelta(minutes=step)
    return ProcessExecution(
        event_type=ProcessExecution.EventTypes.ACTUAL,
        process=vap,
        executed_start_time=start,
        executed_end_time=start + timedelta(seconds=30),
        order=order,
    )


def _walk(work_order):
    """Complete the alphabetically first possible VAP until none is left."""
    sequence = []
    while work_order.possible_value_added_processes:
        vap = min(work_order.possible_value_added_processes, key=lambda v: v.name)
        work_order.complete_value_added_process(
            vap, [_execution(vap, work_order.order, len(sequence))]
        )
        sequence.append(vap.name)
    return sequence


def test_t_shirt_orders_run_through_their_print_variant(t_shirt):
    sequences = [_walk(_work_order(t_shirt, o)) for o in t_shirt.get_orders()]
    assert sequences and all(s in (_BLACK, _WHITE) for s in sequences)


def test_one_produced_shirt_enables_the_print_of_the_alternatives(t_shirt):
    order = t_shirt.get_orders()[0]
    work_order = _work_order(t_shirt, order)
    first = work_order.possible_value_added_processes[0]
    work_order.complete_value_added_process(first, [_execution(first, order, 0)])
    assert [v.name for v in work_order.possible_value_added_processes] in (
        [_BLACK[1]],
        [_WHITE[1]],
    )


def test_bicycle_orders_finish_without_successor_lists(bicycle):
    results = []
    for order in bicycle.get_orders():
        work_order = _work_order(bicycle, order)
        requested = len(work_order.get_value_added_processes_requested_lst())
        sequence = _walk(work_order)
        results.append(
            (
                len(sequence) == requested,
                work_order.get_value_added_processes_requested_lst(),
                order.features_requested,
            )
        )
    assert results == [(True, [], [])] * len(results)


def test_completion_completes_the_features_and_sets_the_actual_start(t_shirt):
    order = t_shirt.get_orders()[0]
    features = list(order.features_requested)
    _walk(_work_order(t_shirt, order))
    assert (
        order.features_requested,
        set(features) <= set(order.features_completed),
        order.start_time_actual,
    ) == ([], True, _START)


def test_completion_without_process_executions_is_refused(t_shirt):
    order = t_shirt.get_orders()[1]
    work_order = _work_order(t_shirt, order)
    vap = work_order.possible_value_added_processes[0]
    with pytest.raises(IndexError):
        work_order.complete_value_added_process(vap)
