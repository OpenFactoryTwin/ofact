# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that an Order has at most ``parallelism`` steps planned, not started.

E-027 F29 counted the steps in flight; T-0355 counts the planned steps not started yet,
requests ahead included.

Two VAPs without predecessor (label attaching and loading at the printer) are both
eligible at once; requesting the second while the first is in flight would plan the
main part at two stations.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_one_step_per_main_part.py
"""

from uuid import uuid4

from ofact.twin.agent_control_v2.agent_context.order import OrderProgress
from ofact.twin.agent_control_v2.utils.messaging_models import (
    PriorityChart,
    ValueAddedProcessNode,
)


def _label_or_load_first() -> PriorityChart:
    return PriorityChart(
        product_configuration_id="label_before_or_after",
        vaps={
            1: ValueAddedProcessNode(id=1, name="label_p", successors=[3]),
            2: ValueAddedProcessNode(id=2, name="load_p", successors=[3]),
            3: ValueAddedProcessNode(id=3, name="unload_p", predecessors=[1, 2]),
        },
    )


def _with_first_in_flight():
    progress = OrderProgress(owner_agent_id="order_agent")
    order_id = uuid4()
    progress.add_record(
        order_id=order_id, priority_chart=_label_or_load_first(), current_tick=0
    )
    first = progress.get_possible_vaps(order_id, limit=1)[0]
    progress.mark_vaps_requested(order_id, {first.instance_id: uuid4()}, 0)
    progress.end_planning_cycle(
        order_id, [first.instance_id], 0, expected_end_ticks={first.instance_id: 60}
    )
    return progress, order_id, first


def test_a_second_eligible_step_waits_while_one_is_in_flight():
    progress, order_id, _ = _with_first_in_flight()
    assert progress.get_possible_vaps(order_id, limit=1) == []


def test_without_a_limit_both_eligible_steps_are_requested():
    progress, order_id, first = _with_first_in_flight()
    candidates = progress.get_possible_vaps(order_id)
    assert [c.vap_id for c in candidates] == [3 - first.vap_id]


def _two_successors() -> PriorityChart:
    return PriorityChart(
        product_configuration_id="frame_then_saddle_or_pedal",
        vaps={
            1: ValueAddedProcessNode(id=1, name="frame_p", successors=[2, 3]),
            2: ValueAddedProcessNode(id=2, name="saddle_p", predecessors=[1]),
            3: ValueAddedProcessNode(id=3, name="pedal_p", predecessors=[1]),
        },
    )


def _started(instance) -> bool:
    return instance.started_tick is not None


def _award(progress, order_id, instance, end):
    negotiation_id = uuid4()
    progress.mark_vaps_requested(order_id, {instance.instance_id: negotiation_id}, 0)
    progress.end_planning_cycle(
        order_id,
        [instance.instance_id],
        0,
        expected_end_ticks={instance.instance_id: end},
    )
    return negotiation_id


def _frame_started(limit=1):
    progress = OrderProgress(owner_agent_id="order_agent")
    order_id = uuid4()
    progress.add_record(
        order_id=order_id, priority_chart=_two_successors(), current_tick=0
    )
    frame = progress.get_possible_vaps(order_id, limit=limit)[0]
    progress.mark_vap_started(_award(progress, order_id, frame, 60), 5)
    return progress, order_id


def _ahead(progress, order_id, limit):
    return progress.get_possible_vaps(
        order_id, limit=limit, depth_n=1, is_anchored=_started
    )


def test_a_started_step_unlocks_one_step_requested_ahead():
    progress, order_id = _frame_started()
    assert len(_ahead(progress, order_id, limit=1)) == 1


def test_a_planned_step_not_started_blocks_the_next_request_ahead():
    progress, order_id = _frame_started()
    _award(progress, order_id, _ahead(progress, order_id, limit=1)[0], 120)
    assert _ahead(progress, order_id, limit=1) == []


def test_parallelism_two_plans_both_successors_ahead():
    progress, order_id = _frame_started(limit=2)
    assert len(_ahead(progress, order_id, limit=2)) == 2


def test_the_serial_window_starts_after_every_step_in_flight():
    progress, order_id, first = _with_first_in_flight()
    record = progress.get_record(order_id)
    second = progress.get_possible_vaps(order_id)[0]
    assert progress.earliest_start_tick(record, second, 10, serial=True) == 60
    assert progress.earliest_start_tick(record, second, 10) == 10
