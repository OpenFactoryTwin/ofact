# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that an Order has at most ``parallelism`` steps in flight (E-027 F29).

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
