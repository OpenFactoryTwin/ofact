# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the order reset module for a fresh simulation start.

Orders integrated in a State Model often carry their executed past: the
``*_actual`` attributes and the executed ProcessExecutions of the loaded
history. The Order Pool Agent seeding skips such Orders
(``delivery_date_actual is not None``), so a simulation of a historical
model releases nothing. This module rolls the Orders back to a state the
Order Pool Agent releases again (ADR 0029: nothing fails silently).

Usage example:
    from ofact.twin.agent_control_v2.utils.order_reset import (
        reset_orders_for_release,
    )
    reset_orders_for_release(state_model)
"""

from __future__ import annotations

# Imports Part 1: Standard Imports
from typing import TYPE_CHECKING

# Imports Part 2: PIP Imports
# Imports Part 3: Project Imports
if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel


def reset_orders_for_release(state_model: "StateModel") -> int:
    """Reset all Orders and remove their ProcessExecutions.

    Every Order of the State Model is rolled back to a fresh start: the
    execution attributes (``release_date_actual``, ``start_time_actual``,
    ``end_time_actual``, ``delivery_date_actual``) become ``None`` and
    ``features_completed`` is emptied, so the Order Pool Agent seeding
    takes the Order into the release queue again. The ProcessExecutions
    of the Orders drop out of the model timeline, so the run plans and
    books new ones. Plan attributes (``order_date``, ``*_planned``,
    ``*_requested``) stay — they steer release sequencing and planning.

    Not for Replay: the mode plays back exactly the executed
    ProcessExecutions this function removes.

    Args:
        state_model: The StateModel whose Orders are reset (mutated).

    Returns:
        The number of reset Orders.
    """
    orders = state_model.get_orders()
    orders_set = {id(order) for order in orders}
    executed = [
        process_execution
        for process_execution in state_model.get_process_executions_list()
        if process_execution.order is not None
        and id(process_execution.order) in orders_set
    ]
    state_model.remove_process_executions(executed)

    for order in orders:
        order.release_date_actual = None
        order.start_time_actual = None
        order.end_time_actual = None
        order.delivery_date_actual = None
        order.features_completed = []

    return len(orders)
