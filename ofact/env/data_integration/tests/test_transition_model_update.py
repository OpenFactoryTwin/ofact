# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the transition model update of a generated Process (T-0324).

Origins and destinations of the ProcessExecutions become the possible origins and
destinations; the resource groups keep the resources used, so a transport by AGV
does not need the warehouse it starts from.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_transition_model_update.py
"""

from datetime import datetime

import ofact.twin.state_model.entities as ent
import ofact.twin.state_model.process_models as pm
import ofact.twin.state_model.processes as pro
from ofact.env.data_integration.refinement_and_update.static_model_update.transition_model import (
    TransitionModelUpdate,
)
from ofact.env.data_integration.tests.test_process_time_model_review import (
    _minimal_process,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes


def _transport():
    agv_type = ent.EntityType("main_part_agv_et")
    agv = ent.StationaryResource("main_part_agv0_nsr", agv_type)
    warehouse = ent.StationaryResource(
        "main_warehouse_w", ent.EntityType("warehouse_et")
    )
    label_attacher = ent.StationaryResource(
        "label_attacher_ws", ent.EntityType("label_attacher_et")
    )
    process = _minimal_process()
    process.resource_controller.resource_model.resource_groups = [
        pm.ResourceGroup(resources=[agv_type], main_resources=[agv_type])
    ]
    execution = pro.ProcessExecution(
        event_type=ProcessExecutionTypes.PLAN,
        process=process,
        executed_start_time=datetime(2026, 12, 7, 7),
        executed_end_time=datetime(2026, 12, 7, 7, 0, 31),
        resources_used=[(agv,)],
        main_resource=agv,
        origin=warehouse,
        destination=label_attacher,
    )
    TransitionModelUpdate().create_model(process, [execution], state_model=None)
    return process, agv_type, warehouse, label_attacher


def test_origin_and_destination_become_the_possible_ones():
    process, _, warehouse, label_attacher = _transport()

    transition_model = process.transition_controller.transition_model
    assert transition_model.possible_origins == [warehouse]
    assert transition_model.possible_destinations == [label_attacher]


def test_the_resource_group_keeps_the_resources_used():
    process, agv_type, _, _ = _transport()

    groups = process.resource_controller.resource_model.resource_groups
    assert [group.resources for group in groups] == [[agv_type]]
