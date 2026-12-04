# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of dispatched further resources (ADR 0022, E-017 T-0124).

A further resource the plan-PE leaves open (e.g. the AGV that moves a box) is
assigned by the simulation execution at start. Uses the real
``box_carrier_factory``.

Example:
    pytest -q ofact/env/simulation/v2/tests/test_dispatched_resources.py
"""

from datetime import datetime, timedelta

import ofact.twin.state_model.processes as pr
from ofact.env.simulation.v2.completion import ActualCompletion
from ofact.env.simulation.v2.engine import SimulationExecution
from ofact.env.simulation.v2.events import ExecutionState, read_plan
from ofact.env.simulation.v2.ledgers import Ledgers
from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock

START = datetime(2025, 7, 4, 7, 0)
CLOCK = SimulationClock(START)


def _move_box(f, start_s=0):
    process = f.processes["move_box_p"]
    shirt = f.shirts[0]
    main_node = process.transformation_controller.get_root_nodes()[0]
    start = START + timedelta(seconds=start_s)
    return pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        process,
        executed_start_time=start,
        executed_end_time=start + timedelta(seconds=30),
        parts_involved=[(shirt, main_node)],
        resources_used=[(f.box,)],  # the transporter is left open
        main_resource=f.box,
        origin=f.warehouse,
        destination=f.workstation,
        resulting_quality=1.0,
    )


def _with_shirt_in_box(f):
    ledgers = Ledgers.from_state_model(f.state_model)
    ledgers.material.move(f.shirts[0], f.box)
    return ledgers


def test_open_transporter_of_the_box_is_dispatched_demand(box_carrier_factory):
    f = box_carrier_factory
    demand = read_plan(_move_box(f)).dispatched_resources
    assert [(d.entity_type, d.main) for d in demand] == [(f.agv.entity_type, False)]


def test_fully_named_resource_group_has_no_dispatched_resource(agv_carrier_factory):
    f = agv_carrier_factory
    process = f.processes["move_p"]
    plan = pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        process,
        executed_start_time=START,
        executed_end_time=START + timedelta(seconds=30),
        parts_involved=[],
        resources_used=[(f.agv,)],
        main_resource=f.agv,
        origin=f.warehouse,
        destination=f.workstation,
    )
    assert read_plan(plan).dispatched_resources == ()


def test_free_transporter_is_assigned_at_start(box_carrier_factory):
    f = box_carrier_factory
    ledgers = _with_shirt_in_box(f)
    engine = SimulationExecution(ledgers, time=CLOCK)
    plan = _move_box(f)
    engine.execute_process_execution(plan)
    engine.run_until(0)
    assert (engine.state_of(plan), ledgers.resources.is_free(f.agv)) == (
        ExecutionState.RUNNING,
        False,
    )


def test_move_waits_while_the_transporter_is_busy(box_carrier_factory):
    f = box_carrier_factory
    ledgers = _with_shirt_in_box(f)
    ledgers.resources.occupy(f.agv, "other process execution")
    engine = SimulationExecution(ledgers, time=CLOCK)
    plan = _move_box(f)
    engine.execute_process_execution(plan)
    engine.run_until(0)
    assert engine.blocking_reason(plan).value == "resource_occupied"


def test_actual_names_the_assigned_transporter(box_carrier_factory):
    f = box_carrier_factory
    ledgers = _with_shirt_in_box(f)
    f.warehouse.remove_entity(f.shirts[0])
    f.box.add_entity(f.shirts[0])
    finished = []

    class _Feedback:
        def on_started(self, *_):
            pass

        def on_finished(self, plan, actual, tick):
            finished.append(actual)

        def on_failed(self, *_):
            pass

        def on_deadlock(self, *_):
            pass

    engine = SimulationExecution(
        ledgers,
        time=CLOCK,
        feedback=_Feedback(),
        completion=ActualCompletion(CLOCK, ledgers.material),
    )
    engine.execute_process_execution(_move_box(f))
    engine.run_until(1000)
    assert f.agv in finished[0].get_resources()


def test_move_starts_when_the_transporter_is_released_by_a_named_use(
    box_carrier_factory,
):
    from ofact.env.simulation.v2.tests.conftest import _process_with_group

    f = box_carrier_factory
    ledgers = _with_shirt_in_box(f)
    drive = _process_with_group(
        "drive_p", 20, [], [f.warehouse], [f.workstation], (f.agv.entity_type,)
    )
    drive_plan = pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        drive,
        executed_start_time=START,
        executed_end_time=START + timedelta(seconds=20),
        parts_involved=[],
        resources_used=[(f.agv,)],
        main_resource=f.agv,
        origin=f.warehouse,
        destination=f.workstation,
    )
    engine = SimulationExecution(ledgers, time=CLOCK)
    move_plan = _move_box(f)
    engine.execute_process_execution(drive_plan)
    engine.execute_process_execution(move_plan)
    engine.run_until(1000)

    assert engine.state_of(move_plan) is ExecutionState.DONE
