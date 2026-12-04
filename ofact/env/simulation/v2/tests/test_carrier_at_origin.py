# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that a step on a carrier starts only at the carrier's station (F29).

Uses the real ``agv_carrier_factory``: the AGV drives to the warehouse, the shirt is
loaded onto it; printing at the printer needs a move to the printer first; without it,
the step fails (deadlock rule) instead of letting the shirt jump there.

Example:
    pytest -q ofact/env/simulation/v2/tests/test_carrier_at_origin.py
"""

from datetime import datetime, timedelta

import ofact.twin.state_model.processes as pr
from ofact.env.simulation.v2.claim import BlockingReason
from ofact.env.simulation.v2.completion import ActualCompletion
from ofact.env.simulation.v2.engine import SimulationExecution
from ofact.env.simulation.v2.events import ExecutionState
from ofact.env.simulation.v2.ledgers import Ledgers
from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock

START = datetime(2025, 7, 4, 7, 0)
CLOCK = SimulationClock(START)


def _plan(f, name, start_s, seconds, origin, destination, parts=True):
    process = f.processes[name]
    nodes = process.transformation_controller.get_root_nodes()
    start = START + timedelta(seconds=start_s)
    main = f.workstation if name == "print_on_agv_p" else f.agv
    resources = (f.workstation, f.agv) if main is f.workstation else (f.agv,)
    return pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        process,
        executed_start_time=start,
        executed_end_time=start + timedelta(seconds=seconds),
        parts_involved=[(f.shirts[0], nodes[0])] if parts else [],
        resources_used=[(resource,) for resource in resources],
        main_resource=main,
        origin=origin,
        destination=destination,
        resulting_quality=1.0,
    )


class _Failures:
    def __init__(self):
        self.reasons = []

    def on_started(self, *_):
        pass

    def on_finished(self, *_):
        pass

    def on_failed(self, process_execution, reason, tick):
        self.reasons.append((process_execution.process.name, reason))

    def on_deadlock(self, *_):
        pass


def _engine(f, feedback=None):
    ledgers = Ledgers.from_state_model(f.state_model)
    return SimulationExecution(
        ledgers,
        time=CLOCK,
        feedback=feedback,
        completion=ActualCompletion(CLOCK, ledgers.material),
    )


def _to_warehouse_and_loaded(f, engine):
    plans = [
        _plan(f, "access_p", 0, 200, f.workstation, f.warehouse, parts=False),
        _plan(f, "loading_p", 200, 10, f.warehouse, f.agv),
    ]
    for plan in plans:
        engine.execute_process_execution(plan)
    return plans


def test_printing_fails_instead_of_the_shirt_jumping_to_the_printer(
    agv_carrier_factory,
):
    f = agv_carrier_factory
    failures = _Failures()
    engine = _engine(f, failures)
    _to_warehouse_and_loaded(f, engine)
    printing = _plan(f, "print_on_agv_p", 210, 60, f.workstation, f.workstation)
    engine.execute_process_execution(printing)
    engine.run_until(CLOCK.to_ticks(timedelta(seconds=230)))
    assert engine.state_of(printing) is ExecutionState.FAILED
    assert failures.reasons == [("print_on_agv_p", BlockingReason.PART_NOT_AT_ORIGIN)]


def test_printing_starts_after_the_carrier_moved_to_the_printer(agv_carrier_factory):
    f = agv_carrier_factory
    engine = _engine(f)
    _to_warehouse_and_loaded(f, engine)
    move = _plan(f, "move_p", 210, 300, f.warehouse, f.workstation)
    printing = _plan(f, "print_on_agv_p", 510, 60, f.workstation, f.workstation)
    for plan in (move, printing):
        engine.execute_process_execution(plan)
    engine.run_until(CLOCK.to_ticks(timedelta(seconds=1000)))
    assert engine.state_of(printing) is ExecutionState.DONE
