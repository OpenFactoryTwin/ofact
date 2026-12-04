# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that a handling starts only where the moving resource is (T-0312).

Uses the real ``agv_carrier_factory``: the AGV waits at the printer (10, 0), the
warehouse is at (0, 0). Loading the AGV at the warehouse needs the access drive
first; without it the run stops instead of loading the AGV at another place.

Example:
    pytest -q ofact/env/simulation/v2/tests/test_handling_place.py
"""

from datetime import datetime, timedelta

import pytest

import ofact.twin.state_model.processes as pr
from ofact.env.simulation.v2.completion import ActualCompletion
from ofact.env.simulation.v2.engine import HandlingPlaceError, SimulationExecution
from ofact.env.simulation.v2.events import ExecutionState
from ofact.env.simulation.v2.ledgers import Ledgers
from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock

START = datetime(2025, 7, 4, 7, 0)
CLOCK = SimulationClock(START)


def _plan(f, name, start_s, seconds, origin, destination, parts=True):
    process = f.processes[name]
    nodes = process.transformation_controller.get_root_nodes()
    start = START + timedelta(seconds=start_s)
    return pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        process,
        executed_start_time=start,
        executed_end_time=start + timedelta(seconds=seconds),
        parts_involved=[(f.shirts[0], nodes[0])] if parts else [],
        resources_used=[(f.agv,)],
        main_resource=f.agv,
        origin=origin,
        destination=destination,
        resulting_quality=1.0,
    )


def _engine(f):
    ledgers = Ledgers.from_state_model(f.state_model)
    return SimulationExecution(
        ledgers, time=CLOCK, completion=ActualCompletion(CLOCK, ledgers.material)
    )


def test_loading_where_the_agv_is_not_stops_the_run(agv_carrier_factory):
    f = agv_carrier_factory
    engine = _engine(f)
    engine.execute_process_execution(_plan(f, "loading_p", 0, 10, f.warehouse, f.agv))

    with pytest.raises(HandlingPlaceError, match="approach drive is missing"):
        engine.run_until(CLOCK.to_ticks(timedelta(seconds=60)))


def test_loading_after_the_access_drive_runs(agv_carrier_factory):
    f = agv_carrier_factory
    engine = _engine(f)
    access = _plan(f, "access_p", 0, 200, f.workstation, f.warehouse, parts=False)
    loading = _plan(f, "loading_p", 200, 10, f.warehouse, f.agv)
    for plan in (access, loading):
        engine.execute_process_execution(plan)

    engine.run_until(CLOCK.to_ticks(timedelta(seconds=300)))

    assert engine.state_of(loading) is ExecutionState.DONE


def test_unloading_at_another_station_than_the_last_drive_stops_the_run(
    agv_carrier_factory,
):
    f = agv_carrier_factory
    engine = _engine(f)
    access = _plan(f, "access_p", 0, 200, f.workstation, f.warehouse, parts=False)
    loading = _plan(f, "loading_p", 200, 10, f.warehouse, f.agv)
    # the AGV is at the warehouse; unloading at the printer lacks the drive there
    unloading = _plan(f, "unloading_p", 210, 10, f.agv, f.workstation)
    for plan in (access, loading, unloading):
        engine.execute_process_execution(plan)

    with pytest.raises(HandlingPlaceError, match="agv is at warehouse"):
        engine.run_until(CLOCK.to_ticks(timedelta(seconds=300)))
