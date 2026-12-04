# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the actual-PE completion and the plan reader (T-0098).

It uses real ``ProcessExecution`` objects of the ``mini_factory`` processes.

Example:
    pytest -q ofact/env/simulation/v2/tests/test_completion.py
"""

from datetime import datetime, timedelta

import pytest

import ofact.twin.state_model.processes as pr
from ofact.env.simulation.v2.completion import ActualCompletion
from ofact.env.simulation.v2.engine import SimulationExecution
from ofact.env.simulation.v2.events import ExecutionState, read_plan
from ofact.env.simulation.v2.ledgers import Ledgers, owner_of
from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock

START = datetime(2025, 7, 4, 7, 0)
CLOCK = SimulationClock(START)  # 1 tick = 1 s


def _plan(process, shirt, resource, origin, destination, start_s, seconds):
    main_node = process.transformation_controller.get_root_nodes()[0]
    start = START + timedelta(seconds=start_s)
    return pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        process,
        executed_start_time=start,
        executed_end_time=start + timedelta(seconds=seconds),
        parts_involved=[(shirt, main_node)],
        resources_used=[(resource,)],
        main_resource=resource,
        origin=origin,
        destination=destination,
    )


def _transport(f, start_s=0):
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    return _plan(
        f.transport_process, shirt, f.agv, f.warehouse, f.workstation, start_s, 30
    )


def _printing(f, start_s=30):
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    return _plan(
        f.print_process, shirt, f.workstation, f.workstation, f.workstation, start_s, 60
    )


@pytest.fixture
def ledgers(mini_factory):
    return Ledgers.from_state_model(mini_factory.state_model)


# ---------- read_plan ----------


def test_read_plan_of_transport(mini_factory):
    f = mini_factory
    view = read_plan(_transport(f))
    assert (
        view.exclusive_resources,
        [(p.part.name, p.created, p.exists_after) for p in view.parts],
        view.origin,
        view.destination,
        view.dispatched,
    ) == ((f.agv,), [("shirt_0", False, True)], f.warehouse, f.workstation, ())


def test_read_plan_derives_open_ink_as_dispatched_demand(mini_factory):
    f = mini_factory
    demand = read_plan(_printing(f)).dispatched
    assert [(d.entity_type, d.node, d.location) for d in demand] == [
        (f.ink, f.print_ink_node, f.workstation)
    ]


def test_transport_between_stations_apart_lets_its_parts_ride_along(mini_factory):
    f = mini_factory
    f.workstation.position = (10, 0)  # no base area intersection with the warehouse
    view = read_plan(_transport(f))
    assert (view.is_transport, view.moves_parts) == (True, False)


def test_move_between_intersecting_stations_is_a_transfer(mini_factory):
    view = read_plan(_transport(mini_factory))  # no positions: intersection assumed
    assert (view.is_transport, view.moves_parts) == (False, True)


def test_transport_starts_while_its_part_is_on_the_carrier(mini_factory):
    f = mini_factory
    f.workstation.position = (10, 0)
    ledgers = Ledgers.from_state_model(f.state_model)
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    ledgers.material.move(shirt, f.agv)  # picked up before
    engine = SimulationExecution(ledgers, time=CLOCK)
    transport = _transport(f)
    engine.execute_process_execution(transport)
    engine.run_until(0)
    assert (engine.state_of(transport), ledgers.material.location(shirt)) == (
        ExecutionState.RUNNING,
        f.agv,
    )


# ---------- ActualCompletion ----------


def test_actual_is_linked_to_plan_with_exact_tick_times(mini_factory, ledgers):
    plan = _transport(mini_factory)
    actual = ActualCompletion(CLOCK, ledgers.material)(plan, 5, 35)
    assert (
        actual.get_plan_process_execution() is plan,
        actual.executed_start_time,
        actual.executed_end_time,
    ) == (True, START + timedelta(seconds=5), START + timedelta(seconds=35))


def test_actual_moves_the_part_in_the_state_model_and_the_ledger(mini_factory, ledgers):
    f = mini_factory
    plan = _transport(f)
    shirt = plan.get_parts()[0]
    ActualCompletion(CLOCK, ledgers.material)(plan, 0, 30)
    assert (owner_of(shirt.situated_in), ledgers.material.location(shirt)) == (
        f.workstation,
        f.workstation,
    )


def test_sink_receives_the_actual_once(mini_factory, ledgers):
    received = []
    plan = _transport(mini_factory)
    actual = ActualCompletion(CLOCK, ledgers.material, sink=received.append)(
        plan, 0, 30
    )
    assert received == [actual]


def test_dispatched_ink_is_written_into_the_plan_and_consumed(mini_factory, ledgers):
    f = mini_factory
    ActualCompletion(CLOCK, ledgers.material)(_transport(f), 0, 30)
    printing = _printing(f)
    ink = sorted(f.inks, key=lambda i: i.identification)[0]
    ActualCompletion(CLOCK, ledgers.material)(
        printing, 30, 90, dispatched_parts=[(ink, f.print_ink_node)]
    )
    assert (
        ink in printing.get_parts(),
        ink.part_of is printing.get_parts()[0],
        ledgers.material.location(ink),
    ) == (True, True, None)


# ---------- engine with real plan-PEs ----------


class _Finished:
    def __init__(self):
        self.actuals = []

    def on_started(self, process_execution, tick):
        pass

    def on_finished(self, process_execution, actual, tick):
        self.actuals.append((process_execution, actual, tick))

    def on_failed(self, process_execution, reason, tick):
        pass

    def on_deadlock(self, report, tick):
        pass


def test_engine_executes_transport_and_printing_with_dispatched_ink(mini_factory):
    f = mini_factory
    ledgers = Ledgers.from_state_model(f.state_model)
    feedback = _Finished()
    engine = SimulationExecution(
        ledgers,
        time=CLOCK,
        feedback=feedback,
        completion=ActualCompletion(CLOCK, ledgers.material),
    )
    transport, printing = _transport(f), _printing(f)
    engine.execute_process_execution(transport)
    engine.execute_process_execution(printing)
    engine.run_until(200)
    assert (
        [(p.process.name, a is not None, t) for p, a, t in feedback.actuals],
        ledgers.material.free_count(f.ink, f.workstation),
        ledgers.storage.free_slots(f.workstation, f.ink),
    ) == ([("transport_p", True, 30), ("print_p", True, 90)], 1, 4)


def test_without_completion_dispatched_ink_counts_as_consumed(mini_factory):
    f = mini_factory
    ledgers = Ledgers.from_state_model(f.state_model)
    engine = SimulationExecution(ledgers, time=CLOCK)
    engine.execute_process_execution(_transport(f))
    engine.execute_process_execution(_printing(f))
    engine.run_until(200)
    assert (
        ledgers.material.free_count(f.ink, f.workstation),
        ledgers.storage.free_slots(f.workstation, f.ink),
    ) == (1, 4)


# ---------- part on the carrier (ADR 0022, E-017 T-0119) ----------


def _on_carrier_process(f, carrier_type):
    """Printing with a carrier as support: main entity t-shirt + SUPPORT node of the carrier."""
    import ofact.twin.state_model.process_models as pm

    etn = pm.EntityTransformationNode
    main_in = etn(
        f.t_shirt, 1, etn.TransformationTypes.MAIN_ENTITY, etn.IoBehaviours.EXIST
    )
    support = etn(
        carrier_type, 1, etn.TransformationTypes.SUPPORT, etn.IoBehaviours.EXIST
    )
    main_out = etn(
        f.t_shirt,
        1,
        etn.TransformationTypes.MAIN_ENTITY,
        etn.IoBehaviours.EXIST,
        parents=[main_in, support],
    )
    main_in.children = [main_out]
    support.children = [main_out]
    station_type = f.workstation.entity_type
    return pr.Process(
        "print_on_carrier_p",
        lead_time_controller=pr.ProcessTimeController(
            pm.SimpleSingleValueDistributedProcessTimeModel(60)
        ),
        transition_controller=pr.TransitionController(
            pm.TransitionModel([f.workstation], [f.workstation])
        ),
        quality_controller=pr.QualityController(
            pm.SimpleBernoulliDistributedQualityModel()
        ),
        transformation_controller=pr.TransformationController(
            pm.TransformationModel([main_in, support])
        ),
        resource_controller=pr.ResourceController(
            pm.ResourceModel(
                [pm.ResourceGroup([station_type, carrier_type], [station_type])]
            )
        ),
        external_identifications={"static_model": ["_print_on_carrier_p"]},
    )


def _printing_on(f, carrier, carrier_type):
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    process = _on_carrier_process(f, carrier_type)
    main_node = process.transformation_controller.get_root_nodes()[0]
    return pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        process,
        executed_start_time=START,
        executed_end_time=START + timedelta(seconds=60),
        parts_involved=[(shirt, main_node)],
        resources_used=[(f.workstation,), (carrier,)],
        main_resource=f.workstation,
        origin=f.workstation,
        destination=f.workstation,
    ), shirt


def _box(f):
    import ofact.twin.state_model.entities as ent

    box_type = ent.EntityType("box")
    box_storage = ent.Storage(
        "box_storage", f.t_shirt, capacity=1, allowed_entity_type=f.t_shirt
    )
    return ent.PassiveMovingResource(
        "box", box_type, storage_places={f.t_shirt: [box_storage]}
    ), box_type


def test_read_plan_finds_the_agv_as_carrier(mini_factory):
    f = mini_factory
    plan, _ = _printing_on(f, f.agv, f.agv.entity_type)
    assert read_plan(plan).carrier is f.agv


def test_process_without_support_node_has_no_carrier(mini_factory):
    assert read_plan(_printing(mini_factory)).carrier is None


def _starts_with_part_on(f, carrier, carrier_type):
    plan, shirt = _printing_on(f, carrier, carrier_type)
    ledgers = Ledgers.from_state_model(f.state_model)
    ledgers.material.move(shirt, carrier)  # loaded before
    engine = SimulationExecution(ledgers, time=CLOCK)
    engine.execute_process_execution(plan)
    engine.run_until(0)
    return engine.state_of(plan)


def test_printing_on_the_agv_starts_while_the_shirt_is_on_it(mini_factory):
    f = mini_factory
    assert _starts_with_part_on(f, f.agv, f.agv.entity_type) is (ExecutionState.RUNNING)


def test_printing_in_a_box_starts_while_the_shirt_is_in_it(mini_factory):
    f = mini_factory
    box, box_type = _box(f)
    assert read_plan(_printing_on(f, box, box_type)[0]).carrier is box
    assert _starts_with_part_on(f, box, box_type) is ExecutionState.RUNNING


def test_printing_on_the_agv_waits_while_the_shirt_is_elsewhere(mini_factory):
    f = mini_factory
    plan, _ = _printing_on(f, f.agv, f.agv.entity_type)
    later, _ = _printing_on(f, f.agv, f.agv.entity_type)
    later.executed_start_time = START + timedelta(seconds=100)
    later.executed_end_time = START + timedelta(seconds=160)
    engine = SimulationExecution(Ledgers.from_state_model(f.state_model), time=CLOCK)
    engine.execute_process_execution(plan)
    # a later plan keeps the engine out of a deadlock, in which an unresolvable
    # block fails at once (E-025 F22b) — here the blocking reason itself is tested
    engine.execute_process_execution(later)
    engine.run_until(0)
    assert engine.blocking_reason(plan).value == "part_not_at_origin"


def test_box_in_transport_rides_on_the_agv_with_the_shirt_in_it(mini_factory):
    f = mini_factory
    f.workstation.position = (10, 0)  # a real transport (no intersection)
    box, _ = _box(f)
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    ledgers = Ledgers.from_state_model(f.state_model)
    ledgers.material.move(shirt, box)
    ledgers.material.move(box, f.agv)
    main_node = f.transport_process.transformation_controller.get_root_nodes()[0]
    transport = pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        f.transport_process,
        executed_start_time=START,
        executed_end_time=START + timedelta(seconds=30),
        parts_involved=[(box, main_node)],
        resources_used=[(f.agv,)],
        main_resource=f.agv,
        origin=f.warehouse,
        destination=f.workstation,
    )
    engine = SimulationExecution(ledgers, time=CLOCK)
    engine.execute_process_execution(transport)
    engine.run_until(0)
    assert (
        engine.state_of(transport),
        ledgers.material.location(box),
        ledgers.material.location(shirt),
    ) == (ExecutionState.RUNNING, f.agv, box)


def test_destroyed_part_frees_its_storage_slot(mini_factory):
    import ofact.twin.state_model.process_models as pm

    f = mini_factory
    etn = pm.EntityTransformationNode
    destroyed = etn(
        f.t_shirt, 1, etn.TransformationTypes.MAIN_ENTITY, etn.IoBehaviours.DESTROYED
    )
    delivery = pr.Process(
        "delivery_p",
        lead_time_controller=pr.ProcessTimeController(
            pm.SimpleSingleValueDistributedProcessTimeModel(5)
        ),
        transition_controller=pr.TransitionController(
            pm.TransitionModel([f.warehouse], [])
        ),
        quality_controller=pr.QualityController(
            pm.SimpleBernoulliDistributedQualityModel()
        ),
        transformation_controller=pr.TransformationController(
            pm.TransformationModel([destroyed])
        ),
        resource_controller=pr.ResourceController(
            pm.ResourceModel(
                [pm.ResourceGroup([f.warehouse.entity_type], [f.warehouse.entity_type])]
            )
        ),
    )
    shirt = sorted(f.shirts, key=lambda s: s.identification)[0]
    plan = pr.ProcessExecution(
        pr.ProcessExecution.EventTypes.PLAN,
        delivery,
        executed_start_time=START,
        executed_end_time=START + timedelta(seconds=5),
        parts_involved=[(shirt, destroyed)],
        resources_used=[(f.warehouse,)],
        main_resource=f.warehouse,
        origin=f.warehouse,
        destination=None,
    )
    ledgers = Ledgers.from_state_model(f.state_model)
    before = ledgers.storage.free_slots(f.warehouse, f.t_shirt)
    engine = SimulationExecution(ledgers, time=CLOCK)
    engine.execute_process_execution(plan)
    engine.run_until(0)
    assert ledgers.storage.free_slots(f.warehouse, f.t_shirt) == before + 1
