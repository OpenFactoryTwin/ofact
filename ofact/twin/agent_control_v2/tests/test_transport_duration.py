# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the distance-based transport durations (T-0128).

The process time of a transport is per distance unit; each chain step is
planned with the distance between its origin and destination, a pick up
includes the approach of the carrier, and the carrier's location is carried
along the chain. Uses the real ``mini_factory`` (warehouse at (0, 0), printer
at (10, 0); pick up 10 s, transport 30 s, drop off 10 s per distance unit; one
tick = 1 s).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_transport_duration.py
"""

from datetime import timedelta
from itertools import count
from uuid import uuid4

from ofact.twin.agent_control_v2.agents.resource import ResourceAgent
from ofact.twin.agent_control_v2.behaviours.resource import ResourceCFPResponder
from ofact.twin.agent_control_v2.services.execution_planning import (
    with_step_durations,
)
from ofact.twin.agent_control_v2.services.process_organisation import (
    step_duration_ticks,
)
from ofact.twin.agent_control_v2.utils.messaging_models import ProcessExecutionCFP
from ofact.twin.agent_control_v2.utils.transport_chain import derive_transport_chain

SECOND = timedelta(seconds=1)
_ids = count()


def _placed(f, agv_at=(3, 4)):
    f.warehouse.position = (0, 0)
    f.workstation.position = (10, 0)
    f.agv.position = agv_at
    return f


def _agent(f):
    return ResourceAgent(
        f"agv_agent_t0128_{next(_ids)}",
        resources=[f.agv],
        processes=f.state_model.get_all_processes(),
        state_model=f.state_model,
    )


def _capability(agent, name):
    return agent.process_capabilities[name]


def _chain(f, agent, carrier_location=None):
    chain = derive_transport_chain(
        agent.process_capabilities.values(),
        _capability(agent, "transport_p"),
        f.warehouse,
        f.workstation,
        [f.agv],
    )
    return with_step_durations(
        chain, f.warehouse, f.workstation, f.agv, carrier_location, SECOND
    )


def test_transport_step_is_multiplied_by_the_distance(mini_factory):
    f = _placed(mini_factory)
    ticks = step_duration_ticks(
        _capability(_agent(f), "transport_p"), f.warehouse, f.workstation, SECOND
    )
    assert ticks == 300  # 30 s per unit x 10 units


def test_pick_up_includes_the_approach_of_the_carrier(mini_factory):
    f = _placed(mini_factory, agv_at=(3, 4))
    ticks = step_duration_ticks(
        _capability(_agent(f), "pick_up_at_warehouse_p"), f.warehouse, f.agv, SECOND
    )
    assert ticks == 50  # 10 s per unit x 5 units from (3, 4) to (0, 0)


def test_unknown_positions_keep_one_distance_unit(mini_factory):
    agent = _agent(mini_factory)
    capability = _capability(agent, "transport_p")
    ticks = step_duration_ticks(capability, None, None, SECOND)
    assert ticks == capability.duration_ticks


def test_chain_steps_follow_the_carrier_location(mini_factory):
    f = _placed(mini_factory, agv_at=(3, 4))
    # pick up: approach 5 units; transport: 10 units; drop off: carrier at the printer
    assert _chain(f, _agent(f)).step_ticks == (50, 300, 10)


def test_planned_carrier_location_replaces_its_current_position(mini_factory):
    f = _placed(mini_factory, agv_at=(3, 4))
    chain = _chain(f, _agent(f), carrier_location=f.warehouse)
    assert chain.step_ticks[0] == 10  # already at the warehouse: one unit


def test_chain_duration_is_the_sum_of_the_steps(mini_factory):
    f = _placed(mini_factory, agv_at=(3, 4))
    assert _chain(f, _agent(f)).duration_ticks == 360


def test_offered_window_covers_the_distance(mini_factory):
    f = _placed(mini_factory, agv_at=(3, 4))
    agent = _agent(f)
    cfp = ProcessExecutionCFP(
        subject="transport_p",
        cfp_id=uuid4(),
        sender_id="order_agent@localhost",
        deadline_tick=10,
        preferred_tick_window=(5, 5000),
        main_part_id=sorted(f.shirts, key=lambda s: s.identification)[0].identification,
        origin_id=f.warehouse.identification,
        destination_id=f.workstation.identification,
    )
    agent.negotiation_progress.add_record(cfp, is_initiator=False)
    responder = ResourceCFPResponder()
    responder.agent = agent
    responder.eval_cfp_fn(cfp)
    window = agent.offer_windows[str(cfp.cfp_id)]
    assert window.duration == 360
