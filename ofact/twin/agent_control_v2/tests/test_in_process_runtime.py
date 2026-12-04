# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the integration test of the OPA release cycle on the in-process runtime (T-0093).

A real ``OrderPoolAgent`` releases one order: trigger -> gates -> Order Agent creation
(``SpadeOrderAgentFactory``) -> release CFP -> acceptance -> pool exit. Time comes from
the ``SimulationClock``, discovery from the ``InProcessDirectory``; no XMPP server, no
REST service (ADR 0019).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_in_process_runtime.py
"""

import asyncio
import time
from datetime import datetime

import pytest

import ofact.twin.agent_control_v2.agents.basic as basic
from ofact.twin.agent_control_v2.agents.order_pool import OrderPoolAgent
from ofact.twin.agent_control_v2.config.release_config import (
    ExecutionConfig,
    ImmediateConfig,
    InitConfig,
    PriorityConfig,
    ReleaseConfig,
    TerminationConfig,
    TriggerConfig,
)
from ofact.twin.agent_control_v2.services.work_order_resolver import (
    WorkOrderResolver,
)
from ofact.twin.agent_control_v2.utils.contact_provider import InProcessDirectory
from ofact.twin.agent_control_v2.utils.order_agent_factory import (
    SpadeOrderAgentFactory,
)
from ofact.twin.agent_control_v2.utils.simulation_clock import (
    END_OF_SIMULATION as END,
    SimulationClock,
)
from ofact.twin.state_model.sales import Order

START = datetime(2025, 7, 4, 7, 0)
ORDER_ID = 9301


class _StateModel:
    """Stand-in for ``StateModel``: the two order queries the release cycle uses."""

    def __init__(self, orders):
        self._orders = orders

    def get_orders(self):
        return self._orders

    def get_feature_process_mapper(self):
        return {}

    def get_orders_in_progress(self):
        return [
            order
            for order in self._orders
            if order.release_date_actual is not None
            and order.delivery_date_actual is None
        ]


def _release_config() -> ReleaseConfig:
    return ReleaseConfig(
        trigger=TriggerConfig(),
        criterion=ImmediateConfig(),
        priority=PriorityConfig(),
        execution=ExecutionConfig(),
        termination=TerminationConfig(max_released_orders=1),
        init=InitConfig(),
    )


class _Run:
    """Result of one in-process release run."""

    def __init__(self, clock, order, factory, opa, elapsed):
        self.clock = clock
        self.order = order
        self.factory = factory
        self.opa = opa
        self.elapsed = elapsed


@pytest.fixture(scope="module")
def released_run():
    """Run one release cycle in-process until the clock ends the simulation."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(basic, "TIME_PROVIDER_KIND", "in-process")
        patch.setattr(basic, "CONTACT_PROVIDER_KIND", "in-process")
        clock = SimulationClock(START)
        clock.activate()
        InProcessDirectory().activate()
        order = Order(identification=ORDER_ID, features_requested=[])
        state_model = _StateModel([order])
        WorkOrderResolver(state_model).activate()
        factory = SpadeOrderAgentFactory()
        opa = OrderPoolAgent(
            "opa_t0093",
            state_model=state_model,
            release_config=_release_config(),
            order_agent_factory=factory,
        )

        async def scenario():
            started = time.perf_counter()
            clock.register("observer")  # passive client: resumes only at the end
            simulation_end = clock.wait("observer")
            await opa.start()
            assert await asyncio.wait_for(simulation_end, timeout=5) == END
            elapsed = time.perf_counter() - started
            for agent in [opa, *factory._agents.values()]:
                await agent.stop()
            return elapsed

        try:
            yield _Run(clock, order, factory, opa, asyncio.run(scenario()))
        finally:
            SimulationClock.deactivate()
            InProcessDirectory.deactivate()
            WorkOrderResolver.deactivate()


def test_order_leaves_pool_with_release_anchor_at_clock_time(released_run):
    anchor = released_run.order.release_date_actual
    clock = released_run.clock
    assert anchor == clock.to_datetime(clock.to_tick(anchor))
    assert START < anchor <= clock.to_datetime(clock.current_tick)


def test_order_agent_is_created_and_released(released_run):
    agents = released_run.factory._agents
    context = released_run.opa.context
    # released once; the (empty) order completed, so its ledger entry is gone again
    assert (list(agents), context.released_orders_total, context.released) == (
        [ORDER_ID],
        1,
        {},
    )


def test_release_counts_towards_termination_bound(released_run):
    assert released_run.opa.context.released_orders_total == 1


def test_order_agent_completes_order_and_pool_drops_it(released_run):
    order_agent = released_run.factory._agents[ORDER_ID]
    assert order_agent.completed is True
    assert released_run.order not in released_run.opa.context.order_queue


def test_run_finishes_well_below_one_second(released_run):
    assert released_run.elapsed < 1.0
