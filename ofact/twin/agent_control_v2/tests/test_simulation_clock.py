# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the SimulationClock and the InProcessTimeProvider (T-0091).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_simulation_clock.py
"""

import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from ofact.twin.agent_control_v2.utils.simulation_clock import (
    END_OF_SIMULATION,
    SimulationClock,
)
from ofact.twin.agent_control_v2.utils.time_provider import (
    InProcessTimeProvider,
    TickRequest,
    TimeProvider,
)

START = datetime(2025, 7, 4, 7, 0)


def _clock(*clients: str, tick_duration: timedelta = timedelta(seconds=1)):
    clock = SimulationClock(START, tick_duration=tick_duration)
    for client in clients:
        clock.register(client)
    return clock


def _run(coro):
    return asyncio.run(coro)


class _Source:
    """External event source with fixed event ticks; wakes a client per event."""

    def __init__(self, clock, event_ticks, client=None):
        self.clock = clock
        self.events = sorted(event_ticks)
        self.client = client
        self.processed = []

    def next_event_tick(self):
        return self.events[0] if self.events else None

    def run_until(self, tick):
        while self.events and self.events[0] <= tick:
            self.processed.append(self.events.pop(0))
            if self.client:
                self.clock.wake(self.client)


@pytest.fixture(autouse=True)
def _no_active_clock():
    yield
    SimulationClock.deactivate()


# ---------- advancing ----------


def test_time_advances_to_earliest_wake_tick_when_all_wait():
    async def scenario():
        clock = _clock("a", "b")
        fa = clock.wait("a", wake_tick=7)
        fb = clock.wait("b", wake_tick=3)
        assert await fb == 3
        assert not fa.done()
        return clock.current_tick

    assert _run(scenario()) == 3


def test_a_deadline_alone_keeps_no_simulation_alive():
    async def agent(clock):
        await clock.wait("agent", wake_tick=4)
        await clock.wait("agent")  # work done: passive until woken

    async def scenario():
        clock = _clock("observer", "agent")
        observer = clock.wait("observer", wake_tick=100, deadline=True)
        task = asyncio.ensure_future(agent(clock))
        result = await observer, clock.current_tick
        await task
        return result

    # the agent's tick 4 runs; afterwards only the deadline is left
    assert _run(scenario()) == (END_OF_SIMULATION, 4)


def test_a_deadline_ends_the_wait_before_later_work():
    async def scenario():
        clock = _clock("observer", "agent")
        observer = clock.wait("observer", wake_tick=10, deadline=True)
        clock.wait("agent", wake_tick=50)
        return await observer

    assert _run(scenario()) == 10


def test_time_does_not_advance_while_a_client_runs():
    async def scenario():
        clock = _clock("a", "b")
        fa = clock.wait("a", wake_tick=5)
        await asyncio.sleep(0)
        return fa.done(), clock.current_tick

    assert _run(scenario()) == (False, 0)


def test_wake_targets_resume_target_without_advancing():
    async def scenario():
        clock = _clock("a", "b")
        fa = clock.wait("a", wake_tick=10)
        fb = clock.wait("b", wake_tick=END_OF_SIMULATION, wake_targets=["a"])
        tick = await fa
        return tick, fb.done()

    assert _run(scenario()) == (0, False)


def test_wake_before_wait_resumes_at_next_wait():
    async def scenario():
        clock = _clock("a")
        clock.wake("a")
        return await clock.wait("a", wake_tick=50)

    assert _run(scenario()) == 0


def test_simulation_ends_when_all_clients_are_passive():
    async def scenario():
        clock = _clock("a", "b")
        fa = clock.wait("a")
        fb = clock.wait("b")
        return await fa, await fb

    assert _run(scenario()) == (END_OF_SIMULATION, END_OF_SIMULATION)


def test_wait_after_end_returns_end_of_simulation():
    async def scenario():
        clock = _clock("a")
        await clock.wait("a")
        return await clock.wait("a", wake_tick=3)

    assert _run(scenario()) == END_OF_SIMULATION


def test_deregistered_client_no_longer_blocks_advancing():
    async def scenario():
        clock = _clock("a", "b")
        fa = clock.wait("a", wake_tick=4)
        clock.deregister("b")
        return await fa

    assert _run(scenario()) == 4


def test_clients_resume_in_deterministic_order():
    async def scenario():
        clock = _clock("c", "a", "b")
        order = []

        async def client(name):
            await clock.wait(name, wake_tick=2)
            order.append(name)

        await asyncio.gather(client("c"), client("b"), client("a"))
        return order

    assert _run(scenario()) == ["a", "b", "c"]


def test_unregistered_client_cannot_wait():
    async def scenario():
        _clock("a").wait("x", wake_tick=1)

    with pytest.raises(KeyError):
        _run(scenario())


# ---------- external event sources ----------


def test_external_event_tick_is_visited_and_wakes_client():
    async def scenario():
        clock = _clock("a")
        source = _Source(clock, [6], client="a")
        clock.add_event_source(source)
        tick = await clock.wait("a", wake_tick=20)
        return tick, source.processed

    assert _run(scenario()) == (6, [6])


def test_external_events_without_woken_client_do_not_resume_clients():
    async def scenario():
        clock = _clock("a")
        source = _Source(clock, [2, 4])
        clock.add_event_source(source)
        tick = await clock.wait("a", wake_tick=9)
        return tick, source.processed

    assert _run(scenario()) == (9, [2, 4])


def test_source_that_keeps_consumed_events_raises():
    class _Stuck:
        def next_event_tick(self):
            return 1

        def run_until(self, tick):
            pass

    async def scenario():
        clock = _clock("a")
        clock.add_event_source(_Stuck())
        # the error reaches the waiting client through its future (T-0209)
        await asyncio.wait_for(clock.wait("a", wake_tick=5), timeout=2)

    with pytest.raises(RuntimeError, match="left events"):
        _run(scenario())


# ---------- tick resolution ----------


@pytest.mark.parametrize(
    "tick_duration, tick, expected",
    [
        (timedelta(milliseconds=1), 1500, START + timedelta(seconds=1.5)),
        (timedelta(seconds=1), 90, START + timedelta(minutes=1, seconds=30)),
        (timedelta(minutes=1), 90, START + timedelta(hours=1, minutes=30)),
    ],
)
def test_tick_maps_to_datetime_with_configured_resolution(
    tick_duration, tick, expected
):
    assert _clock(tick_duration=tick_duration).to_datetime(tick) == expected


def test_datetime_maps_to_first_tick_at_or_after():
    clock = _clock(tick_duration=timedelta(minutes=1))
    assert clock.to_tick(START + timedelta(minutes=2, seconds=1)) == 3


def test_duration_rounds_up_to_whole_ticks():
    clock = _clock(tick_duration=timedelta(minutes=1))
    assert clock.to_ticks(timedelta(minutes=2, seconds=1)) == 3


def test_zero_duration_stays_zero_ticks():
    assert _clock(tick_duration=timedelta(minutes=1)).to_ticks(timedelta(0)) == 0


def test_positive_duration_is_at_least_one_tick():
    clock = _clock(tick_duration=timedelta(minutes=1))
    assert clock.to_ticks(timedelta(milliseconds=5)) == 1


def test_non_positive_tick_duration_is_rejected():
    with pytest.raises(ValueError):
        SimulationClock(START, tick_duration=timedelta(0))


# ---------- InProcessTimeProvider ----------


def _agent(name: str):
    return SimpleNamespace(name=name, jid=f"{name}@host", behaviours=[object()])


def test_provider_resumes_at_clock_tick():
    async def scenario():
        clock = _clock(tick_duration=timedelta(minutes=1))
        provider = InProcessTimeProvider(_agent("ra"), clock=clock)
        tick = await provider.await_tick(TickRequest("ra", wake_self_at_tick=4))
        return tick, provider.current_tick, provider.get_datetime()

    assert _run(scenario()) == (4, 4, START + timedelta(minutes=4))


def test_provider_wakes_target_given_by_name():
    async def scenario():
        clock = _clock()
        ra = InProcessTimeProvider(_agent("ra"), clock=clock)
        oa = InProcessTimeProvider(_agent("oa"), clock=clock)
        f_ra = ra.await_tick(TickRequest("ra", wake_self_at_tick=30))
        oa.await_tick(TickRequest("oa", wake_targets_immediately=["ra"]))
        return await f_ra

    assert _run(scenario()) == 0


def test_provider_wake_now_resumes_own_agent():
    async def scenario():
        clock = _clock()
        provider = InProcessTimeProvider(_agent("ra"), clock=clock)
        provider.wake_now()
        return await provider.await_tick(TickRequest("ra", wake_self_at_tick=30))

    assert _run(scenario()) == 0


def test_provider_on_end_deregisters_from_clock():
    async def scenario():
        clock = _clock()
        ra = InProcessTimeProvider(_agent("ra"), clock=clock)
        oa = InProcessTimeProvider(_agent("oa"), clock=clock)
        f_ra = ra.await_tick(TickRequest("ra", wake_self_at_tick=8))
        await oa.on_end()
        return await f_ra

    assert _run(scenario()) == 8


def test_factory_creates_provider_on_active_clock():
    clock = _clock(tick_duration=timedelta(milliseconds=1))
    clock.activate()
    provider = TimeProvider.create_time_provider("in-process", _agent("ra"))
    assert provider.clock is clock and provider.tick_duration == clock.tick_duration


def test_factory_without_active_clock_fails():
    with pytest.raises(RuntimeError):
        TimeProvider.create_time_provider("in-process", _agent("ra"))
