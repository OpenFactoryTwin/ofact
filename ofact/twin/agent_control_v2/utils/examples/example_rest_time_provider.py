"""
Example: Coordinated tick synchronization via TimeProvider.await_tick(), per behavior plan.

Each agent runs multiple behaviors, each with its own TickRequest list.
TimeProvider synchronizes tick advancement across all behaviors via await_tick().
"""

import asyncio
import aiohttp
from ofact.twin.agent_control_v2.utils.time_provider import TimeProvider, TickRequest
from ofact.twin.agent_control_v2.settings import (
    TIME_PROVIDER_KIND,
    TIME_PROVIDER_PORT,
    TIME_PROVIDER_URL,
)


class Behaviour:
    """
    Simulated behavior tied to a parent agent, executing its tick plan via agent.time_provider.
    """

    def __init__(self, agent: "MockAgent", name: str, plan: list[TickRequest]):
        self.agent = agent
        self.name = name
        self.plan = plan
        self.log: list[str] = []

    async def run(self):
        """
        Execute the TickRequest plan step-by-step via the agent's TimeProvider.
        """
        for step in self.plan:
            tick = await self.agent.time_provider.await_tick(step)
            self.log.append(
                f"{self.name}: scheduled wake at {step.wake_self_at_tick} "
                f"→ woke at t={tick} (triggers: {step.wake_targets_immediately})"
            )

    def print_log(self):
        """Print the log of this behavior."""
        for entry in self.log:
            print("\t" + entry)


class MockAgent:
    """
    Agent container for multiple behaviors and a shared TimeProvider instance.
    """

    def __init__(self, name: str, behavior_plans: list[list[TickRequest]]):
        self.name = name
        self.jid = name
        self.time_provider = TimeProvider.create_time_provider(
            kind=TIME_PROVIDER_KIND, agent=self
        )
        self.behaviours: list[Behaviour] = [
            Behaviour(agent=self, name=f"{self.name}#b{i}", plan=plan)
            for i, plan in enumerate(behavior_plans)
        ]

    async def run(self):
        """
        Run all behaviors concurrently using coordinated tick progression.
        """
        await asyncio.gather(*(b.run() for b in self.behaviours))
        await self.time_provider.on_end()

    def print_log(self):
        """Print logs of all behaviors."""
        for b in self.behaviours:
            print(f"+behaviour {b.name}")
            b.print_log()


async def sim_control():
    """
    Trigger the tick coordination service after a short initialization delay, wait 5 secs and then reset the server.
    """
    await asyncio.sleep(1)  # wait for MockAgents to start up
    async with aiohttp.ClientSession() as session:
        await session.post(
            f"http://{TIME_PROVIDER_URL}:{str(TIME_PROVIDER_PORT)}/start"
        )
        await asyncio.sleep(3)  # wait for example execution to finish
        await session.post(
            f"http://{TIME_PROVIDER_URL}:{str(TIME_PROVIDER_PORT)}/reset"
        )


async def main():
    """
    Create and run two agents with individual behavior plans.
    """
    agent_a = MockAgent(
        "agent_a",
        [
            [
                TickRequest(client_id="agent_a", wake_self_at_tick=1),
                TickRequest(client_id="agent_a", wake_self_at_tick=5),
                TickRequest(
                    client_id="agent_a",
                    wake_self_at_tick=10,
                    wake_targets_immediately=["agent_b"],
                ),
                TickRequest(client_id="agent_a", wake_self_at_tick=-1),
            ]
        ],
    )

    agent_b = MockAgent(
        "agent_b",
        [
            [
                TickRequest(client_id="agent_b", wake_self_at_tick=1),
                TickRequest(
                    client_id="agent_b", wake_self_at_tick=25
                ),  # should be triggered early at t=5 by agent_a
                TickRequest(client_id="agent_b", wake_self_at_tick=25),
                TickRequest(client_id="agent_b", wake_self_at_tick=-1),
            ],
            [  # Passive behavior - should still get all ticks, but does not request anything - a listener
                TickRequest(client_id="agent_b"),
                TickRequest(client_id="agent_b"),
                TickRequest(client_id="agent_b"),
                TickRequest(client_id="agent_b"),
            ],
        ],
    )

    await asyncio.gather(agent_a.run(), agent_b.run(), sim_control())

    print("\n--- Coordinated Simulation Log ---")
    agent_a.print_log()
    print("\n---\n")
    agent_b.print_log()


if __name__ == "__main__":
    import sys

    if sys.platform.startswith("win"):
        # change for aiodns unter windows. However, not using aiodns seems to be a better solution in our case: https://chatgpt.com/s/t_685d1279b2b48191b1780d7a8edc995f
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
