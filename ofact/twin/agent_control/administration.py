"""
The administration is used to create agents and connect them with the xmpp server after deleting the old ones.
In addition, it is ensured that all agents are stopped at the end of the simulation.
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
import spade

from ofact.twin.agent_control.order import OrderDigitalTwinAgent

# Imports Part 2: PIP Imports
# import ofrestapi

# Imports Part 3: Project Imports
if TYPE_CHECKING:
    from ofact.twin.agent_control.basic import DigitalTwinAgent


async def _wait_for_behaviours_ready(
    agents: list,
    timeout: float = 30.0,
    poll_interval: float = 0.05,
) -> None:
    """
    Polls until all agents are alive AND all their behaviours are running.
    Raises TimeoutError with details if the deadline is exceeded.
    """
    deadline = asyncio.get_event_loop().time() + timeout

    while asyncio.get_event_loop().time() < deadline:
        all_ready = all(
            agent.is_alive()
            and len(agent.behaviours) > 0
            and all(b.is_running for b in agent.behaviours)
            for agent in agents
        )
        if all_ready:
            return
        await asyncio.sleep(poll_interval)

    not_ready = [
        a.name
        for a in agents
        if not a.is_alive() or not all(b.is_running for b in a.behaviours)
    ]
    raise TimeoutError(f"Agents not ready after {timeout}s: {not_ready}")


async def create_agents(agents: dict) -> list[DigitalTwinAgent]:
    all_agents = [agent for agent_list in agents.values() for agent in agent_list]

    other_agents = [a for a in all_agents if not isinstance(a, OrderDigitalTwinAgent)]
    order_agents = [a for a in all_agents if isinstance(a, OrderDigitalTwinAgent)]

    print("[Agent Administration] Starting non-order agents...")
    try:
        await spade.start_agents(other_agents)
    except TimeoutError as te:
        raise TimeoutError(
            te,
            "\n1. Check internet connection (required for agent communication)!",
            "\n2. Check OpenFire XMPP Server settings!",
        )

    # FIX: deterministic check instead of blind sleep
    print("[Agent Administration] Waiting for non-order agents to be ready...")
    await _wait_for_behaviours_ready(other_agents, timeout=30.0)

    print("[Agent Administration] Starting order agents...")
    await spade.start_agents(order_agents)

    return all_agents


async def start_agent_control(mode, host, secret, endpoint, agent_names, agents_model):
    # ==== initialize the REST-API of the Openfire-XMPP Server =========================================================
    # xmpp_user_manager = ofrestapi.Users(host=host, secret=secret, endpoint=endpoint)

    # ==== cleanup the xmpp server =====================================================================================
    print(
        f"...[agent administration] removing all existing users from the xmpp-server ({host})"
    )
    # all_old_xmpp_users = xmpp_user_manager.get_users()
    # print("all_old_xmpp_users", all_old_xmpp_users)
    # for user in all_old_xmpp_users["users"]:
    #     current_username = user["username"]
    #     if current_username != "admin" and current_username in agent_names:
    #         print(f"\t[main] User {current_username} delete")
    #         xmpp_user_manager.delete_user(current_username)

    # ==== create agent_control ========================================================================================
    print(f"...[agent administration] Create Agents")
    if mode == "SIMULATION":
        # agents_model.add_xmpp_user_manager(xmpp_user_manager)
        all_agents = await create_agents(agents_model.agents)
        print("all_agents", len(all_agents))

    else:
        raise NotImplementedError

    return all_agents


async def stop_agent_control(all_agents):
    # === stop the program =============================================================================================
    print("[agent administration] stopping Agents...")

    for agent in all_agents:
        # if agent.cr_running:
        # xmpp_user_manager.delete_user(username=agent.name)
        print(f">stopping agent '{agent.name}'...")
        await spade.wait_until_finished(agent)
        await agent.stop()

    print("[agent administration] all Agents stopped, closing!")
