"""
The main starts the whole module (plant/ digital twin and also the Agents).
"""

import asyncio
import os
from datetime import datetime
from pathlib import Path

import ofrestapi
import spade

from ofact.twin.agent_control.organization import Agents
from ofact.twin.change_handler.change_handler import (
    ChangeHandlerSimulation,
    ChangeHandlerPhysicalWorld,
)
from ofact.twin.repository_services.deserialization.agents_importer import (
    MapperMethods,
    AgentsObjects,
)
from projects.bicycle_world.twin.agent_control.agents import (
    MappingAgentsPartUnavailability,
)

# from projects.bicycle_world.business.dashboard import app
from ofact.planning_services.model_generation.static_state_model_generator import (
    StaticStateModelGenerator,
)
from projects.bicycle_world.env.simulation.event_discrete import PartUnavailabilityEnv
from projects.bicycle_world.settings import (
    XMPP_SERVER_IP_ADDRESS,
    XMPP_SERVER_REST_API_PORT,
    XMPP_SERVER_SHARED_SECRET,
    XMPP_SERVER_REST_API_USERS_ENDPOINT,
)
from ofact.settings import ROOT_PATH


def create_agents(xmpp_user_manager, agents: dict, async_start: bool = True) -> object:
    """
    The method to initialize a given dict of Agents.
    :param agents: dict which contains information of the agents.
    :param async_start: whether the agents should be created now or asynchronously
    :return: List of agents (/ futures if agents are created async)
    """
    created_agents = []
    for agent_type, agent_object_lst in agents.items():
        for agent_object in agent_object_lst:
            print(f"[main] Start agent {agent_object.name} \n")

            # create XMPP account
            xmpp_user_manager.add_user(
                username=agent_object.name, password=agent_object.password
            )

            agent_future = agent_object.start()
            if async_start:
                agent_future.result()
            created_agents.append(agent_future)
    return created_agents


async def main():
    # logging.basicConfig(filename='agent_control.log', level=logging.DEBUG)
    # #### settings ####################################################################################################
    mode = "SIMULATION"
    # mode = "REAL_WORLD"
    pickle_ = True

    digital_twin_file_name = "bicycle_world_base2_16"
    digital_twin_xlsx_path = os.path.join(
        ROOT_PATH, rf"scenarios\base\models\{digital_twin_file_name}.xlsx"
    )
    digital_twin_pkl_path_results = os.path.join(
        ROOT_PATH, rf"scenarios\base\results\{digital_twin_file_name}.pkl"
    )

    # create a Path object with the path to the file
    path = Path(digital_twin_pkl_path_results)
    if path.is_file():
        raise Exception(
            f"Results file in path '{digital_twin_pkl_path_results}' already exists - "
            f"Choose another file name or delete the file manually"
        )

    # digital_twin initialisation
    if not pickle_:
        digital_twin_objects = StaticStateModelGenerator(
            digital_twin_xlsx_path, ORDER_GENERATION_FROM_EXCEL=False, ORDER_AMOUNT=100
        )
        digital_twin_objects.to_pickle()
    else:
        digital_twin_file_name_pickle = (
            "bicycle_world_base2_24"  # digital_twin_file_name
        )
        digital_twin_pickle_path = os.path.join(
            ROOT_PATH, rf"scenarios\base\models\{digital_twin_file_name_pickle}.pkl"
        )
        digital_twin_objects = StaticStateModelGenerator.from_pickle(
            digital_twin_pickle_path=digital_twin_pickle_path
        )

    digital_twin = digital_twin_objects.get_state_model()

    # agents initialisation
    empty_agents_model = Agents()
    if mode == "SIMULATION":
        start_time = datetime.now()

        simulation = PartUnavailabilityEnv(change_handler=None, start_time=start_time)
        # simulation = ScenarioSimulation(change_handler=None,
        #                                start_time=start_time)  # EventDiscreteSimulation()
        change_handler = ChangeHandlerSimulation(
            digital_twin=digital_twin, environment=simulation, agents=empty_agents_model
        )
        simulation.add_change_handler(change_handler)

    elif mode == "":
        raise NotImplementedError
        real_world = None  # ToDo
        change_handler = ChangeHandlerPhysicalWorld(
            digital_twin=digital_twin, environment=real_world, agents=empty_agents_model
        )
    else:
        raise NotImplementedError

    MapperMethods(
        digital_twin=digital_twin,
        agents=empty_agents_model,
        change_handler=change_handler,
    )
    agents_objects = AgentsObjects(
        path=digital_twin_xlsx_path,
        digital_twin=digital_twin,
        empty_agents_model=empty_agents_model,  # )
        mapping_class=MappingAgentsPartUnavailability,
    )
    agents_model = agents_objects.get_agents()
    instance = "5"
    for agent_list in list(agents_model.agents.values()):
        for agent in agent_list:
            agent.add_instance_suffix(instance)
    agent_names = [
        agent.name
        for agent_list in list(agents_model.agents.values())
        for agent in agent_list
    ]
    agents_model.update_initial()

    # ==== initialize the REST-API of the Openfire-XMPP Server =========================================================
    xmpp_user_manager = ofrestapi.Users(
        host="http://" + XMPP_SERVER_IP_ADDRESS + XMPP_SERVER_REST_API_PORT,
        secret=XMPP_SERVER_SHARED_SECRET,
        endpoint=XMPP_SERVER_REST_API_USERS_ENDPOINT,
    )

    # ==== cleanup the xmpp server =====================================================================================
    print("...[main] removing all existing users from the xmpp-server")
    all_old_xmpp_users = xmpp_user_manager.get_users()
    print("all_old_xmpp_users", all_old_xmpp_users)
    for user in all_old_xmpp_users["users"]:
        current_username = user["username"]
        if current_username != "admin" and current_username in agent_names:
            print(f"\t[main] User {current_username} delete")
            xmpp_user_manager.delete_user(current_username)

    # ==== create agents ===============================================================================================
    if mode == "SIMULATION":
        agents_model.add_xmpp_user_manager(xmpp_user_manager)
        agents_model.add_digital_twin_pkl_path(digital_twin_pkl_path_results)
        all_agents = create_agents(xmpp_user_manager, agents_model.agents)
        print("all_agents", all_agents)

    # ==== start simulation ============================================================================================
    change_handler.start_simulation()

    # ==== start dashboard server ======================================================================================
    # app.run(debug=False, host=API_HOST, port=API_PORT, use_reloader=False)

    # ==== wait until user stops the execution =========================================================================
    print("[main] Running until user interrupts with ctrl+C")

    while True:
        try:
            await asyncio.sleep(1)  # TODO Questionable
        except KeyboardInterrupt:
            # if the program is exited we want to create sink agents to write the data to the database
            # sink_agent = create_agents(xmpp_user_manager, agents_model.sink_agent)
            # all_agents.append(sink_agent)
            break

    # === stop the program =============================================================================================
    print("[main] stopping Agents...")
    for agent in all_agents:
        xmpp_user_manager.delete_user(username=agent.name)
        print(f">stopping agent '{agent.name}'...")
        agent.stop()

    print("[main] all Agents stopped, closing!")
    spade.quit_spade()


if __name__ == "__main__":
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    asyncio.run(main())
