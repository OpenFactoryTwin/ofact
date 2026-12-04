"""
The main starts the whole module (plant/ digital twin and also the Agents).
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import spade

from ofact.twin.repository_services.persistence import serialize_state_model
from ofact.twin.agent_control.administration import (
    start_agent_control,
    stop_agent_control,
)
from ofact.twin.agent_control.organization import Agents, ThreePhasedAgents
from ofact.twin.change_handler.change_handler import (
    ChangeHandlerSimulation,
    ChangeHandlerPhysicalWorld,
)
from ofact.env.simulation.event_discrete import EventDiscreteSimulation
from ofact.twin.repository_services.deserialization.agents_importer import (
    MapperMethods,
    AgentsObjects,
)

# from projects.bicycle_world.business.dashboard import app
from ofact.planning_services.model_generation.static_state_model_generator import (
    StaticStateModelGenerator,
)
from projects.bicycle_world.twin.agent_control.agents import MappingAgents
from projects.bicycle_world.settings import (
    XMPP_SERVER_IP_ADDRESS,
    XMPP_SERVER_REST_API_PORT,
    XMPP_SERVER_SHARED_SECRET,
    XMPP_SERVER_REST_API_USERS_ENDPOINT,
)
from ofact.settings import ROOT_PATH

if TYPE_CHECKING:
    from ofact.env.interfaces import ProgressTracker


async def simulate(
    digital_twin_objects: StaticStateModelGenerator | None = None,
    agents_file_name: None | str = None,
    skill_matrix_file_name: None | str = None,
    digital_twin_file_name: None | str = None,
    worker_planning_file_name: None | str = None,
    progress_tracker: None | ProgressTracker = None,
    start_time_simulation: datetime = datetime(2022, 10, 28, 12),
    order_target_quantity: int = 20,
    simulation_end: tuple[Agents.SimulationEndTypes, str | int, int] = (
        Agents.SimulationEndTypes.ORDER,
        [10],
    ),
):
    simulation_end = (
        simulation_end[0],
        tuple(list(simulation_end[1]) + [order_target_quantity]),
    )
    # logging.basicConfig(filename='agent_control.log', level=logging.DEBUG)

    # #### settings ####################################################################################################
    mode = "SIMULATION"
    # mode = "REAL_WORLD"
    pickle_ = True
    # ToDO: pickle adaption
    twin_scenario_name = ""
    agent_scenario_name = "_19_5"

    digital_twin_file_name = f"base_general{twin_scenario_name}"
    digital_twin_xlsx_path = os.path.join(
        ROOT_PATH, rf"models\twin\{digital_twin_file_name}.xlsx"
    )

    agent_file_name = f"base_general{agent_scenario_name}"
    agents_xlsx_path = os.path.join(ROOT_PATH, rf"models\agents\{agent_file_name}.xlsx")
    digital_twin_pkl_path_results = os.path.join(
        ROOT_PATH, rf"results\{digital_twin_file_name}.pkl"
    )

    # create a Path object with the path to the file
    path = Path(digital_twin_pkl_path_results)
    if path.is_file():
        pass
        # raise Exception(f"Results file in path '{digital_twin_pkl_path_results}' already exists - "
        #                 f"Choose another file name or delete the file manually")

    # digital_twin initialisation
    if not pickle_:
        digital_twin_objects = StaticStateModelGenerator(
            digital_twin_xlsx_path, ORDER_GENERATION_FROM_EXCEL=False, ORDER_AMOUNT=200
        )
        digital_twin_objects.to_pickle()
    else:
        digital_twin_pickle_path = os.path.join(
            ROOT_PATH, rf"models\twin\{digital_twin_file_name}.pkl"
        )
        digital_twin_objects = StaticStateModelGenerator.from_pickle(
            digital_twin_pickle_path=digital_twin_pickle_path
        )

    digital_twin = digital_twin_objects.get_state_model()

    processes_to_stop = set()

    # agents initialisation
    empty_agents_model = ThreePhasedAgents(
        progress_tracker=progress_tracker, simulation_end=simulation_end
    )
    if mode == "SIMULATION":
        start_time = datetime.now()

        environment = EventDiscreteSimulation(
            change_handler=None,
            start_time=start_time,
            processes_to_stop=processes_to_stop,
        )  # EventDiscreteSimulation()
        change_handler = ChangeHandlerSimulation(
            digital_twin=digital_twin,
            environment=environment,
            agents=empty_agents_model,
        )
        environment.add_change_handler(change_handler)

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
        path=agents_xlsx_path,
        digital_twin=digital_twin,
        empty_agents_model=empty_agents_model,
        order_agent_amount=5,
        mapping_class=MappingAgents,
    )
    agents_model = agents_objects.get_agents()
    instance = agent_scenario_name
    for agent_list in list(agents_model.agents.values()):
        for agent in agent_list:
            agent.add_instance_suffix(instance)
    agent_names = [
        agent.name
        for agent_list in list(agents_model.agents.values())
        for agent in agent_list
    ]
    agents_model.update_initial(environment)

    order_agent = [
        agents
        for agent_type, agents in agents_model.agents.items()
        if "OrderDigitalTwin" in agent_type.__name__
    ][0][0]
    processes_to_stop = set(order_agent.processes["loading_processes"])
    environment.processes_to_stop = processes_to_stop

    xmpp_user_manager, all_agents = await start_agent_control(
        mode=mode,
        host="http://" + XMPP_SERVER_IP_ADDRESS + XMPP_SERVER_REST_API_PORT,
        secret=XMPP_SERVER_SHARED_SECRET,
        endpoint=XMPP_SERVER_REST_API_USERS_ENDPOINT,
        agent_names=agent_names,
        agents_model=agents_model,
    )

    # ==== start simulation ============================================================================================
    change_handler.start_simulation()

    # ==== start dashboard server ======================================================================================
    # app.run(debug=False, host=API_HOST, port=API_PORT, use_reloader=False)

    # ==== wait until user stops the execution =========================================================================
    print("[main] Running until user interrupts with ctrl+C")
    order_pool_agents = [
        agents
        for agent_type, agents in agents_model.agents.items()
        if agent_type.__name__ == "OrderPoolDigitalTwinAgent"
    ]
    if order_pool_agents:
        await spade.wait_until_finished(order_pool_agents[0][0])

    # if the program is exited we want to create sink agent_control to write the data to the database
    # sink_agent = create_agents(xmpp_user_manager, agents_model.sink_agent)
    # all_agents.append(sink_agent)

    pickle_path_kpi = Path(digital_twin_pkl_path_results.split(".")[0] + "KPI.pkl")
    pickle_path_dt = Path(digital_twin_pkl_path_results.split(".")[0] + ".pkl")
    serialize_state_model(
        state_model=digital_twin, target_file_path=pickle_path_dt, dynamics=True
    )

    stop_agent_control(xmpp_user_manager, all_agents)

    return digital_twin


if __name__ == "__main__":
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    asyncio.run(simulate())
