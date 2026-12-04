import os
from ofact.planning_services.model_generation.static_state_model_generator import (
    StaticStateModelGenerator,
)
from ofact.planning_services.scenario_analytics.scenario_handling.single import (
    SingleScenarioHandler,
)
from projects.bicycle_world.settings import API_PORT, API_HOST
from ofact.settings import ROOT_PATH

# scenarios
scenario = "base_mini"
# scenario = "base"
# scenario = "one_further_agv"
# scenario = "two_further_agv"
# scenario = "three_further_agv"
# scenario = "four_further_agv"
# scenario = "five_further_agv"
# scenario = "six_further_agv"
# scenario = "four_painting"
# scenario = "four_gear"


# file_path = f'projects/bicycle_world/models/bicycle_world_{scenario}.pkl'
file_path = "projects/bicycle_world/models/debug.pkl"
digital_twin_pickle_path = os.path.join(ROOT_PATH, os.path.normpath(file_path))
digital_twin_objects = StaticStateModelGenerator.from_pickle(
    digital_twin_pickle_path=digital_twin_pickle_path
)

all_digital_twin_objects = digital_twin_objects.get_all_digital_twin_objects()
digital_twin = digital_twin_objects.get_state_model()

SingleScenarioHandler.basic_state_model = digital_twin

from ofact.env.interfaces import app

app.run(debug=False, host=API_HOST, port=API_PORT, use_reloader=False)
