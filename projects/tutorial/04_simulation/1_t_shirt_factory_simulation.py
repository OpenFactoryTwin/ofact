# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the simulation of the tutorial section 04 as a script.

It runs the Scenario ``t_shirt_tutorial`` (T-Shirt Factory, 10 Orders) with the agent
control version 2 in one process and prints the KPIs of the run.

Usage example:
    python projects/tutorial/04_simulation/1_t_shirt_factory_simulation.py
"""

from pathlib import Path

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.persistence import deserialize_state_model
from projects.tutorial.settings import PROJECT_PATH

SCENARIO_FILE_PATH = (
    Path(PROJECT_PATH) / "models" / "scenarios" / "t_shirt_tutorial.yaml"
)


def main() -> dict:
    """Run the tutorial Scenario and return its KPIs.

    Returns:
        The KPIs of the run (Orders finished, lead times, wall clock).
    """
    config = ScenarioConfig.from_file(SCENARIO_FILE_PATH)
    state_model = deserialize_state_model(
        source_file_path=config.state_model_path(), deserialization_required=True
    )
    return ScenarioSimulation(config, state_model).run().kpis()


if __name__ == "__main__":
    print(main())
