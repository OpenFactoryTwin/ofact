# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the agent_control v2 entry point of the bicycle_world scenario.

It builds the StateModel from ``models/state/<factory_file>.xlsx`` with generated
Orders, derives the default v2 scenario from it (``derive_scenario_config``: one
ResourceAgent pool per resource group, no XMPP server), releases the Orders with
CONWIP and runs the in-process simulation (``ScenarioSimulation``, ADR 0019 /
0021). The result is stored as ``results/small_<work_in_process>.pkl``. With
``--route_planning`` the active moving resources drive planned routes (ADR 0062) and
the result gets the suffix ``_routed``.

Example:
    python projects/bicycle_world/scenarios/current/main.py --order_amount 50 --simulation_hours 12
"""

import argparse
import dataclasses
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
    get_state_model_file_path,
    serialize_state_model,
)
from ofact.twin.agent_control_v2.config.default_scenario import derive_scenario_config
from ofact.twin.agent_control_v2.config.scenario_config import (
    ScenarioConfig,
    ScenarioEnd,
)
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType
from projects.bicycle_world.settings import PROJECT_PATH

# Delivery slots of the former v1 script (4 July 2025), used in turn
_DELIVERY_SLOTS = [
    datetime(2025, 7, 4, hour)
    for hour in [11] * 4 + [12] * 2 + [13] * 4 + [15] * 5 + [17] * 5
]


def create_state_model(factory_file: str, order_amount: int) -> Any:
    """Load the static StateModel and generate the Orders.

    Args:
        factory_file: StateModel file name without extension in
            ``scenarios/current/models/state``.
        order_amount: Number of Orders to generate.

    Returns:
        The StateModel (not written back to disk).
    """
    state_model_file_path = get_state_model_file_path(
        project_path=PROJECT_PATH,
        state_model_file_name=f"{factory_file}.xlsx",
        path_to_model="scenarios/current/models/state/",
    )
    return deserialize_state_model(
        state_model_file_path,
        persistence_format="xlsx",
        state_model_generation_settings={
            "order_generation_from_excel": False,
            "customer_generation_from_excel": False,
            "customer_amount": 5,
            "order_amount": order_amount,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
        deserialization_required=True,
        store_state_model=False,
    )


def build_scenario(
    state_model: Any,
    factory_file: str,
    start_time_simulation: datetime,
    work_in_process: int,
    simulation_hours: float,
    route_planning: bool = False,
    station_capacity: int = 1,
    queue_depth: int = 2,
) -> ScenarioConfig:
    """Derive the default v2 scenario and set release and end.

    Args:
        state_model: The StateModel the scenario runs on.
        factory_file: StateModel file name without extension.
        start_time_simulation: Simulation start.
        work_in_process: CONWIP target of the order pool agent.
        simulation_hours: Time limit of the run.
        route_planning: Plan the routes of the active moving resources (ADR 0062).
        station_capacity: Counted active moving resources inside a station at a time
            (ADR 0063, only with route planning).
        queue_depth: Rows of waiting slots in front of a station entry (ADR 0063,
            only with route planning).

    Returns:
        The checked scenario.
    """
    derived = derive_scenario_config(
        state_model,
        "bicycle_world",
        f"../state/{factory_file}.xlsx",
        start=start_time_simulation,
    )
    data = derived.to_dict()
    data["release"]["criterion"] = {
        "type": "CONWIP",
        "target_con_wip": work_in_process,
    }
    if route_planning:
        data["engine"]["route_planning"] = {
            "enabled": True,
            "station_capacity": station_capacity,
            "queue_depth": queue_depth,
        }
    config = ScenarioConfig.from_dict(data, base_path=derived.base_path)
    end = ScenarioEnd(time_limit=timedelta(hours=simulation_hours))
    return dataclasses.replace(
        config, scenario=dataclasses.replace(config.scenario, end=end)
    )


def main(
    start_time_simulation: datetime,
    work_in_process: int = 15,
    simulation_hours: float = 12,
    factory_file: str = "base_wo_material_supply",
    order_amount: int = 20,
    route_planning: bool = False,
) -> Any:
    """Build the StateModel, run the v2 simulation and store the result.

    Args:
        start_time_simulation: Simulation start.
        work_in_process: CONWIP target (Orders in progress at the same time).
        simulation_hours: Time limit of the run.
        factory_file: StateModel file name without extension.
        order_amount: Number of Orders.
        route_planning: Plan the routes of the active moving resources (ADR 0062).

    Returns:
        The simulated StateModel.
    """
    random.seed(42)
    np.random.seed(42)
    print(f"STATUS: Starting Execution with {order_amount} orders")

    # 1. StateModel with Orders due on 4 July (ordered the day before)
    state_model = create_state_model(factory_file, order_amount)
    orders = list(state_model.get_orders())
    print(f"Orders in state model: {len(orders)}")
    for index, order in enumerate(orders):
        delivery_date = _DELIVERY_SLOTS[index % len(_DELIVERY_SLOTS)]
        order.order_date = delivery_date - timedelta(days=1)
        order.delivery_date_planned = delivery_date

    # 2. Scenario derived from the StateModel
    config = build_scenario(
        state_model,
        factory_file,
        start_time_simulation,
        work_in_process,
        simulation_hours,
        route_planning,
    )
    print(f"Resource agents: {len(config.agents.resource_agents)}")

    # 3. Run
    wall_start = time.perf_counter()
    run = ScenarioSimulation(config, state_model).run()
    print(f"Run time [s]            : {time.perf_counter() - wall_start:.1f}")
    for warning in run.warnings:
        print(f"WARNING: {warning}")
    for key, value in run.kpis().items():
        print(f"{key:24}: {value}")

    # 4. Store
    result_path = Path(
        PROJECT_PATH,
        f"scenarios/current/results/small_{int(work_in_process)}"
        f"{'_routed' if route_planning else ''}.pkl",
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    serialize_state_model(
        state_model=state_model, target_file_path=result_path, dynamics=True
    )
    print(f"Result saved → {result_path}")
    return state_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the bicycle_world v2 simulation")
    parser.add_argument(
        "--start_time_simulation",
        type=datetime.fromisoformat,
        default=datetime(2025, 7, 4, 7),
    )
    parser.add_argument("--work_in_process", type=int, default=15)
    parser.add_argument("--simulation_hours", type=float, default=12)
    parser.add_argument("--factory_file", type=str, default="base_wo_material_supply")
    parser.add_argument("--order_amount", type=int, default=20)
    parser.add_argument("--route_planning", action="store_true")
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("  OFacT — Bicycle World Simulation (v2, in-process)")
    print(f"  Factory File    : {args.factory_file}")
    print(f"  Order Amount    : {args.order_amount}")
    print(f"  Start Time      : {args.start_time_simulation}")
    print(f"  Work In Process : {args.work_in_process}")
    print(f"  Simulation Hours: {args.simulation_hours}")
    print(f"  Route Planning  : {args.route_planning}")
    print("=" * 50 + "\n")

    main(
        start_time_simulation=args.start_time_simulation,
        work_in_process=args.work_in_process,
        simulation_hours=args.simulation_hours,
        factory_file=args.factory_file,
        order_amount=args.order_amount,
        route_planning=args.route_planning,
    )
