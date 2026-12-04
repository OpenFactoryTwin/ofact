# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the v2 entry point of the t_shirt scenario.

It builds the StateModel (20 orders, seed 42, fixed order dates) and runs it on the v2 in-process runtime (``ScenarioSimulation`` with
``models/scenarios/t_shirt.yaml``, ADR 0019/0021): no XMPP server, no REST tick or
directory service. The run ends at the time limit or earlier once nothing is
left to simulate.

Example:
    python projects/t_shirt/main_v2.py
"""

import dataclasses
import random
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
    get_state_model_file_path,
    serialize_state_model,
)
from ofact.twin.agent_control_v2.config.scenario_config import (
    ScenarioConfig,
    ScenarioEnd,
)
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType
from projects.t_shirt.settings import PROJECT_PATH

SCENARIO = Path(__file__).parent / "models/scenarios/t_shirt.yaml"
_BASE_DELIVERY_DATES = [
    datetime(2025, 7, 4, hour)
    for hour in [11, 11, 12, 12, 13, 13, 15, 15, 15, 15] + [17] * 10
]


def create_state_model(
    state_model_file_name: str, order_amount: int, store_state_model: bool = False
) -> Any:
    """Load the static StateModel from Excel and generate the orders.

    Args:
        state_model_file_name: file name without extension in ``models/state``.
        order_amount: number of orders to generate.
        store_state_model: also write the generated StateModel as ``.pkl`` next
            to the Excel file (about 2 s for t_shirt).

    Returns:
        The StateModel.
    """
    state_model_file_path = get_state_model_file_path(
        project_path=PROJECT_PATH,
        state_model_file_name=f"{state_model_file_name}.xlsx",
        path_to_model="models/state/",
    )
    return deserialize_state_model(
        state_model_file_path,
        persistence_format="xlsx",
        state_model_generation_settings={
            "order_generation_from_excel": False,
            "customer_generation_from_excel": True,
            "customer_amount": 5,
            "order_amount": order_amount,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
        deserialization_required=True,
        store_state_model=store_state_model,
    )


def generate_date_list(order_amount: int) -> list[datetime]:
    """Delivery dates for the orders, all on July 4, cycling through the time slots.

    Args:
        order_amount: number of orders.

    Returns:
        One planned delivery date per order.
    """
    return [
        _BASE_DELIVERY_DATES[i % len(_BASE_DELIVERY_DATES)] for i in range(order_amount)
    ]


def main(
    start_time_simulation: datetime,
    work_in_process: int,
    simulation_hours: float = 10,
    factory_file: str = "t_shirt_factory",
    order_amount: int = 20,
    store_state_model: bool = False,
) -> Any:
    """Build the StateModel, run the v2 simulation and store the result.

    Args:
        start_time_simulation: simulation start (must match the scenario YAML).
        work_in_process: CONWIP target of the order pool agent.
        simulation_hours: time limit.
        factory_file: StateModel file name without extension.
        order_amount: number of orders.
        store_state_model: write the generated StateModel as ``.pkl`` to
            ``models/state`` (the run result is stored either way).

    Returns:
        The simulated StateModel.
    """
    random.seed(42)
    np.random.seed(42)

    print(f"STATUS: Starting Execution with {order_amount} orders")
    if work_in_process > 19:
        raise Exception(
            "Es können nicht mehr als 19 Aufträge gleichzeitig im System sein. "
            "Ändern Sie bitte den 'work_in_process' Parameter."
        )

    # 1. StateModel
    state_model = create_state_model(factory_file, order_amount, store_state_model)
    orders = list(state_model.get_orders())
    print(f"Orders in state model: {len(orders)}")
    for order, delivery_date in zip(orders, generate_date_list(order_amount)):
        order.order_date = delivery_date - timedelta(days=1)
        order.delivery_date_planned = delivery_date

    # 2. Scenario: YAML plus the run parameters
    config = ScenarioConfig.from_file(SCENARIO)
    if config.scenario.start != start_time_simulation:
        raise ValueError(
            f"start {start_time_simulation} differs from the scenario start "
            f"{config.scenario.start} in {SCENARIO.name}"
        )
    criterion = dataclasses.replace(
        config.release.criterion, target_con_wip=work_in_process
    )
    end = ScenarioEnd(time_limit=timedelta(hours=simulation_hours))
    config = dataclasses.replace(
        config,
        release=dataclasses.replace(config.release, criterion=criterion),
        scenario=dataclasses.replace(config.scenario, end=end),
    )

    # 3. Run
    run = ScenarioSimulation(config, state_model).run()
    for warning in run.warnings:
        print(f"WARNING: {warning}")
    for key, value in run.kpis().items():
        print(f"{key:24}: {value}")

    # 4. Store, one copy per scenario
    results_dir = Path(PROJECT_PATH, "results")
    result_path = results_dir / f"small_{int(work_in_process)}.pkl"
    serialize_state_model(
        state_model=state_model, target_file_path=result_path, dynamics=True
    )
    scenario_path = results_dir / f"{factory_file}.pkl"
    shutil.copy2(result_path, scenario_path)
    print(f"  Scenario result saved → {scenario_path.name}")
    return state_model


if __name__ == "__main__":
    factory_file = "t_shirt_factory"
    work_in_process = 3
    simulation_hours = 10
    order_amount = 20
    store_state_model = False  # True: refresh models/state/<factory_file>.pkl

    print("\n" + "=" * 50)
    print("  OFacT — T-Shirt Factory Simulation (v2, in-process)")
    print(f"  Factory File    : {factory_file}")
    print(f"  Work In Process : {work_in_process}")
    print(f"  Simulation Hours: {simulation_hours}")
    print(f"  Order Amount    : {order_amount}")
    print(f"  Store .pkl model: {store_state_model}")
    print("=" * 50 + "\n")

    main(
        start_time_simulation=datetime(2025, 7, 4, 7),
        work_in_process=work_in_process,
        simulation_hours=simulation_hours,
        factory_file=factory_file,
        order_amount=order_amount,
        store_state_model=store_state_model,
    )
