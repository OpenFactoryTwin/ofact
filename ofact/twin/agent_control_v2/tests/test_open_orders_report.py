# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that Orders open at the end of a run are reported (E-025 F22b, T-0239).

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_open_orders_report.py
"""

import dataclasses
import random
import threading
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.twin.agent_control_v2.config.default_scenario import derive_scenario_config
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioEnd
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType

_FACTORY = (
    Path(__file__).resolve().parents[4]
    / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
)


def test_orders_open_at_the_time_limit_are_named_in_the_warnings():
    random.seed(1)
    np.random.seed(1)
    state_model = deserialize_state_model(
        _FACTORY,
        persistence_format="xlsx",
        deserialization_required=True,
        state_model_generation_settings={
            "order_generation_from_excel": False,
            "customer_generation_from_excel": True,
            "customer_amount": 2,
            "order_amount": 20,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
    )
    config = derive_scenario_config(state_model, "t_shirt", "../state/t_shirt.xlsx")
    config = dataclasses.replace(
        config,
        scenario=dataclasses.replace(
            config.scenario,
            start=datetime(2025, 7, 4, 7),
            end=ScenarioEnd(time_limit=timedelta(minutes=30)),
        ),
    )
    outcome = {}
    thread = threading.Thread(
        target=lambda: outcome.setdefault(
            "run", ScenarioSimulation(config, state_model).run()
        ),
        daemon=True,
    )
    thread.start()
    thread.join(300)
    run = outcome["run"]
    open_agents = [
        a
        for a in run.order_agents
        if a.order is not None and a.order.delivery_date_actual is None
    ]
    reported = [w for w in run.warnings if " open: " in w]
    assert open_agents, "the time limit should leave Orders open"
    assert len(reported) == len(open_agents)
    assert all(w.startswith("Order ") for w in reported)
