# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that the next step starts where a part was stored (E-025 F19, T-0236).

With a copied warehouse the unloading has two possible destinations; the Order fixes one
when it requests the unloading, and the customer delivery starts there.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_storing_destination.py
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
from ofact.planning_services.scenario_generation.adaption_proposals import (
    NewResourceProposal,
)
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.default_scenario import derive_scenario_config
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioEnd
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType

_FACTORY = (
    Path(__file__).resolve().parents[4]
    / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
)


def _run_with_a_copied_warehouse(orders: int):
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
            "order_amount": orders,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
    )
    proposal = NewResourceProposal(
        name="main_warehouse2_w", template="main_warehouse_w"
    )
    proposal.apply(StateModelAdaption(state_model))
    config = proposal.agent_model_update(
        derive_scenario_config(state_model, "t_shirt", "../state/t_shirt_factory.xlsx")
    )
    config = dataclasses.replace(
        config,
        scenario=dataclasses.replace(
            config.scenario,
            start=datetime(2025, 7, 4, 7),
            end=ScenarioEnd(time_limit=timedelta(hours=8)),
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
    assert "run" in outcome, "the run did not end in time"
    return state_model


def test_every_order_is_delivered_with_a_copied_warehouse():
    state_model = _run_with_a_copied_warehouse(orders=20)
    open_orders = [o for o in state_model.get_orders() if not o.delivery_date_actual]
    assert open_orders == []
