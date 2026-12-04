# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests v2 runs whose Transition Models list several origins / destinations.

E-023 F5 (T-0201): a duplicated DTG printer of the t_shirt factory
(`t_shirt_factory_depth_of_value_creation.xlsx`) is bound like its template, also into
the transports to / from it; both printers must execute and every Order must finish.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_several_transport_locations.py
"""

import dataclasses
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.default_scenario import (
    derive_scenario_config,
)
from ofact.twin.agent_control_v2.config.release_config import ConWipConfig
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioEnd
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

_FACTORY = (
    Path(__file__).resolve().parents[4]
    / "projects/t_shirt/models/state/t_shirt_factory_depth_of_value_creation.xlsx"
)
_START = datetime(2025, 7, 4, 7)


@pytest.fixture(scope="module")
def run():
    random.seed(42)
    np.random.seed(42)
    state_model = deserialize_state_model(
        _FACTORY,
        persistence_format="xlsx",
        state_model_generation_settings={
            "customer_generation_from_excel": True,
            "customer_amount": 5,
            "order_amount": 8,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
        deserialization_required=True,
    )
    StateModelAdaption(state_model).duplicate_resource(
        "dtg_printer_ws", "dtg_printer2_ws"
    )
    for order in state_model.get_orders():
        order.order_date = _START
        order.delivery_date_planned = _START + timedelta(hours=2)
    config = derive_scenario_config(state_model, "two_dtg", "factory.xlsx")
    config = dataclasses.replace(
        config,
        scenario=dataclasses.replace(
            config.scenario,
            start=_START,
            end=ScenarioEnd(time_limit=timedelta(hours=4)),
        ),
        release=dataclasses.replace(
            config.release, criterion=ConWipConfig(target_con_wip=3)
        ),
    )
    ScenarioSimulation(config, state_model).run()
    return state_model


def _main_resources(state_model) -> set:
    return {
        pe.main_resource.external_identifications["static_model"][0].lstrip("_")
        for pe in state_model.get_process_executions_list(
            event_type=ProcessExecutionTypes.ACTUAL
        )
        if pe.main_resource is not None
    }


def test_every_order_finishes(run):
    assert [
        o.identification for o in run.get_orders() if not o.delivery_date_actual
    ] == []


def test_both_dtg_printers_execute(run):
    assert {"dtg_printer_ws", "dtg_printer2_ws"} <= _main_resources(run)
