# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that v2 ProcessExecutions carry their Order (E-023 F13, T-0205).

A short v2 run of three generated Orders on the t_shirt factory
(`t_shirt_factory_depth_of_value_creation.xlsx`, the processes of
`projects/t_shirt/data/executions.xlsx`) with the default scenario.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_process_execution_order.py
"""

import dataclasses
import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.twin.agent_control_v2.config.default_scenario import (
    derive_scenario_config,
)
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioEnd
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType
from ofact.twin.repository_services.serialization.event_log import (
    get_event_log_tables,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_FACTORY = _T_SHIRT / "models/state/t_shirt_factory_depth_of_value_creation.xlsx"
_START = datetime(2025, 7, 4, 7)


@pytest.fixture(scope="module")
def simulated():
    random.seed(42)
    np.random.seed(42)
    state_model = deserialize_state_model(
        _FACTORY,
        persistence_format="xlsx",
        state_model_generation_settings={
            "customer_generation_from_excel": True,
            "customer_amount": 5,
            "order_amount": 3,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
        deserialization_required=True,
    )
    for order in state_model.get_orders():
        order.order_date = _START
        order.delivery_date_planned = _START + timedelta(hours=2)
    config = derive_scenario_config(state_model, "order_link", "factory.xlsx")
    config = dataclasses.replace(
        config,
        scenario=dataclasses.replace(
            config.scenario,
            start=_START,
            end=ScenarioEnd(time_limit=timedelta(hours=3)),
        ),
    )
    ScenarioSimulation(config, state_model).run()
    return state_model


@pytest.mark.parametrize("event_type", ["PLAN", "ACTUAL"])
def test_every_process_execution_carries_an_order(simulated, event_type):
    process_executions = simulated.get_process_executions_list(
        event_type=ProcessExecutionTypes[event_type]
    )
    assert process_executions
    assert [pe for pe in process_executions if pe.order is None] == []


def test_process_executions_carry_orders_of_the_state_model(simulated):
    orders = set(simulated.get_orders())
    used = {pe.order for pe in simulated.get_process_executions_list()}
    assert used and used <= orders


# ---------- regression guard: the Event Log of a v2 run has the structure of the input ----------


def _reference() -> pd.DataFrame:
    return pd.read_excel(_T_SHIRT / "data" / "executions.xlsx")


def _types_per_process(executions: pd.DataFrame) -> dict:
    columns = [c for c in executions.columns if c.startswith("Resource Type")]
    return {
        process: Counter(
            tuple(sorted(v for v in row if isinstance(v, str)))
            for row in group[columns].itertuples(index=False)
        ).most_common(1)[0][0]
        for process, group in executions.groupby("Process Name")
    }


def test_event_log_has_the_columns_order_ids_and_main_resource_first(simulated):
    _, executions = get_event_log_tables(simulated, ProcessExecutionTypes.ACTUAL)
    assert list(executions.columns) == list(_reference().columns)
    assert executions["Order Identifier"].notna().all()
    assert (executions["Resource 0"] == executions["Main Resource"]).all()


def test_event_log_has_the_resource_types_of_the_input_per_process(simulated):
    _, executions = get_event_log_tables(simulated, ProcessExecutionTypes.ACTUAL)
    simulated_types = _types_per_process(executions)
    reference_types = _types_per_process(_reference())
    shared = simulated_types.keys() & reference_types.keys()
    assert shared
    assert {p: simulated_types[p] for p in shared} == {
        p: reference_types[p] for p in shared
    }


# ---------- E-023 F14 (T-0207): further stationary resources ----------


@pytest.mark.parametrize(
    "process_prefix", ["black_t_shirt_loading_warehouse", "main_part_unloading"]
)
def test_warehouse_steps_list_the_warehouse(simulated, process_prefix):
    process_executions = [
        pe
        for pe in simulated.get_process_executions_list(
            event_type=ProcessExecutionTypes.ACTUAL
        )
        if pe.process.name.startswith(process_prefix)
        or process_prefix
        in (pe.process.external_identifications.get("static_model") or [""])[0]
    ]
    assert process_executions
    for pe in process_executions:
        types = {resource.entity_type.name for resource in pe.get_resources()}
        assert any("arehouse" in name for name in types), types
