# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests alternative stations and a free step order on the t_shirt model.

The depth model gets the DTG printer as alternative for loading and basic printing (a
second Resource group, the DTG as origin / destination, a White Color buffer at the DTG).
An Order whose shirt is at one printer must not be printed at the other (F28). With label
attaching before or after printing, the shirt is transported to every step (F29).

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_station_alternative.py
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
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.default_scenario import derive_scenario_config
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioEnd
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.deserialization.order_types import OrderType
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact.twin.state_model.process_models import ResourceGroup

_DEPTH = (
    Path(__file__).resolve().parents[4]
    / "projects/t_shirt/models/state/t_shirt_factory_depth_of_value_creation.xlsx"
)


def _static(obj) -> str:
    ids = (getattr(obj, "external_identifications", None) or {}).get("static_model")
    return str(ids[0]).lstrip("_") if ids else ""


def _with_dtg_alternative(orders: int, seed: int):
    random.seed(seed)
    np.random.seed(seed)
    state_model = deserialize_state_model(
        _DEPTH,
        persistence_format="xlsx",
        deserialization_required=True,
        store_state_model=False,
        state_model_generation_settings={
            "order_generation_from_excel": False,
            "customer_generation_from_excel": True,
            "customer_amount": 5,
            "order_amount": orders,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
    )
    processes = {p.name: p for p in state_model.get_value_added_processes()}
    dtg = next(
        r for r in state_model.get_all_resources() if _static(r) == "dtg_printer_ws"
    )
    resource_model = processes[
        "screen printing (basic)"
    ].resource_controller.resource_model
    agv = next(
        e
        for g in resource_model.resource_groups
        for e in g.resources
        if e.name == "Main Part AGV"
    )
    resource_model.resource_groups.append(
        ResourceGroup(
            resources=[dtg.entity_type, agv], main_resources=[dtg.entity_type]
        )
    )
    for name in ("produce black t shirt", "screen printing (basic)"):
        transition_model = processes[name].transition_controller.transition_model
        for places in (
            transition_model.possible_origins,
            transition_model.possible_destinations,
        ):
            if dtg not in places:
                places.append(dtg)
    buffer = next(
        r
        for r in state_model.get_all_resources()
        if _static(r) == "white_color_buffer_s"
    )
    stored_type = next(
        et
        for et, storages in buffer.situated_in.get_storages().items()
        if buffer in storages
    )
    copy = buffer.duplicate(external_name=False)
    copy.name = f"{buffer.name} (dtg)"
    copy.external_identifications = {"static_model": ["_white_color_bufferdtg_s"]}
    copy.situated_in = dtg
    dtg._buffer_stations._storage_places.setdefault(stored_type, []).append(copy)
    StateModelAdaption(state_model)._register_parts(copy, "dtg")
    state_model.add_resource(copy)
    return state_model


def _run(state_model, hours: int = 8):
    config = derive_scenario_config(state_model, "t_shirt", "../state/flex.xlsx")
    config = dataclasses.replace(
        config,
        scenario=dataclasses.replace(
            config.scenario,
            start=datetime(2025, 7, 4, 7),
            end=ScenarioEnd(time_limit=timedelta(hours=hours)),
        ),
    )
    outcome = {}

    def target():
        try:
            outcome["run"] = ScenarioSimulation(config, state_model).run()
        except Exception as error:
            outcome["error"] = error

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(600)
    return outcome


def test_an_order_is_not_split_across_the_alternative_stations():
    state_model = _with_dtg_alternative(orders=40, seed=1)
    outcome = _run(state_model)
    assert "error" not in outcome, outcome.get("error")
    assert all(o.delivery_date_actual for o in state_model.get_orders())
    executions = state_model.get_process_executions_list(
        event_type=ProcessExecutionTypes.ACTUAL
    )
    station = {}
    for execution in executions:
        if execution.process.name in (
            "produce black t shirt",
            "screen printing (basic)",
        ):
            station.setdefault(execution.order, set()).add(
                _static(execution.main_resource)
            )
    assert all(len(stations) == 1 for stations in station.values())
    assert any("dtg_printer_ws" in stations for stations in station.values())


_LABELS = ("label attaching black shirt", "label attaching white shirt")
_PRINTS = ("screen printing (basic)", "direct to garment printing (detailed)")


def _with_free_label_order(state_model):
    processes = {p.name: p for p in state_model.get_value_added_processes()}
    for loading in ("produce black t shirt", "produce white t shirt"):
        processes[loading].predecessors = []
    for label in _LABELS:
        processes[label].successors = [processes["main part unloading"]]
    processes["main part unloading"].predecessors = [
        tuple(processes[name] for name in _PRINTS),
        tuple(processes[name] for name in _LABELS),
    ]
    return state_model


def test_with_a_free_label_order_the_shirt_is_transported_to_each_step():
    state_model = _with_free_label_order(_with_dtg_alternative(orders=10, seed=1))
    outcome = _run(state_model)
    assert "error" not in outcome, outcome.get("error")
    assert all(o.delivery_date_actual for o in state_model.get_orders())
    executions = sorted(
        state_model.get_process_executions_list(
            event_type=ProcessExecutionTypes.ACTUAL
        ),
        key=lambda execution: execution.executed_start_time,
    )
    station = {}
    for execution in executions:
        destination = _static(execution.destination) if execution.destination else ""
        if execution.process.name.startswith("main part transport"):
            station[execution.order] = destination
        elif execution.process.name in _LABELS:
            assert station.get(execution.order) == "label_attacher_ws"
