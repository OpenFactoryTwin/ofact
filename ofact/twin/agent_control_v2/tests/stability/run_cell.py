# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file runs one cell of the stability matrix in its own process (E-025 T-0228).

A cell is a StateModel file, an Order amount, a seed and a horizon. The Agent Model is
derived from the StateModel. Every 5 s a ``PROGRESS`` line is printed; the run ends with
one ``RESULT`` line (JSON): finished / deferred / open / stalled / error.

Usage example:
    python -m ofact.twin.agent_control_v2.tests.stability.run_cell \
        '{"model": "projects/t_shirt/models/state/t_shirt_factory.xlsx",
          "orders": 3, "seed": 1, "hours": 2}'
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

STALL_SECONDS = float(os.getenv("OFACT_MATRIX_STALL", "60"))


def _emit(kind: str, data: dict) -> None:
    print(f"{kind} {json.dumps(data, default=str)}", flush=True)


def run(cell: dict) -> dict:
    """Run one cell; return its result (also on errors and stalls)."""
    import numpy as np

    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )
    from ofact.twin.agent_control_v2.config.default_scenario import (
        derive_scenario_config,
    )
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioEnd
    from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
    from ofact.twin.repository_services.deserialization.order_types import OrderType

    result = {"cell": cell}
    started = time.monotonic()
    random.seed(cell["seed"])
    np.random.seed(cell["seed"])
    model = Path(cell["model"])
    state_model = deserialize_state_model(
        model,
        persistence_format="xlsx",
        deserialization_required=True,
        state_model_generation_settings={
            "order_generation_from_excel": False,
            "customer_generation_from_excel": True,
            "customer_amount": max(1, min(5, cell["orders"])),
            "order_amount": cell["orders"],
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
    )
    result["load_s"] = round(time.monotonic() - started, 1)
    config = derive_scenario_config(state_model, model.stem, f"../state/{model.name}")
    config = dataclasses.replace(
        config,
        scenario=dataclasses.replace(
            config.scenario,
            # a fixed start: results must not depend on the wall clock (shift plans)
            start=datetime.fromisoformat(cell.get("start", "2025-07-04T07:00")),
            end=ScenarioEnd(time_limit=timedelta(hours=float(cell["hours"]))),
        ),
    )
    simulation = ScenarioSimulation(config, state_model)
    outcome: dict = {}

    def target():
        try:
            outcome["run"] = simulation.run()
        except BaseException as error:  # reported as the cell's error
            outcome["error"] = f"{type(error).__name__}: {error}"
            outcome["trace"] = traceback.format_exc()[-1500:]

    run_started = time.monotonic()
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    last_tick, last_change = None, time.monotonic()
    while thread.is_alive():
        thread.join(5)
        clock = simulation.clock
        if clock is None or not thread.is_alive():
            continue
        tick = clock.current_tick
        if tick != last_tick:
            last_tick, last_change = tick, time.monotonic()
        orders = state_model.get_orders()
        done = sum(1 for o in orders if o.delivery_date_actual is not None)
        _emit(
            "PROGRESS",
            {
                "sim_time": clock.to_datetime(tick),
                "orders_done": done,
                "total": len(orders),
            },
        )
        if time.monotonic() - last_change > STALL_SECONDS:
            result.update(
                status="stalled",
                sim_time=clock.to_datetime(tick),
                not_waiting=sorted(clock._clients - set(clock._waiting)),
                orders_done=done,
                orders_total=len(orders),
            )
            result["run_s"] = round(time.monotonic() - run_started, 1)
            return result
    result["run_s"] = round(time.monotonic() - run_started, 1)
    if "error" in outcome:
        result.update(status="error", error=outcome["error"], trace=outcome["trace"])
        return result
    scenario_run = outcome["run"]
    kpis = scenario_run.kpis()
    total = len(state_model.get_orders())
    finished = sum(1 for o in state_model.get_orders() if o.delivery_date_actual)
    deferred = kpis.get("orders_deferred", 0)
    status = (
        "finished"
        if finished == total
        else "deferred"
        if finished + deferred == total
        else "open"
    )
    result.update(
        status=status,
        orders_total=total,
        orders_finished=finished,
        orders_deferred=deferred,
        mean_lead_time_s=kpis.get("mean_lead_time_s"),
        sim_end=simulation.clock.to_datetime(scenario_run.end_tick)
        if scenario_run.end_tick >= 0
        else None,
        warnings=scenario_run.warnings[:5],
    )
    return result


if __name__ == "__main__":
    try:
        _emit("RESULT", run(json.loads(sys.argv[1])))
    except BaseException as error:  # e.g. the model does not load
        _emit(
            "RESULT",
            {
                "cell": json.loads(sys.argv[1]),
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc()[-1500:],
            },
        )
    sys.stdout.flush()
    os._exit(0)  # do not wait for agent threads
