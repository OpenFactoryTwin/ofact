# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the v2 benchmark of the t_shirt project (E-016 T-0112).

It runs the t_shirt scenario on the v2 in-process runtime (``models/scenarios/t_shirt.yaml``)
and reports the KPIs, the wall clock per order, the agent messages per order and
optionally the top hotspots (cProfile). The v1 comparison was removed with the v1
run of t_shirt (E-022 T-0186).

The StateModel is built once (``--state-model`` xlsx = 20 orders generated with seed
42, or the stored pkl) with the order dates of ``main_v2.generate_date_list``. The run
ends at the time limit (``--hours``, default 10) or earlier once nothing is left to
simulate.

Example:
    python projects/t_shirt/benchmark_v2.py --wip 4
    python projects/t_shirt/benchmark_v2.py --profile
"""

import argparse
import cProfile
import dataclasses
import io
import pstats
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np
import spade.container

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.twin.agent_control_v2.config.scenario_config import (
    ScenarioConfig,
    ScenarioEnd,
)
from ofact.twin.agent_control_v2.simulate import (
    ScenarioSimulation,
    main_part_lead_times,
)
from ofact.twin.repository_services.deserialization.order_types import OrderType

_START = datetime(2025, 7, 4, 7)
_ORDER_AMOUNT = 20
_SEED = 42
SCENARIO = Path(__file__).parent / "models/scenarios/t_shirt.yaml"
STATE_MODELS = {
    "xlsx": Path(__file__).parent / "models/state/t_shirt_factory.xlsx",
    "pkl": Path(__file__).parent / "models/state/t_shirt_factory.pkl",
}
_ORIGINAL_SEND = spade.container.Container.send


def prepare_state_model(source: str) -> Any:
    """Build the StateModel the benchmark starts from.

    Seed 42, 20 generated orders (xlsx only) and the order dates of
    ``main_v2.generate_date_list``. The model files are not written.

    Args:
        source: ``xlsx`` (generate orders) or ``pkl`` (stored StateModel).

    Returns:
        The StateModel.
    """
    from projects.t_shirt.main_v2 import generate_date_list

    random.seed(_SEED)
    np.random.seed(_SEED)
    if source == "xlsx":
        state_model = deserialize_state_model(
            STATE_MODELS["xlsx"],
            persistence_format="xlsx",
            state_model_generation_settings={
                "order_generation_from_excel": False,
                "customer_generation_from_excel": True,
                "customer_amount": 5,
                "order_amount": _ORDER_AMOUNT,
                "order_type": OrderType.PRODUCT_CONFIGURATOR,
            },
            store_state_model=False,
        )
    else:
        state_model = load_state_model(STATE_MODELS["pkl"])
    date_list = generate_date_list(_ORDER_AMOUNT)
    for order, delivery_date in zip(state_model.get_orders(), date_list):
        order.order_date = delivery_date - timedelta(days=1)
        order.delivery_date_planned = delivery_date
    return state_model


def load_state_model(path: Path) -> Any:
    """Load a pickled StateModel.

    Args:
        path: pkl file.

    Returns:
        The StateModel.
    """
    return deserialize_state_model(
        path,
        persistence_format="pkl",
        deserialization_required=False,
        store_state_model=False,
    )


def _count_messages() -> dict:
    """Count the messages the agents send (in-process delivery via the container)."""
    count = {"messages": 0}

    async def counting_send(self, msg, behaviour):
        count["messages"] += 1
        return await _ORIGINAL_SEND(self, msg, behaviour)

    spade.container.Container.send = counting_send
    return count


def _simulated_seconds(state_model: Any) -> Optional[int]:
    """Simulated time from the start to the end of the last actual-PE.

    The runtime jumps over idle time, so the end tick may be the time limit;
    the last actual-PE is the comparable end.
    """
    from ofact.twin.state_model.processes import ProcessExecution

    ends = [
        pe.executed_end_time
        for pe in state_model.get_process_executions_list()
        if pe.event_type == ProcessExecution.EventTypes.ACTUAL
    ]
    return round((max(ends) - _START).total_seconds()) if ends else None


def _lead_time_kpis(state_model: Any) -> dict:
    seconds = [t.total_seconds() for t in main_part_lead_times(state_model).values()]
    return {
        "main_parts": len(seconds),
        "mean_lead_time_s": sum(seconds) / len(seconds) if seconds else None,
        "max_lead_time_s": max(seconds) if seconds else None,
    }


def run(hours: float, wip: int, profile: bool, state_model: Any) -> dict:
    """Run the v2 scenario once and return KPIs, messages per order and hotspots.

    Args:
        hours: time limit.
        wip: CONWIP target.
        profile: add the top hotspots (cProfile).
        state_model: StateModel to simulate.
    """
    config = ScenarioConfig.from_file(SCENARIO)
    criterion = dataclasses.replace(config.release.criterion, target_con_wip=wip)
    end = ScenarioEnd(time_limit=timedelta(hours=hours))
    config = dataclasses.replace(
        config,
        release=dataclasses.replace(config.release, criterion=criterion),
        scenario=dataclasses.replace(config.scenario, end=end),
    )
    count = _count_messages()
    profiler = cProfile.Profile() if profile else None
    if profiler:
        profiler.enable()
    result = ScenarioSimulation(config, state_model).run()
    if profiler:
        profiler.disable()
    kpis = result.kpis()
    finished = max(kpis["orders_finished"], 1)
    report = {
        "orders": len(list(state_model.get_orders())),
        "order_agents": kpis["order_agents"],
        "orders_finished": kpis["orders_finished"],
        **_lead_time_kpis(state_model),
        "simulated_s": _simulated_seconds(state_model),
        "wall_clock_s": kpis["wall_clock_s"],
        "wall_clock_per_order_s": round(kpis["wall_clock_s"] / finished, 3),
        "messages": count["messages"],
        "messages_per_order": round(count["messages"] / finished, 1),
    }
    if profiler:
        out = io.StringIO()
        pstats.Stats(profiler, stream=out).sort_stats("tottime").print_stats(10)
        report["hotspots"] = out.getvalue()
    return report


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hours", type=float, default=10.0, help="time limit")
    parser.add_argument("--wip", type=int, default=4)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--state-model", choices=tuple(STATE_MODELS), default="xlsx")
    args = parser.parse_args()
    state_model = prepare_state_model(args.state_model)
    report = run(args.hours, args.wip, args.profile, state_model)
    hotspots = report.pop("hotspots", None)
    for key, value in report.items():
        print(f"{key:24}: {value}")
    if hotspots:
        print(hotspots)


if __name__ == "__main__":
    main()
