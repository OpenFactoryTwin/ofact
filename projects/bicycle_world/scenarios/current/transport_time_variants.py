# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file runs the bicycle_world v2 scenario with variants of the transport times.

The process time model of every transport process (a Process that moves parts between
two stationary resources) is replaced by the chosen variant; route planning (ADR 0062)
can be switched on. The run is written as Object-Centric Event Log (``executions.xlsx``
and ``orders.xlsx``) to ``results/transport_variants/<variant>[_routed]/``.

Variants of ``--transport_time``:
    model            process time models of the StateModel (distance / speed)
    model:SIGMA      as model, factor drawn from Normal(1, SIGMA), e.g. model:0.2
    fixed:S          S seconds per transport, e.g. fixed:30
    normal:MU,SIGMA  Normal(MU, SIGMA) seconds, at least 1 s, e.g. normal:30,10

Planning uses the expected value of the variant; the execution draws the duration of
every transport (the v2 engine otherwise executes the expected value, so a spread would
have no effect). With route planning a routed transport takes its duration from the
route instead.

Example:
    python projects/bicycle_world/scenarios/current/transport_time_variants.py \
        --transport_time normal:30,10 --route_planning
"""

import argparse
import itertools
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.serialization.event_log import write_event_log
from ofact.twin.state_model.entities import StationaryResource
from ofact.twin.state_model.processes import TransitionController
from projects.bicycle_world.scenarios.current.main_v2 import (
    _DELIVERY_SLOTS,
    build_scenario,
    create_state_model,
)
from projects.bicycle_world.settings import PROJECT_PATH

_RESULTS = Path(PROJECT_PATH, "scenarios/current/results/transport_variants")


def transport_processes(state_model: Any) -> list[Any]:
    """Return the Processes that move parts between two stationary resources.

    Args:
        state_model: The StateModel.

    Returns:
        Processes with at least one origin / destination pair of type TRANSPORT.
    """
    found = []
    for process in state_model.get_all_processes():
        origins = [
            r
            for r in process.get_possible_origins()
            if isinstance(r, StationaryResource)
        ]
        destinations = [
            r
            for r in process.get_possible_destinations()
            if isinstance(r, StationaryResource)
        ]
        for origin, destination in itertools.product(origins, destinations):
            transition_type = process.transition_controller.get_transition_type(
                origin, destination
            )
            if transition_type == TransitionController.Types.TRANSPORT:
                found.append(process)
                break
    return found


def parse_variant(text: str) -> tuple[str, list[float]]:
    """Split ``kind[:a[,b]]`` into kind and numbers, e.g. ``normal:30,10``.

    Args:
        text: The value of ``--transport_time``.

    Returns:
        ``(kind, numbers)``.

    Raises:
        ValueError: Unknown kind or wrong number of values.
    """
    kind, _, values = text.partition(":")
    numbers = [float(v) for v in values.split(",")] if values else []
    expected = {"model": (0, 1), "fixed": (1,), "normal": (2,)}
    if kind not in expected or len(numbers) not in expected[kind]:
        raise ValueError(
            f"--transport_time {text!r}: use model, model:SIGMA, fixed:S or "
            "normal:MU,SIGMA"
        )
    return kind, numbers


def apply_variant(processes: list[Any], kind: str, numbers: list[float]) -> None:
    """Give every transport process its own process time model of the variant.

    Args:
        processes: The transport processes.
        kind: ``model``, ``fixed`` or ``normal``.
        numbers: Parameters of the variant (see module docstring).
    """
    for process in processes:
        controller = process.lead_time_controller.copy()
        model = controller._process_time_model
        if kind == "model":
            if numbers:
                model.sigma = numbers[0]  # relative spread of the distance factor
        else:
            mean = numbers[0]
            sigma = numbers[1] if kind == "normal" else 0.0
            _set_seconds(model, mean, sigma)
        process.lead_time_controller = controller


def _set_seconds(model: Any, mean: float, sigma: float) -> None:
    """Replace the lead times of the model by Normal(mean, sigma) seconds (>= 1)."""

    def expected(*args, **kwargs) -> float:
        return mean

    def drawn(*args, **kwargs) -> float:
        return max(1.0, float(np.random.normal(mean, sigma))) if sigma else mean

    model.get_expected_process_lead_time = expected
    model.get_estimated_process_lead_time = expected
    model.get_process_lead_time = drawn


class DrawnTransportDuration:
    """Duration model of the engine: transports drawn, other processes expected."""

    def __init__(self, simulation: ScenarioSimulation, processes: list[Any]) -> None:
        self._clock = simulation.clock
        self._transports = {id(process) for process in processes}

    def ticks(self, process_execution: Any) -> int:
        """Return the duration of the plan-PE in ticks.

        Args:
            process_execution: The plan-PE the engine starts.

        Returns:
            A drawn duration for a transport, else the expected duration.
        """
        if id(process_execution.process) in self._transports:
            seconds = process_execution.get_process_lead_time(
                ignore_specified_times=True
            )
        else:
            seconds = process_execution.get_expected_process_lead_time()
        return self._clock.to_ticks(timedelta(seconds=seconds))


def _target_dir(label: str) -> Path:
    target = _RESULTS / label
    number = 2
    while target.exists():
        target = _RESULTS / f"{label}_{number}"
        number += 1
    return target


def main(
    transport_time: str = "model",
    route_planning: bool = False,
    start_time_simulation: datetime = datetime(2025, 7, 4, 7),
    work_in_process: int = 15,
    simulation_hours: float = 12,
    factory_file: str = "base_wo_material_supply",
    order_amount: int = 20,
    seed: int = 42,
) -> Optional[Path]:
    """Run one variant and write its event log.

    Args:
        transport_time: Variant of the transport times (see module docstring).
        route_planning: Plan the routes of the active moving resources.
        start_time_simulation: Simulation start.
        work_in_process: CONWIP target.
        simulation_hours: Time limit of the run.
        factory_file: StateModel file name without extension.
        order_amount: Number of Orders.
        seed: Seed of ``random`` and ``numpy``.

    Returns:
        The folder with ``executions.xlsx`` and ``orders.xlsx``.
    """
    kind, numbers = parse_variant(transport_time)
    random.seed(seed)
    np.random.seed(seed)

    state_model = create_state_model(factory_file, order_amount)
    for index, order in enumerate(state_model.get_orders()):
        delivery_date = _DELIVERY_SLOTS[index % len(_DELIVERY_SLOTS)]
        order.order_date = delivery_date - timedelta(days=1)
        order.delivery_date_planned = delivery_date

    processes = transport_processes(state_model)
    print(f"Transport processes: {sorted(p.name for p in processes)}")
    apply_variant(processes, kind, numbers)

    config = build_scenario(
        state_model,
        factory_file,
        start_time_simulation,
        work_in_process,
        simulation_hours,
        route_planning,
    )
    simulation = ScenarioSimulation(config, state_model)
    simulation.build()
    # the engine executes expected durations by default; transports are drawn here
    simulation.change_handler.engine._duration = DrawnTransportDuration(
        simulation, processes
    )

    wall_start = time.perf_counter()
    run = simulation.run()
    print(f"Run time [s]            : {time.perf_counter() - wall_start:.1f}")
    for warning in run.warnings:
        print(f"WARNING: {warning}")
    for key, value in run.kpis().items():
        print(f"{key:24}: {value}")

    label = transport_time.replace(":", "-").replace(",", "-")
    target = _target_dir(f"{label}{'_routed' if route_planning else ''}")
    _, executions_file, _ = write_event_log(state_model, target)
    print(f"Event log saved → {executions_file}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run bicycle_world v2 with variants of the transport times"
    )
    parser.add_argument(
        "--transport_time",
        default="model",
        help="model | model:SIGMA | fixed:S | normal:MU,SIGMA",
    )
    parser.add_argument("--route_planning", action="store_true")
    parser.add_argument(
        "--start_time_simulation",
        type=datetime.fromisoformat,
        default=datetime(2025, 7, 4, 7),
    )
    parser.add_argument("--work_in_process", type=int, default=15)
    parser.add_argument("--simulation_hours", type=float, default=12)
    parser.add_argument("--factory_file", type=str, default="base_wo_material_supply")
    parser.add_argument("--order_amount", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    main(**vars(arguments))
