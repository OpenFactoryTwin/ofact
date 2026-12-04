# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the performance benchmark of the v2 Simulation (E-026 T-0242).

One run of the t_shirt factory with generated Orders (seed, start 07:00, end when all
Orders are finished; release rule of the project scenario ``t_shirt.yaml``, or with
``--release immediate`` all Orders at once as stress case) in its own time-boxed process: wall time per phase, counters of the
agent system (messages, enqueues, FSM steps, CFP evaluations, refusals, behaviours added)
and the KPIs. A fixed pure Python loop before and after the run (mean,
``calibration_s``) measures the speed of the machine at the time of the run; ``run_per_calibration`` compares runs on a throttled or
busy machine. The KPIs are compared with a reference in ``.local/e026/`` that later
optimisations must keep equal; the first run (or ``--update-reference``) stores it.

Usage example:
    python -m ofact.twin.agent_control_v2.tests.stability.benchmark
    python -m ofact.twin.agent_control_v2.tests.stability.benchmark --orders 10 \
        --profile .local/e026/run.prof
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[5]
_MODEL = _ROOT / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
# the release rule of the project scenario (CONWIP 4), the benchmark default (T-0257)
_SCENARIO = _ROOT / "projects/t_shirt/models/scenarios/t_shirt.yaml"
RELEASES = ("project", "immediate")
_OUT = _ROOT / ".local" / "e026"
TIME_BOX_S = float(os.getenv("OFACT_BENCHMARK_TIME_BOX", "900"))
START = datetime(2025, 7, 4, 7)


def _install_counters(counters: collections.Counter) -> None:
    """Count agent system events by wrapping the SPADE / v2 entry points."""
    import spade.agent
    import spade.behaviour

    from ofact.twin.agent_control_v2.agents.basic import DigitalTwinAgent
    from ofact.twin.agent_control_v2.behaviours.resource import ResourceCFPResponder

    dispatch = DigitalTwinAgent.dispatch

    def counted_dispatch(self, msg):
        tasks = dispatch(self, msg)
        counters["messages"] += 1
        counters["enqueues"] += len(tasks)
        return tasks

    DigitalTwinAgent.dispatch = counted_dispatch

    add_behaviour = spade.agent.Agent.add_behaviour

    def counted_add_behaviour(self, *args, **kwargs):
        counters["behaviours_added"] += 1
        return add_behaviour(self, *args, **kwargs)

    spade.agent.Agent.add_behaviour = counted_add_behaviour

    set_agent = spade.behaviour.State.set_agent

    def counted_set_agent(self, agent):
        counters["fsm_state_setups"] += 1
        return set_agent(self, agent)

    spade.behaviour.State.set_agent = counted_set_agent

    evaluate = ResourceCFPResponder.eval_cfp_fn

    def counted_evaluate(self, cfp):
        result = evaluate(self, cfp)
        counters["cfp_evaluations"] += 1
        if result is False:
            counters["refusals"] += 1
        return result

    ResourceCFPResponder.eval_cfp_fn = counted_evaluate


def calibration_seconds(iterations: int = 5_000_000) -> float:
    """Time of a fixed pure Python loop: the speed of this machine right now."""
    started = time.perf_counter()
    total = 0
    for value in range(iterations):
        total += value
    return round(time.perf_counter() - started, 3)


def kpis(state_model) -> dict:
    """KPIs of a finished run and a fingerprint of all delivery times."""
    from ofact.planning_services.scenario_analytics.scenario_kpis import (
        get_delivery_reliability,
    )
    from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

    orders = state_model.get_orders()
    delivered = [o for o in orders if o.delivery_date_actual]
    lead_times = [
        (o.delivery_date_actual - o.release_date_actual).total_seconds()
        for o in delivered
        if o.release_date_actual
    ]
    deliveries = sorted(
        (o.identification, o.delivery_date_actual.isoformat()) for o in delivered
    )
    actuals = state_model.get_process_executions_list(
        event_type=ProcessExecutionTypes.ACTUAL
    )
    return {
        "orders_total": len(orders),
        "orders_finished": len(delivered),
        "delivery_reliability": round(get_delivery_reliability(state_model), 4),
        "lead_time_mean_s": round(sum(lead_times) / len(lead_times), 1)
        if lead_times
        else None,
        "lead_time_max_s": max(lead_times, default=None),
        "last_delivery": max((d for _, d in deliveries), default=None),
        "actual_process_executions": len(actuals),
        "fingerprint": hashlib.sha256(json.dumps(deliveries).encode()).hexdigest()[:16],
    }


def run(
    orders: int,
    seed: int,
    counters_on: bool,
    profile: str | None,
    release: str = "project",
) -> dict:
    """One benchmark run in this process; returns times, counters and KPIs.

    Args:
        release: ``project`` = release rule of the t_shirt project scenario (CONWIP),
            ``immediate`` = the derived default (all Orders at once, stress case).
    """
    import numpy as np

    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )
    from ofact.twin.agent_control_v2.config.default_scenario import (
        derive_scenario_config,
    )
    from ofact.twin.agent_control_v2.config.scenario_config import (
        ScenarioConfig,
        ScenarioEnd,
    )
    from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
    from ofact.twin.repository_services.deserialization.order_types import OrderType

    counters = collections.Counter()
    if counters_on:
        _install_counters(counters)
    calibration = calibration_seconds()
    random.seed(seed)
    np.random.seed(seed)
    started = time.perf_counter()
    state_model = deserialize_state_model(
        _MODEL,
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
    loaded = time.perf_counter()
    config = derive_scenario_config(state_model, "t_shirt", "../state/benchmark.xlsx")
    config = dataclasses.replace(
        config,
        scenario=dataclasses.replace(
            config.scenario, start=START, end=ScenarioEnd(all_orders_finished=True)
        ),
    )
    if release == "project":
        config = dataclasses.replace(
            config, release=ScenarioConfig.from_file(str(_SCENARIO)).release
        )
    simulation = ScenarioSimulation(config, state_model).build()
    built = time.perf_counter()
    profiler = None
    if profile:
        import cProfile

        profiler = cProfile.Profile()
        profiler.enable()
    outcome = simulation.run()
    if profiler is not None:
        profiler.disable()
        Path(profile).parent.mkdir(parents=True, exist_ok=True)
        profiler.dump_stats(profile)
    finished = time.perf_counter()
    calibration = round((calibration + calibration_seconds()) / 2, 3)
    return {
        "orders": orders,
        "seed": seed,
        "release": release,
        "counters_on": counters_on,
        "load_s": round(loaded - started, 2),
        "build_s": round(built - loaded, 2),
        "run_s": round(finished - built, 2),
        "calibration_s": calibration,
        "run_per_calibration": round((finished - built) / calibration, 1),
        "warnings": len(outcome.warnings),
        "counters": dict(counters),
        "kpis": kpis(state_model),
    }


def run_in_process(
    orders: int,
    seed: int,
    counters_on: bool = True,
    profile: str | None = None,
    time_box: float = TIME_BOX_S,
    release: str = "project",
) -> dict:
    """Run the benchmark in its own process; a time box hit gives ``timeout``."""
    command = [
        sys.executable,
        "-m",
        "ofact.twin.agent_control_v2.tests.stability.benchmark",
        "--child",
        json.dumps(
            {
                "orders": orders,
                "seed": seed,
                "counters_on": counters_on,
                "profile": profile,
                "release": release,
            }
        ),
    ]
    environment = dict(os.environ, PYTHONPATH=f"{_ROOT}:{_ROOT / 'ofact_ui'}")
    try:
        completed = subprocess.run(
            command,
            cwd=_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=time_box,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "time_box_s": time_box}
    results = [
        line for line in completed.stdout.splitlines() if line.startswith("RESULT ")
    ]
    if not results:
        return {"status": "error", "error": (completed.stderr or "no result")[-800:]}
    return {"status": "finished", **json.loads(results[-1][7:])}


def compare(result: dict, reference: dict) -> list[str]:
    """KPI names whose value differs from the reference."""
    return [
        name
        for name, value in result["kpis"].items()
        if reference["kpis"].get(name) != value
    ]


def table(result: dict, differences: list[str] | None) -> str:
    """Markdown table of one benchmark result."""
    lines = ["| Measure | Value |", "|---------|-------|"]
    names = ("orders", "seed", "release", "load_s", "build_s", "run_s")
    names += ("calibration_s", "run_per_calibration", "warnings")
    for name in names:
        lines.append(f"| {name} | {result.get(name)} |")
    for name, value in sorted(result.get("counters", {}).items()):
        lines.append(f"| {name} | {value} |")
    for name, value in result.get("kpis", {}).items():
        lines.append(f"| kpi {name} | {value} |")
    verdict = (
        "no reference (stored)"
        if differences is None
        else ("equal" if not differences else f"DIFFERENT: {', '.join(differences)}")
    )
    lines.append(f"| KPIs vs. reference | {verdict} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns the exit code (1 if the KPIs differ)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--orders", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--release", choices=RELEASES, default="project")
    parser.add_argument("--no-counters", action="store_true")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--update-reference", action="store_true")
    parser.add_argument("--child", default=None, help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.child:
        import warnings

        warnings.simplefilter("ignore")
        result = run(**json.loads(arguments.child))
        print("RESULT " + json.dumps(result, default=str), flush=True)
        os._exit(0)
    result = run_in_process(
        arguments.orders,
        arguments.seed,
        counters_on=not arguments.no_counters,
        profile=arguments.profile,
        release=arguments.release,
    )
    if result["status"] != "finished":
        print(json.dumps(result, indent=1))
        return 1
    _OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"{arguments.orders}_{arguments.seed}"
    if arguments.release != "immediate":
        suffix += f"_{arguments.release}"
    reference_file = _OUT / f"reference_{suffix}.json"
    differences = None
    if reference_file.exists() and not arguments.update_reference:
        differences = compare(result, json.loads(reference_file.read_text()))
    else:
        reference_file.write_text(json.dumps(result, indent=1))
    report = table(result, differences)
    (_OUT / f"last_{suffix}.md").write_text(report + "\n")
    print(report)
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
