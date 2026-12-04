# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the runtime benchmark of the fixed v2 t_shirt run (E-019 quality constraint).

The fixed run: ``t_shirt_factory.xlsx``, ``random.seed(42)`` / ``np.random.seed(42)``,
100 generated Orders, scenario ``models/scenarios/t_shirt.yaml`` (end: all Orders
finished). ``run`` measures one run after a warm-up run in the same process;
``snapshot`` copies the current code (before a change); ``ab`` alternates the snapshot
and the current code, each run in its own process, and prints the medians.

Usage example:
    python -m ofact.twin.agent_control_v2.benchmarks.t_shirt_v2_runtime run
    python -m ofact.twin.agent_control_v2.benchmarks.t_shirt_v2_runtime run --profile out.prof
    python -m ofact.twin.agent_control_v2.benchmarks.t_shirt_v2_runtime snapshot /tmp/old
    python -m ofact.twin.agent_control_v2.benchmarks.t_shirt_v2_runtime ab \\
        --old-code-root /tmp/old --runs 5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
# the data always come from the working tree, also when old code runs from a snapshot
_DATA_ROOT = Path(os.environ.get("OFACT_BENCHMARK_DATA_ROOT", _REPO_ROOT))
_T_SHIRT = _DATA_ROOT / "projects" / "t_shirt"
_SNAPSHOT_SUFFIXES = (".py", ".json", ".yaml", ".yml")
_ORDER_AMOUNT = 100
_CUSTOMER_AMOUNT = 20
_SEED = 42


def _simulation():
    """Return the fixed ScenarioSimulation and its StateModel (seeded)."""
    import numpy as np

    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
    from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
    from ofact.twin.repository_services.deserialization.order_types import OrderType

    random.seed(_SEED)
    np.random.seed(_SEED)
    state_model = deserialize_state_model(
        _T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx",
        persistence_format="xlsx",
        state_model_generation_settings={
            "order_generation_from_excel": False,
            "customer_generation_from_excel": True,
            "customer_amount": _CUSTOMER_AMOUNT,
            "order_amount": _ORDER_AMOUNT,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
        deserialization_required=True,
    )
    config = ScenarioConfig.from_file(
        _T_SHIRT / "models" / "scenarios" / "t_shirt.yaml"
    )
    return ScenarioSimulation(config, state_model), state_model


def measure_run(profile_path: str | None = None) -> dict:
    """Run the fixed simulation once after a warm-up run and return its measures.

    Args:
        profile_path: if given, the measured run is profiled and the stats are
            written to this file.

    Returns:
        Wall and CPU seconds, end tick and number of ProcessExecutions.
    """
    if profile_path is None:
        _simulation()[0].run()  # warm-up: imports and caches, not measured
    simulation, state_model = _simulation()
    profiler = None
    if profile_path is not None:
        import cProfile

        profiler = cProfile.Profile()
        profiler.enable()
    cpu_start = time.process_time()
    run = simulation.run()
    cpu_seconds = time.process_time() - cpu_start
    if profiler is not None:
        profiler.disable()
        profiler.dump_stats(profile_path)
    return {
        "wall": run.wall_clock_seconds,
        "cpu": cpu_seconds,
        "end_tick": run.end_tick,
        "process_executions": len(state_model.get_process_executions_list()),
    }


def _measure_in_process(code_root: Path) -> dict:
    """Measure one run in a fresh interpreter that imports ``ofact`` from code_root."""
    command = [
        sys.executable,
        "-c",
        "import json, sys; sys.path.insert(0, sys.argv[1]); "
        "from ofact.twin.agent_control_v2.benchmarks import t_shirt_v2_runtime as b; "
        "print('RESULT ' + json.dumps(b.measure_run()))",
        str(code_root),
    ]
    environment = {**os.environ, "OFACT_BENCHMARK_DATA_ROOT": str(_REPO_ROOT)}
    output = subprocess.run(
        command,
        cwd=_REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    line = next(row for row in output.splitlines() if row.startswith("RESULT "))
    return json.loads(line[len("RESULT ") :])


def snapshot(target: Path) -> int:
    """Copy the source of the ``ofact`` package (code and config, no data) to target.

    Take the snapshot before a change; ``ab`` then runs it as the old code.

    Args:
        target: directory that receives ``ofact/``; must not exist yet.

    Returns:
        Number of copied files.
    """
    source = _REPO_ROOT / "ofact"
    copied = 0
    for path in source.rglob("*"):
        if path.suffix in _SNAPSHOT_SUFFIXES and "__pycache__" not in path.parts:
            destination = target / "ofact" / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            copied += 1
    return copied


def compare(old_code_root: Path, runs: int) -> dict:
    """Alternate old and new code, each run in its own process.

    Args:
        old_code_root: directory that contains the old ``ofact`` package.
        runs: number of runs per variant.

    Returns:
        Per variant the CPU seconds of each run, the median and the spread, and
        whether the new median stays within median(old) + spread(old).
    """
    results: dict[str, list[dict]] = {"old": [], "new": []}
    for _ in range(runs):
        results["old"].append(_measure_in_process(old_code_root))
        results["new"].append(_measure_in_process(_REPO_ROOT))
    summary = {}
    for name, measures in results.items():
        cpu = [measure["cpu"] for measure in measures]
        summary[name] = {
            "cpu": cpu,
            "median": statistics.median(cpu),
            "spread": max(cpu) - min(cpu),
            "end_ticks": sorted({measure["end_tick"] for measure in measures}),
        }
    limit = summary["old"]["median"] + summary["old"]["spread"]
    summary["not_slower"] = summary["new"]["median"] <= limit
    return summary


def main() -> None:
    """Command line entry: ``run``, ``snapshot`` or ``ab``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="measure one run (after warm-up)")
    run_parser.add_argument("--profile", help="write cProfile stats to this file")
    snapshot_parser = commands.add_parser("snapshot", help="copy the current code")
    snapshot_parser.add_argument("target", type=Path)
    ab_parser = commands.add_parser("ab", help="alternate old and new code")
    ab_parser.add_argument("--old-code-root", required=True, type=Path)
    ab_parser.add_argument("--runs", type=int, default=5)
    arguments = parser.parse_args()
    if arguments.command == "run":
        print(json.dumps(measure_run(arguments.profile)))
    elif arguments.command == "snapshot":
        print(f"{snapshot(arguments.target)} files copied to {arguments.target}")
    else:
        print(json.dumps(compare(arguments.old_code_root, arguments.runs), indent=2))


if __name__ == "__main__":
    main()
