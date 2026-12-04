# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the stability matrix of the v2 Simulation (E-025 T-0228).

Each cell (StateModel, Orders, seed, hours) runs in its own process with a hard time box
(``run_cell.py``); the outcome of every cell goes into a Markdown table under
``.local/e025/``. The matrix runs only on request; a smoke test of the runner always runs.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/stability                  # smoke only
    OFACT_MATRIX=t_shirt_small pytest -q ofact/twin/agent_control_v2/tests/stability
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[5]
_T_SHIRT = _ROOT / "projects/t_shirt/models/state"
_BICYCLE = _ROOT / "projects/bicycle_world/scenarios/current/models/state"
_OUT = _ROOT / ".local" / "e025"


def _cells(models, orders, seeds, hours) -> list[dict]:
    return [
        {"model": str(m), "orders": o, "seed": s, "hours": h}
        for m, o, s, h in itertools.product(models, orders, seeds, hours)
    ]


MATRICES = {
    "smoke": _cells([_T_SHIRT / "t_shirt_factory.xlsx"], [1], [1], [1]),
    "t_shirt_small": _cells(
        [
            _T_SHIRT / "t_shirt_factory.xlsx",
            _T_SHIRT / "t_shirt_factory_depth_of_value_creation.xlsx",
        ],
        [1, 3, 5, 10],
        [1, 2, 3, 4, 5],
        [2, 8],
    ),
    # a new Product variant: Feature double print, new Processes and station (T-0233)
    "t_shirt_new_product": _cells(
        [_T_SHIRT / "t_shirt_factory_new_product.xlsx"], [1, 3, 5, 10], [1, 2, 3], [8]
    ),
    "bicycle_small": _cells(
        [_BICYCLE / "bicycle_factory.xlsx"], [1, 3, 5], [1, 2, 3, 4, 5], [6]
    ),
}
TIME_BOX_S = float(os.getenv("OFACT_MATRIX_TIME_BOX", "600"))


def run_cell(cell: dict, time_box: float = TIME_BOX_S) -> dict:
    """Run one cell in its own process; a time box hit gives status ``timeout``."""
    started = time.monotonic()
    command = [
        sys.executable,
        "-m",
        "ofact.twin.agent_control_v2.tests.stability.run_cell",
        json.dumps(cell),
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
        output = completed.stdout
    except subprocess.TimeoutExpired as expired:
        output = (
            (expired.stdout or b"").decode()
            if isinstance(expired.stdout, bytes)
            else (expired.stdout or "")
        )
        progress = [
            line for line in output.splitlines() if line.startswith("PROGRESS ")
        ]
        last = json.loads(progress[-1][9:]) if progress else {}
        return {
            "cell": cell,
            "status": "timeout",
            "wall_s": round(time.monotonic() - started),
            **last,
        }
    results = [line for line in output.splitlines() if line.startswith("RESULT ")]
    if not results:
        return {
            "cell": cell,
            "status": "error",
            "error": (completed.stderr or "no result")[-500:],
            "wall_s": round(time.monotonic() - started),
        }
    result = json.loads(results[-1][7:])
    result["wall_s"] = round(time.monotonic() - started)
    return result


def table(results: list[dict]) -> str:
    """Markdown table of the cell results."""
    lines = [
        "| Model | Orders | Seed | h | Status | Finished | Deferred | Load s | Run s | Detail |",
        "|-------|--------|------|---|--------|----------|----------|--------|-------|--------|",
    ]
    for r in results:
        cell = r["cell"]
        detail = r.get("error") or r.get("not_waiting") or r.get("sim_time") or ""
        if r.get("warnings"):
            detail = "; ".join(r["warnings"])[:120]
        lines.append(
            f"| {Path(cell['model']).stem} | {cell['orders']} | {cell['seed']} | "
            f"{cell['hours']} | {r['status']} | {r.get('orders_finished', r.get('orders_done', '-'))}"
            f"/{r.get('orders_total', r.get('total', '-'))} | {r.get('orders_deferred', '-')} | "
            f"{r.get('load_s', '-')} | {r.get('run_s', '-')} | {str(detail)[:160]} |"
        )
    return "\n".join(lines)


def test_runner_reports_a_finished_small_run():
    result = run_cell(MATRICES["smoke"][0], time_box=300)
    assert result["status"] == "finished", result
    assert result["orders_finished"] == result["orders_total"] == 1


@pytest.mark.skipif(not os.getenv("OFACT_MATRIX"), reason="set OFACT_MATRIX=<name>")
def test_matrix():
    name = os.environ["OFACT_MATRIX"]
    results = [run_cell(cell) for cell in MATRICES[name]]
    _OUT.mkdir(parents=True, exist_ok=True)
    (_OUT / f"{name}.md").write_text(table(results) + "\n")
    (_OUT / f"{name}.json").write_text(json.dumps(results, indent=1, default=str))
    unstable = [r for r in results if r["status"] in ("stalled", "timeout", "error")]
    assert not unstable, f"{len(unstable)} unstable cells, see {_OUT / (name + '.md')}"
