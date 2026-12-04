# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file verifies a proposal by Simulation: base and variant of a column (T-0222).

A request names a finished simulation column and an adaption (kind + parameters). The
check runs the column's parameters twice with the same seed — once as is, once with the
proposal applied to a freshly loaded scratch copy — and compares the KPIs (T-0217
``facts.compare``). The current StateModel and the project files are never changed. The
run starts only when the user confirms the request (Factotum card).

Usage example:
    request = variant_request("S1", "new_resource", {"template": "dtg_printer_ws"})
    check_id = start_check(request)          # after the user's go
    check_status(check_id)                   # {"status": "running", "progress": "..."}
"""

from __future__ import annotations

import random
import threading
import uuid
from typing import Any, Optional

from ofact_ui.modules.analytics.callbacks import column_results, progress, runtime

CHECKS: dict[str, dict[str, Any]] = {}  # check id → status, stage, result / error
_SEED = 42


def _column(label: str) -> tuple[str, dict]:
    """Prefix and COLUMN_INFO of the column shown as ``label``."""
    labels = column_results._labels(column_results._prefixes())
    for prefix, shown in labels.items():
        if shown == label:
            return prefix, runtime.COLUMN_INFO.get(prefix, {})
    raise ValueError(f"unknown column '{label}'")


def variant_request(column: str, kind: str, parameters: dict) -> dict:
    """A validated request to verify an adaption on ``column`` (nothing runs yet).

    Raises:
        ValueError: the column is not a finished simulation of a saved StateModel, or
            the adaption is invalid there.
    """
    from ofact.planning_services.assistant.adaption import (
        propose_adaption,
    )
    from ofact_ui.modules.shared import current_state_model

    prefix, info = _column(column)
    if prefix not in runtime.STATE_MODELS:
        raise ValueError(f"column '{column}' has no results yet")
    if info.get("mode") != "simulation" or "params" not in info:
        raise ValueError(
            f"column '{column}' is no simulation run; only simulation columns can be "
            "repeated with a variant"
        )
    if info["params"].get("factory_file") == current_state_model.CURRENT_MODEL_OPTION:
        raise ValueError(
            f"column '{column}' runs the unsaved current StateModel; save it as a file "
            "first so base and variant can be loaded alike"
        )
    adaption = propose_adaption(runtime.STATE_MODELS[prefix], kind, parameters)
    return {
        "kind": "simulate_variant",
        "column": column,
        "adaption": adaption.to_dict(),
    }


def _run(info: dict, stage: str, adaption: Optional[dict]):
    """One seeded run of the column's parameters; the variant applies the adaption."""
    import numpy as np

    from ofact.planning_services.scenario_generation.adaption_proposals import (
        proposal_from_dict,
    )
    from ofact.planning_services.scenario_generation.state_model_adaption import (
        StateModelAdaption,
    )
    from ofact_ui.modules.analytics.callbacks.simulation import run_v2_simulation

    def adapt(state_model, config):
        proposal = proposal_from_dict(adaption)
        findings = proposal.validate(state_model)
        if findings:
            raise ValueError("; ".join(findings))
        proposal.apply(StateModelAdaption(state_model))
        return proposal.agent_model_update(config)

    random.seed(_SEED)
    np.random.seed(_SEED)
    params = dict(info["params"], prefix=f"factotum-check-{stage}")
    state_model, warnings = run_v2_simulation(
        params, info["scenario_path"], adapt=adapt if adaption else None
    )
    return state_model, warnings


def run_check(request: dict, on_stage=None) -> dict:
    """Run base and variant of a request synchronously; return the comparison.

    Args:
        request: From ``variant_request``.
        on_stage: Optional callback with ``"base"`` / ``"variant"`` when a run starts.
    """
    from ofact.planning_services.scenario_analytics import facts

    _, info = _column(request["column"])
    runs = {}
    for stage, adaption in (("base", None), ("variant", request["adaption"])):
        if on_stage is not None:
            on_stage(stage)
        runs[stage] = _run(info, stage, adaption)
    return {
        "comparison": facts.compare(runs["base"][0], runs["variant"][0]),
        "warnings": runs["base"][1] + runs["variant"][1],
    }


def start_check(request: dict) -> str:
    """Start the check in the background (after the user's go); return its id."""
    check_id = uuid.uuid4().hex[:8]
    entry = {"status": "running", "stage": "base", "request": request}
    CHECKS[check_id] = entry

    def work():
        try:
            entry["result"] = run_check(
                request, on_stage=lambda stage: entry.__setitem__("stage", stage)
            )
            entry["status"] = "done"
        except Exception as error:  # reported in the chat, never hidden
            entry["error"] = f"{type(error).__name__}: {error}"
            entry["status"] = "failed"

    threading.Thread(target=work, daemon=True).start()
    return check_id


def check_status(check_id: str) -> dict:
    """Status of a check: running (with progress), done (result) or failed (error)."""
    entry = CHECKS.get(check_id)
    if entry is None:
        return {"status": "unknown"}
    status = {"status": entry["status"], "stage": entry.get("stage")}
    if entry["status"] == "running":
        status["progress"] = progress.progress_text(f"factotum-check-{entry['stage']}")
    for key in ("result", "error"):
        if key in entry:
            status[key] = entry[key]
    return status


def _number(value: Any) -> str:
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def summary_text(request: dict, result: dict) -> str:
    """Chat text: KPI changes and the Resources with the largest change."""
    adaption = request["adaption"]
    lines = [
        f"Prüfung per Simulation – Spalte {request['column']}, gleiche Parameter und "
        f"Seed {_SEED}, Basis vs. Variante ({adaption['kind']}: "
        + ", ".join(f"{k}={v}" for k, v in adaption.items() if k != "kind")
        + "):"
    ]
    comparison = result["comparison"]
    for name, values in comparison["kpis"].items():
        if values.get("delta"):
            lines.append(
                f"• {name}: {_number(values['a'])} → {_number(values['b'])}"
                f" ({'+' if values['delta'] > 0 else ''}{_number(values['delta'])})"
            )
    for change in comparison.get("utilization_changes_percent_points", [])[:3]:
        lines.append(
            f"• Auslastung {change['resource']}: {change['a']} → {change['b']} %"
        )
    if len(lines) == 1:
        lines.append("• keine Änderung der KPIs")
    # base and variant share their warnings: each once
    for warning in list(dict.fromkeys(result.get("warnings", [])))[:3]:
        lines.append(f"Hinweis: {warning}")
    return "\n".join(lines)
