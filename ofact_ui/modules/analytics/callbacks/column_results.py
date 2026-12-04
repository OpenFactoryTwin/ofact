# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the read-only view of the Scenario Analytics columns for the assistant (T-0218).

Columns are addressed by the label the user sees (e.g. "S1"); a label used by two columns
gets its prefix appended. Only finished columns carry a StateModel; running, queued and
failed columns are listed with their status so a tool can say why it cannot answer.

Usage example:
    from ofact_ui.modules.analytics.callbacks import column_results
    state_models = column_results.column_state_models()   # {"S1": StateModel, ...}
    overview = column_results.column_overview()            # status per column
"""

from __future__ import annotations

from typing import Any

from ofact_ui.modules.analytics.callbacks import runtime


def _status(prefix: str) -> str | None:
    if prefix in runtime.STATE_MODELS:
        return "done"
    if runtime.SIMULATION_RUNNING.get(prefix):
        return "running"
    if any(p.get("prefix") == prefix for p in runtime.SIMULATION_QUEUE):
        return "queued"
    if prefix in runtime.SIMULATION_ERRORS:
        return "failed"
    return None  # removed or never started


def _labels(prefixes: list[str]) -> dict[str, str]:
    """Prefix → unique label (the user's label, with the prefix if used twice)."""
    raw = {
        p: str(runtime.COLUMN_INFO.get(p, {}).get("label") or p.upper())
        for p in prefixes
    }
    counts: dict[str, int] = {}
    for label in raw.values():
        counts[label] = counts.get(label, 0) + 1
    return {
        p: (label if counts[label] == 1 else f"{label} ({p})")
        for p, label in raw.items()
    }


def _prefixes() -> list[str]:
    known = (
        set(runtime.STATE_MODELS)
        | set(runtime.SIMULATION_RUNNING)
        | {p.get("prefix") for p in runtime.SIMULATION_QUEUE if p.get("prefix")}
        | set(runtime.SIMULATION_ERRORS)
    )
    return sorted(p for p in known if _status(p) is not None)


def column_overview() -> list[dict[str, Any]]:
    """Every column with label, status (done / running / queued / failed), mode, config."""
    prefixes = _prefixes()
    labels = _labels(prefixes)
    overview = []
    for prefix in prefixes:
        info = runtime.COLUMN_INFO.get(prefix, {})
        overview.append(
            {
                "column": labels[prefix],
                "status": _status(prefix),
                "mode": info.get("mode"),
                "configuration": info.get("schedule_name"),
            }
        )
    return overview


def column_state_models() -> dict[str, Any]:
    """``{label: StateModel}`` of the finished columns (read-only use)."""
    prefixes = _prefixes()
    labels = _labels(prefixes)
    return {
        labels[p]: runtime.STATE_MODELS[p]
        for p in prefixes
        if p in runtime.STATE_MODELS
    }
