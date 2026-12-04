# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the change list of the Scenario Analytics columns (ADR 0050).

Each column records the changes of its model compared with its base models:
resource duplications, failure models and process-model edits as they are
applied, the failures switch and the agent-model panel as computed from their
current values. The list is shown when a column runs and is written as a
comment block at the top of a saved scenario YAML.

Usage example:
    from ofact_ui.modules.scenario_analytics import column_changes

    column_changes.add("sa-s1", "Failure model DTG Printer: MTTF 60 min, MTTR 30 min")
    lines = column_changes.change_lines("sa-s1", failures={"enabled": True, "seed": 0})
    header = column_changes.as_yaml_comment(lines)
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

# Ordered change entries per column prefix, filled by the column's edit callbacks
_CHANGES: dict[str, list[str]] = {}


def add(pfx: str, text: str) -> None:
    """Record one change of a column's model.

    Args:
        pfx: Column prefix (e.g. ``"sa-s1"``).
        text: One line describing the change.
    """
    _CHANGES.setdefault(pfx, []).append(text)


def entries(pfx: str) -> list[str]:
    """Return the recorded changes of a column in the order they were made.

    Args:
        pfx: Column prefix.

    Returns:
        A copy of the recorded change lines.
    """
    return list(_CHANGES.get(pfx, []))


def reset(pfx: str) -> None:
    """Forget the changes of a column (a new State Model was loaded).

    Args:
        pfx: Column prefix.
    """
    _CHANGES.pop(pfx, None)


def copy_changes(source: str, target: str, source_label: str) -> None:
    """Give a duplicated column the original's change list (T-0271).

    The agent-panel baseline travels in the copy's baseline store
    (``<prefix>-ctl-sc-store-baseline``, T-0273), not here.

    Args:
        source: Prefix of the original column.
        target: Prefix of the duplicate.
        source_label: Name of the original column.
    """
    _CHANGES[target] = entries(source) + [f'Duplicated from "{source_label}"']


def failures_entry(failures: Optional[dict]) -> Optional[str]:
    """Return the change line of the failures switch, or ``None`` when it is off.

    Args:
        failures: ``{"enabled": bool, "seed": int}`` of the column, or ``None``.

    Returns:
        ``"Failures on, seed <n>"`` or ``None``.
    """
    if not failures or not failures.get("enabled"):
        return None
    return f"Failures on, seed {int(failures.get('seed') or 0)}"


def _panel_baseline(loaded: Optional[dict]) -> dict[str, str]:
    """Dotted path → text of the data the agent panel was loaded with."""
    from ofact_ui.modules.agent_model_adaption.view import CONTROL_SECTIONS
    from ofact_ui.modules.scenario_configurator import logic

    baseline_data = loaded or logic.default_scenario()
    return {
        path: text
        for section in CONTROL_SECTIONS
        for path, text in logic.section_fields(baseline_data, section)
    }


def _panel_differences(
    loaded: Optional[dict],
    field_ids: Iterable[dict],
    field_values: Iterable[Any],
) -> list[tuple[str, str, str]]:
    """``(path, old, new)`` of every panel field that differs from the loaded data."""
    baseline = _panel_baseline(loaded)
    differences = []
    for field_id, value in zip(field_ids, field_values):
        path = (field_id or {}).get("path")
        if not path:
            continue
        # a field the baseline lacks (e.g. after a criterion switch) is new
        old, new = _text(baseline.get(path)), _text(value)
        if old != new:
            differences.append((path, old, new))
    return differences


def changed_panel_fields(
    loaded: Optional[dict],
    field_ids: Iterable[dict],
    field_values: Iterable[Any],
) -> dict[str, str]:
    """Return the agent-panel fields that differ from the loaded scenario.

    Args:
        loaded: Scenario data the panel was loaded with; ``None`` means the
            panel shows the editor defaults.
        field_ids: Pattern ids of the panel fields (each with a ``"path"``).
        field_values: Current texts of the fields, in the order of the ids.

    Returns:
        Dotted path → new text, only for changed fields; a run applies them.
    """
    return {
        path: new
        for path, _, new in _panel_differences(loaded, field_ids, field_values)
    }


def agent_panel_entries(
    loaded: Optional[dict],
    field_ids: Iterable[dict],
    field_values: Iterable[Any],
) -> list[str]:
    """Return one line per agent-panel field that differs from the loaded scenario.

    Args:
        loaded: Scenario data the panel was loaded with; ``None`` means the
            panel shows the editor defaults.
        field_ids: Pattern ids of the panel fields (each with a ``"path"``).
        field_values: Current texts of the fields, in the order of the ids.

    Returns:
        Lines ``"<path>: <old> → <new>"``.
    """
    return [
        f"{path}: {old} → {new}"
        for path, old, new in _panel_differences(loaded, field_ids, field_values)
    ]


def change_lines(
    pfx: str,
    failures: Optional[dict] = None,
    loaded: Optional[dict] = None,
    field_ids: Iterable[dict] = (),
    field_values: Iterable[Any] = (),
    availability_plan: Optional[str] = None,
) -> list[str]:
    """Return every change of a column: recorded edits, switch and agent panel.

    Args:
        pfx: Column prefix.
        failures: The column's failures switch, as in :func:`failures_entry`.
        loaded: Scenario data of the agent panel, as in :func:`agent_panel_entries`.
        field_ids: Pattern ids of the agent-panel fields.
        field_values: Current texts of the agent-panel fields.
        availability_plan: The column's Availability Plan file (ADR 0053).

    Returns:
        The change lines in a stable order: recorded edits first.
    """
    lines = entries(pfx)
    if availability_plan:
        # the plan sets the working times of the State Model (ADR 0053)
        lines.append(f"Availability Plan {availability_plan}")
    switch = failures_entry(failures)
    if switch:
        lines.append(switch)
    lines += agent_panel_entries(loaded, field_ids, field_values)
    return lines


def as_yaml_comment(lines: list[str]) -> str:
    """Return the change lines as a YAML comment block (empty without changes).

    Args:
        lines: Change lines of a column.

    Returns:
        ``"# Changes compared with the base models:\\n#   - …\\n"`` or ``""``.
    """
    if not lines:
        return ""
    body = "".join(f"#   - {line}\n" for line in lines)
    return f"# Changes compared with the base models:\n{body}"


def summary(lines: list[str]) -> str:
    """Return the run banner text naming the number of changes.

    Args:
        lines: Change lines of a column.

    Returns:
        ``"Run with 3 model changes"`` or ``"Run without model changes"``.
    """
    if not lines:
        return "Run without model changes"
    noun = "change" if len(lines) == 1 else "changes"
    return f"Run with {len(lines)} model {noun}"


def _text(value: Any) -> str:
    """Normalise a field text for comparison (empty and ``None`` are equal)."""
    if value is None:
        return ""
    return str(value).strip()
