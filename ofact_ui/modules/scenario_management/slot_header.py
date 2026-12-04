# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the slot header of Scenario Analytics: its dropdown options (ADR 0052).

One header per slot lists the open columns ("●" for unsaved ones), then the saved
scenarios and stored models to open, then "+ New scenario". Pure helpers, no Dash
callbacks.

Usage example:
    options = slot_options(
        state["created"],
        dirty,
        {"simulation": ["new_scenario.yaml"], "replay": ["t_shirt_factory"]},
    )
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

OPEN, FILE, NEW = "open", "file", "new"
NEW_VALUE = NEW
# disabled entries that head the groups (Dash dropdowns have no option groups)
OPEN_HEADER, SAVED_HEADER = "__header_open__", "__header_saved__"

MODE_MARK = {"replay": "⏮", "plan_validation": "✅", "simulation": "🕐"}
_FILE_MODES = ("simulation", "replay", "plan_validation")


def open_value(prefix: str) -> str:
    """Dropdown value of an open column."""
    return f"{OPEN}:{prefix}"


def file_value(mode: str, name: str) -> str:
    """Dropdown value of a saved scenario file or stored model."""
    return f"{FILE}:{mode}:{name}"


def parse_value(
    value: Optional[str],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Split a dropdown value into ``(kind, mode, name)``.

    Args:
        value: ``open:<prefix>``, ``file:<mode>:<name>`` or ``new``.

    Returns:
        ``("open", None, prefix)``, ``("file", mode, name)``, ``("new", None, None)``
        or ``(None, None, None)`` for anything else (e.g. a group header).
    """
    if value == NEW_VALUE:
        return NEW, None, None
    kind, _, rest = str(value or "").partition(":")
    if kind == OPEN and rest:
        return OPEN, None, rest
    if kind == FILE:
        mode, _, name = rest.partition(":")
        if mode in _FILE_MODES and name:
            return FILE, mode, name
    return None, None, None


def column_file(info: Mapping) -> Optional[str]:
    """The saved file a column stands for (ADR 0052 Decision 3).

    Args:
        info: The column's entry in ``created``.

    Returns:
        ``info["file"]``; for a simulation column without it ``<label>.yaml``
        (what "Save scenario" writes); else ``None``.
    """
    if info.get("file"):
        return str(info["file"])
    if info.get("mode", "simulation") == "simulation" and info.get("label"):
        return f"{info['label']}.yaml"
    return None


def is_unsaved(
    prefix: str, info: Mapping, dirty: Optional[Mapping], files: Sequence
) -> bool:
    """Whether the column has unsaved changes or no saved file yet.

    Args:
        prefix: Column prefix.
        info: The column's entry in ``created``.
        dirty: Content of the ADR 0049 dirty store.
        files: The saved files of the column's Scenario Type.

    Returns:
        True when ``<prefix>-sc-save`` is dirty or the column's file is not saved.
    """
    if (dirty or {}).get(f"{prefix}-sc-save"):
        return True
    if info.get("mode", "simulation") != "simulation":
        return False
    return column_file(info) not in set(files)


def slot_options(
    created: Mapping[str, Mapping],
    dirty: Optional[Mapping],
    files: Mapping[str, Sequence[str]],
) -> list[dict]:
    """The options of a slot header dropdown (ADR 0052 Decision 2).

    Args:
        created: The created columns, prefix → info (``label``, ``mode``, ``file``).
        dirty: Content of the ADR 0049 dirty store.
        files: Saved names per Scenario Type: scenario file names for
            ``simulation``, model stems for ``replay`` / ``plan_validation``.

    Returns:
        The "Open" group (one entry per column, "●" when unsaved), the "Saved"
        group (files not open in a column) and "+ New scenario".
    """
    options: list[dict] = []
    opened: set[tuple[str, str]] = set()
    if created:
        options.append({"label": "Open", "value": OPEN_HEADER, "disabled": True})
    for prefix, info in created.items():
        mode = info.get("mode", "simulation")
        own = column_file(info)
        if own:
            opened.add((mode, own))
        unsaved = is_unsaved(prefix, info, dirty, files.get(mode, ()))
        label = f"{MODE_MARK.get(mode, '')} {info.get('label', prefix)}".strip()
        options.append(
            {"label": f"{label} ●" if unsaved else label, "value": open_value(prefix)}
        )
    saved = [
        (mode, name)
        for mode in _FILE_MODES
        for name in files.get(mode, ())
        if (mode, name) not in opened
    ]
    if saved:
        options.append({"label": "Saved", "value": SAVED_HEADER, "disabled": True})
    for mode, name in saved:
        stem = name.removesuffix(".yaml")
        options.append(
            {"label": f"{MODE_MARK[mode]} {stem}", "value": file_value(mode, name)}
        )
    options.append({"label": "+ New scenario", "value": NEW_VALUE})
    return options


def saved_files(scenario_path: Optional[Path]) -> dict[str, list[str]]:
    """The saved scenarios and stored models of a project, per Scenario Type.

    Args:
        scenario_path: The project folder (holds ``models/`` and ``data/``);
            ``None`` without a project.

    Returns:
        ``simulation``: file names in ``models/scenarios/*.yaml``;
        ``replay`` and ``plan_validation``: stems of ``data/*.pkl``.
    """
    if scenario_path is None:
        return {}
    scenarios = Path(scenario_path) / "models" / "scenarios"
    models = Path(scenario_path) / "data"
    yaml_names = (
        sorted(p.name for p in scenarios.glob("*.yaml")) if scenarios.exists() else []
    )
    model_stems = (
        sorted(p.stem for p in models.glob("*.pkl")) if models.exists() else []
    )
    return {
        "simulation": yaml_names,
        "replay": model_stems,
        "plan_validation": [],  # the same models: listed once, under replay
    }


def summary_children(
    prefix: str,
    info: Mapping,
    dirty: Optional[Mapping],
    files: Sequence,
    changes: Sequence[str],
) -> list:
    """The left part of a column's summary line (ADR 0052 §6, T-0285).

    Mode, name, saved state and the number of model changes; the changes
    themselves are the tooltip of their count (no explanatory text).

    Args:
        prefix: Column prefix.
        info: The column's entry in ``created``.
        dirty: Content of the ADR 0049 dirty store.
        files: The saved files of the column's Scenario Type.
        changes: The column's change lines (``column_changes.entries``).

    Returns:
        Dash children of ``<prefix>-summary``.
    """
    import dash_bootstrap_components as dbc
    from dash import html

    from ofact_ui.modules.scenario_analytics.utils.templates import (
        MODE_ACCENT,
        MODE_ICON,
        MODE_LABEL,
    )

    mode = info.get("mode", "simulation")
    accent = MODE_ACCENT.get(mode, "#6c757d")
    children = [
        html.I(
            className=f"{MODE_ICON.get(mode, 'fas fa-circle')}", style={"color": accent}
        ),
        html.Strong(MODE_LABEL.get(mode, mode), style={"color": accent}),
        html.Span("·", className="text-muted"),
        html.Span(info.get("label", prefix), className="fw-semibold"),
    ]
    if mode == "simulation":
        unsaved = is_unsaved(prefix, info, dirty, files)
        children.append(
            html.Span("● unsaved", className="text-warning fw-semibold")
            if unsaved
            else html.Span("saved", className="text-success")
        )
    if changes:
        count_id = f"{prefix}-summary-changes"
        children += [
            html.Span(
                f"{len(changes)} change{'s' if len(changes) != 1 else ''}",
                id=count_id,
                className="badge bg-light text-dark border",
                style={"cursor": "default"},
            ),
            dbc.Tooltip(
                html.Ul(
                    [html.Li(line) for line in changes],
                    className="mb-0 ps-3 text-start",
                ),
                target=count_id,
                placement="bottom",
            ),
        ]
    return children


def copy_source_options(
    created: Mapping[str, Mapping],
    dirty: Optional[Mapping],
    files: Mapping[str, Sequence[str]],
) -> list[dict]:
    """The scenarios "Duplicate Scenario" offers: simulation columns and files (T-0286).

    Args:
        created: The created columns.
        dirty: Content of the ADR 0049 dirty store.
        files: Saved names per Scenario Type (``saved_files``).

    Returns:
        ``slot_options`` limited to simulation, without "+ New scenario".
    """
    simulation = {
        prefix: info
        for prefix, info in created.items()
        if info.get("mode", "simulation") == "simulation"
    }
    options = slot_options(
        simulation, dirty, {"simulation": files.get("simulation", [])}
    )
    return [o for o in options if o["value"] != NEW_VALUE]


def copy_name(value: Optional[str], created: Mapping[str, Mapping]) -> Optional[str]:
    """The name of the scenario a copy source value stands for."""
    kind, _, name = parse_value(value)
    if kind == OPEN:
        return str((created.get(name) or {}).get("label", name))
    if kind == FILE:
        return Path(name).stem
    return None


def rename_column(
    state: Mapping,
    prefix: str,
    name: str,
    scenarios_dir: Optional[Path],
) -> tuple[Optional[dict], str]:
    """Rename a simulation column and its saved scenario file (user, 2026-12-02).

    The file ``models/scenarios/<old>.yaml`` becomes ``<new>.yaml`` and its
    ``scenario.name`` follows; the model files it references keep their names.

    Args:
        state: Content of ``sa-scenarios-state-store``.
        prefix: The column to rename.
        name: The new scenario name.
        scenarios_dir: The project's ``models/scenarios`` folder, or None.

    Returns:
        ``(new state, "")`` on success, ``(None, message)`` when refused.
    """
    created = dict(state.get("created") or {})
    info = dict(created.get(prefix) or {})
    name = (name or "").strip()
    old = str(info.get("label") or "")
    if info.get("mode", "simulation") != "simulation":
        return None, "Only simulation scenarios are renamed."
    if not name or Path(name).name != name:
        return None, f"Choose a valid scenario name — {name!r} is no file name."
    if name == old:
        return None, ""
    if any(other.get("label") == name for p, other in created.items() if p != prefix):
        return None, f"A scenario named {name!r} is already open."
    old_file = scenarios_dir / column_file(info) if scenarios_dir else None
    new_file = scenarios_dir / f"{name}.yaml" if scenarios_dir else None
    if new_file is not None and new_file.exists():
        return None, f"A saved scenario {new_file.name} already exists."
    if old_file is not None and old_file.is_file():
        text = old_file.read_text(encoding="utf-8")
        # the scenario's own name in its file follows (first "name:" of the frame)
        lines = text.splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.rstrip("\n") == f"  name: {old}":
                lines[i] = line.replace(f"name: {old}", f"name: {name}", 1)
                break
        new_file.write_text("".join(lines), encoding="utf-8")
        old_file.unlink()
        info["file"] = new_file.name
    info["label"] = name
    created[prefix] = info
    return dict(state, created=created), ""
