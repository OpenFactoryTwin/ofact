# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the availability schedule export of the data integration pipeline (ADR 0045).

It turns the derived availability of the decided resources into a schedule file in the
established layout of ``schedule_s1.xlsx`` — read back unchanged by
``ofact.planning_services.model_generation.resource_settings.get_schedules_resource``
(the apply chain of the simulation). The pipeline never writes ``schedule_s1.xlsx``; the
derived file is a separate artifact whose application stays the user's configuration.

Modes (Settings sheet of the layout): ``Week`` writes the weekday sheets
(Monday–Friday, as the reader requires) with a recurring pattern; ``Single`` writes the
``General`` sheet with one time-of-day schedule — the apply chain applies it to the
simulation start day. The R-25 rule applies to both: blocks spanning midnight are split at
the day boundary and the part after midnight is dropped (ADR 0045).

The sheets are written through openpyxl (not pandas) — the slot columns must be real
time cells, otherwise pandas would string-format them and the reader would not
recognize them as schedule columns.

Usage example:
    entries = {"AGV": (MODE_WEEK, {"Monday": {time(8, 0), ...}})}
    export_schedule_file(default_schedule_export_path(project_path), entries)
"""

from __future__ import annotations

from datetime import time
from pathlib import Path
from typing import Optional, Union

import pandas as pd
from openpyxl import Workbook

from ofact.env.data_integration.refinement_and_update.static_model_update.availability.mode import (
    MODE_SINGLE,
    MODE_SKIPPED,
    MODE_WEEK,
)

EXPORT_FILE_NAME = "schedule_derived_from_executions.xlsx"

# the reader (get_schedules_resource) hardcodes exactly these weekday sheets for Week mode
WEEKDAY_SHEETS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

DEFAULT_SLOT_MINUTES = (
    15  # slot grid of the schedule file convention (schedule_s1.xlsx)
)


def default_schedule_export_path(project_path: Union[str, Path]) -> Path:
    """Return the derived schedule file path inside the project's resource-model directory."""
    return Path(project_path) / "models" / "state" / "resource" / EXPORT_FILE_NAME


def _block_day_slots(
    block: dict, slot_minutes: int = DEFAULT_SLOT_MINUTES
) -> tuple[str, set]:
    """Map one block onto its slots on the start date, weekday name included.

    R-25 (ADR 0045): the block is split at the day boundary and the part after
    midnight is dropped — `AvailabilityPlan.set_available_times` is only correct
    from midnight, so the export never claims time of the next calendar day.
    """
    start = pd.Timestamp(block["start"]).floor(f"{slot_minutes}min")
    end = pd.Timestamp(block["end"])
    next_midnight = start.normalize() + pd.Timedelta(days=1)
    end = min(end, next_midnight)

    slots = set()
    cur = start
    while cur < end:
        slots.add(time(cur.hour, cur.minute))
        cur += pd.Timedelta(minutes=slot_minutes)
    return start.strftime("%A"), slots


def derive_weekday_slots(
    blocks: list[dict], slot_minutes: int = DEFAULT_SLOT_MINUTES
) -> dict[str, set]:
    """Union of the R-25-truncated block slots per weekday name (Week mode payload)."""
    slots_per_weekday: dict[str, set] = {}
    for block in blocks:
        weekday, slots = _block_day_slots(block, slot_minutes)
        slots_per_weekday.setdefault(weekday, set()).update(slots)
    return slots_per_weekday


def derive_single_slots(
    blocks: list[dict], slot_minutes: int = DEFAULT_SLOT_MINUTES
) -> set:
    """Union of the R-25-truncated block slots across all observed days (Single payload)."""
    slots: set = set()
    for block in blocks:
        slots.update(_block_day_slots(block, slot_minutes)[1])
    return slots


def _slot_grid(slot_minutes: int) -> list[time]:
    """The full uniform slot grid of a day — uniform deltas are required by the reader."""
    return [
        time(hour, minute)
        for hour in range(24)
        for minute in range(0, 60, slot_minutes)
    ]


def _append_settings_sheet(workbook: Workbook, active_mode: str) -> None:
    """Add the Settings sheet: 'Modes' header, both mode labels, 'x' marks the active one."""
    sheet = workbook.create_sheet("Settings")
    marks = ["x" if mode == active_mode else None for mode in (MODE_WEEK, MODE_SINGLE)]
    sheet.append(["Modes", None])
    sheet.append([MODE_WEEK, MODE_SINGLE])
    sheet.append(marks)


def _append_schedule_sheet(
    workbook: Workbook, sheet_name: str, grid: list[time], rows: list[tuple]
) -> None:
    """Add one schedule sheet: a 'Resource' column plus 'x' marks on the occupied slots.

    Rows carry the resources with a statement on this sheet — a resource without any
    slot here gets no row, because a row without any 'x' would read back as "blocked
    all day" instead of "no statement for this resource" (see update_digital_twin_schedules).
    """
    sheet = workbook.create_sheet(sheet_name)
    sheet.append(["Resource"] + grid)
    for resource_name, slots in rows:
        sheet.append(
            [resource_name] + ["x" if slot in slots else None for slot in grid]
        )


def export_schedule_file(
    path: Union[str, Path],
    entries: dict[str, tuple],
    slot_minutes: int = DEFAULT_SLOT_MINUTES,
) -> Optional[Path]:
    """Write the derived schedule file for the decided resources (ADR 0045).

    Parameters
    ----------
    path: target file path (never the manually maintained ``schedule_s1.xlsx`` —
        the pipeline writes ``schedule_derived_from_executions.xlsx``).
    entries: resource name -> (decided mode, payload); payload is the weekday slots
        mapping for ``Week`` or the slots set for ``Single``. Skipped resources
        stay without an entry in the file.
    slot_minutes: slot grid of the written time columns.

    Returns the written path, or None when nothing is exportable (all decided
    modes are "skipped" — the safe default for one-day horizons).

    Mixed decisions within one run: ``Week`` wins as the file mode (the recurring
    pattern is the stronger statement) and resources decided ``Single`` are not
    exported in a ``Week`` file — exporting them would silently generalize their
    one-day schedule over all weekdays.
    """
    modes = {mode for _, (mode, _) in entries.items()}
    if not modes - {MODE_SKIPPED}:
        return None
    file_mode = MODE_WEEK if MODE_WEEK in modes else MODE_SINGLE

    payload_by_resource = {
        resource_name: payload
        for resource_name, (mode, payload) in entries.items()
        if mode == file_mode and payload
    }
    if not payload_by_resource:
        return None

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = _slot_grid(slot_minutes)

    workbook = Workbook()
    workbook.remove(
        workbook.active
    )  # drop the default sheet, we manage the layout ourselves

    _append_settings_sheet(workbook, active_mode=file_mode)
    if file_mode == MODE_SINGLE:
        _append_schedule_sheet(
            workbook,
            "General",
            grid,
            list(payload_by_resource.items()),
        )
    else:
        for weekday in WEEKDAY_SHEETS:
            rows = [
                (resource_name, weekday_slots[weekday])
                for resource_name, weekday_slots in payload_by_resource.items()
                if weekday_slots.get(weekday)
            ]
            _append_schedule_sheet(workbook, weekday, grid, rows)

    workbook.save(path)
    return path
