# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the availability characterization module of the static model update (ADR 0045).

It summarizes the merged availability blocks of one resource — observation horizon, weekday
coverage, start/end dispersion per weekday and week-over-week stability — and persists the
characteristics as the review artifact beside the pipeline spec. The mode decision itself
(Week / Single / skipped) is built on top of these numbers (E-026, T-0245).

Usage example:
    blocks = _merge_availability_blocks(df, max_gap_minutes=5)
    characteristics = characterize_availability(blocks)
    save_characteristics(artifact_path, {resource.name: characteristics})
"""

from __future__ import annotations

from pathlib import Path
from statistics import stdev
from typing import Union

import pandas as pd
import yaml

AVAILABILITY_REVIEW_DIRECTORY = "availability_review"
AVAILABILITY_OVERRIDES_FILE_NAME = "availability_overrides.yml"

SLOT_MINUTES = 15  # slot grid of the schedule file convention (schedule_s1.xlsx)

WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def default_availability_overrides_path(
    spec_path: Union[str, Path],
) -> Path:
    """Return the availability artifact path beside the given pipeline spec (ADR 0045)."""
    spec_path = Path(spec_path)
    return (
        spec_path.parent
        / AVAILABILITY_REVIEW_DIRECTORY
        / AVAILABILITY_OVERRIDES_FILE_NAME
    )


def _occupied_slots(block: dict) -> set[tuple[object, int]]:
    """Map one block onto the (calendar date, slot index) cells it covers."""
    start = pd.Timestamp(block["start"])
    end = pd.Timestamp(block["end"])
    slots = set()
    cur = start.floor(f"{SLOT_MINUTES}min")
    while cur < end:
        slots.add((cur.date(), (cur.hour * 60 + cur.minute) // SLOT_MINUTES))
        cur += pd.Timedelta(minutes=SLOT_MINUTES)
    return slots


def characterize_availability(blocks: list[dict]) -> dict:
    """Characterize the merged availability blocks of one resource.

    Pure function: it never writes and never touches the StateModel. All numbers are inputs
    to the Week / Single / skipped decision of ADR 0045.

    Parameters
    ----------
    blocks: merged availability blocks as produced by ``_merge_availability_blocks``,
        i.e. dicts with ``start``, ``end`` and ``operations``.
    """
    if not blocks:
        return {
            "blocks": 0,
            "operations": 0,
            "observed_days": 0,
            "observed_weeks": 0,
            "days_per_weekday": {weekday: 0 for weekday in WEEKDAYS},
            "midnight_spanning_blocks": 0,
        }

    starts = [pd.Timestamp(block["start"]) for block in blocks]
    ends = [pd.Timestamp(block["end"]) for block in blocks]
    dates = sorted({timestamp.date() for timestamp in starts})
    iso_weeks = {timestamp.isocalendar()[1] for timestamp in starts}

    days_per_weekday = {weekday: 0 for weekday in WEEKDAYS}
    for day in dates:
        days_per_weekday[day.strftime("%A")] += 1

    slots_by_date: dict[object, set] = {}
    for block in blocks:
        for day, slot in _occupied_slots(block):
            slots_by_date.setdefault(day, set()).add(slot)

    dates_by_weekday: dict[str, list] = {}
    for day in dates:
        dates_by_weekday.setdefault(day.strftime("%A"), []).append(day)

    dispersion = {}
    week_jaccard = {}
    for weekday, weekday_dates in dates_by_weekday.items():
        firsts = [min(slots_by_date[day]) * SLOT_MINUTES for day in weekday_dates]
        lasts = [(max(slots_by_date[day]) + 1) * SLOT_MINUTES for day in weekday_dates]
        dispersion[weekday] = {
            "days": len(weekday_dates),
            "start_std_min": stdev(firsts) if len(firsts) > 1 else None,
            "end_std_min": stdev(lasts) if len(lasts) > 1 else None,
        }

        # stability: mean Jaccard of the slot sets of consecutive observed
        # days of this weekday (i.e. consecutive weeks, if observed weekly)
        similarities = []
        for day_a, day_b in zip(weekday_dates[:-1], weekday_dates[1:]):
            slots_a = slots_by_date[day_a]
            slots_b = slots_by_date[day_b]
            union = slots_a | slots_b
            if union:
                similarities.append(len(slots_a & slots_b) / len(union))
        if similarities:
            week_jaccard[weekday] = round(sum(similarities) / len(similarities), 3)

    midnight_spanning = sum(
        1 for start, end in zip(starts, ends) if end.date() != start.date()
    )

    return {
        "blocks": len(blocks),
        "operations": sum(block.get("operations", 1) for block in blocks),
        "observed_days": len(dates),
        "observed_weeks": len(iso_weeks),
        "days_per_weekday": days_per_weekday,
        "weekday_dispersion_min": dispersion,
        "week_jaccard": week_jaccard,
        "midnight_spanning_blocks": midnight_spanning,
    }


def load_availability_overrides(path: Union[str, Path]) -> dict:
    """Load the availability artifact; an empty dict if it does not exist yet."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path) as file:
        return yaml.safe_load(file) or {}


def save_characteristics(
    path: Union[str, Path],
    characteristics_by_resource: dict[str, dict],
) -> None:
    """Upsert the characteristics of one or more resources into the artifact.

    Existing characteristics of other resources and other artifact sections
    (e.g. reviewed overrides) are preserved untouched (ADR 0041 mechanics).
    """
    path = Path(path)
    artifact = load_availability_overrides(path)
    artifact.setdefault("characteristics", {}).update(characteristics_by_resource)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        yaml.safe_dump(artifact, file, sort_keys=False, allow_unicode=True)


def save_blocks(
    path: Union[str, Path],
    blocks_by_resource: dict[str, list[dict]],
) -> None:
    """Upsert the serialized availability blocks of one or more resources.

    The blocks section feeds the review panel's Gantt view (ADR 0045): the UI
    renders only serialized data and never recomputes blocks. Timestamps are
    stored as ISO strings; other artifact sections are preserved untouched.
    """
    path = Path(path)
    artifact = load_availability_overrides(path)
    artifact.setdefault("blocks", {}).update(
        {
            resource_name: [
                {
                    "start": pd.Timestamp(block["start"]).isoformat(),
                    "end": pd.Timestamp(block["end"]).isoformat(),
                    "operations": block["operations"],
                }
                for block in blocks
            ]
            for resource_name, blocks in blocks_by_resource.items()
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        yaml.safe_dump(artifact, file, sort_keys=False, allow_unicode=True)


_UNSET = object()  # separates "not given" from "explicitly None" for reviewed_at


def save_review_state(
    path: Union[str, Path],
    overrides: Union[dict, None, object] = _UNSET,
    reviewed_at: Union[str, None, object] = _UNSET,
) -> None:
    """Upsert the review state of the availability artifact (ADR 0045, ADR 0041 mechanics).

    Parameters
    ----------
    overrides: the complete reviewed mode mapping (``{resource: mode}``) that
        replaces the section; ``_UNSET`` (default) keeps the stored one.
    reviewed_at: the review timestamp; ``None`` clears the reviewed marker
        (review pending), a string sets it (approved). ``_UNSET`` keeps it.

    Other artifact sections (characteristics, blocks, proposal) are preserved.
    """
    path = Path(path)
    artifact = load_availability_overrides(path)
    if overrides is not _UNSET:
        artifact["overrides"] = dict(overrides)
    if reviewed_at is not _UNSET:
        artifact["reviewed_at"] = reviewed_at
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        yaml.safe_dump(artifact, file, sort_keys=False, allow_unicode=True)
