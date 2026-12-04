# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the Availability Plan application of a v2 scenario (ADR 0053).

A scenario references a day-wise Availability Plan (Excel, ``Settings`` sheet);
loading the scenario applies it to the resources of the State Model, rolled out
from the scenario start. Plan entries without a resource in the State Model are
returned as warnings (ADR 0029: nothing fails silently).

Usage example:
    from ofact.twin.agent_control_v2.utils.availability_plan import (
        apply_availability_plan,
    )
    warnings = apply_availability_plan(state_model, plan_path, start)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any


def unmatched_plan_resources(
    day_plans: list[dict], resource_names: list[str]
) -> list[str]:
    """Plan entries that name no resource of the State Model.

    The matching rule is the one of ``update_digital_twin_schedules``: the
    exact name, otherwise a resource whose name contains the entry.

    Args:
        day_plans: Per day: resource name -> available time slots.
        resource_names: Names of the State Model's resources.

    Returns:
        The unmatched entry names, sorted, each once.
    """
    names = set(resource_names)
    unmatched = {
        entry
        for day in day_plans
        for entry in day
        if entry not in names and not any(entry in name for name in names)
    }
    return sorted(unmatched)


def apply_availability_plan(
    state_model: Any, plan_path: str | Path, start: datetime
) -> list[str]:
    """Apply the Availability Plan file to the resources of the State Model.

    Args:
        state_model: The StateModel of the run (its resources are changed).
        plan_path: The Availability Plan file.
        start: Scenario start; the plan's first day begins at its midnight.

    Returns:
        Warnings for plan entries without a resource in the State Model.

    Raises:
        FileNotFoundError: the plan file does not exist.
    """
    from ofact.planning_services.model_generation.resource_settings import (
        get_schedules_resource,
        update_digital_twin_schedules,
    )

    path = Path(plan_path)
    if not path.is_file():
        raise FileNotFoundError(f"Availability Plan not found: {path}")
    resources = state_model.get_all_resources()
    day_plans = get_schedules_resource(str(path))
    update_digital_twin_schedules(resources, day_plans, start_time_stamp=start)
    unmatched = unmatched_plan_resources(day_plans, [r.name for r in resources])
    if not unmatched:
        return []
    return [
        f"Availability Plan {path.name}: {len(unmatched)} entries match no resource "
        f"of the State Model ({', '.join(unmatched)})"
    ]
