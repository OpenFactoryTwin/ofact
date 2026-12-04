# tests/test_availability_mode.py — mode decision tests (E-026, T-0245)
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the availability mode decision of ADR 0045 (Week / Single / skipped).

Usage example:
    pytest -q ofact/env/data_integration/tests/test_availability_mode.py
"""

from datetime import datetime, timedelta

import yaml

from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
    default_availability_overrides_path,
    load_availability_overrides,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.mode import (
    AvailabilityModeDecision,
    MODE_SINGLE,
    MODE_SKIPPED,
    MODE_WEEK,
    save_mode_proposals,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.resource_availability_model import (
    ResourceAvailabilityModelUpdate,
)
from test_availability_characteristics import _process_execution


def _week_characteristics(
    *, weekday_days: dict, jaccard: dict, midnight: int = 0, total_days: int = None
) -> dict:
    """Characteristics fixture in the shape `characterize_availability` produces."""
    covered = {wd: count for wd, count in weekday_days.items() if count > 0}
    dispersion = {
        wd: {
            "days": count,
            "start_std_min": 0.0 if count > 1 else None,
            "end_std_min": 0.0 if count > 1 else None,
        }
        for wd, count in covered.items()
    }
    observed_days = total_days if total_days is not None else sum(covered.values())
    days_per_weekday = {
        weekday: 0
        for weekday in [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]
    }
    days_per_weekday.update(covered)
    return {
        "blocks": max(sum(covered.values()), 1),
        "operations": max(sum(covered.values()), 1),
        "observed_days": observed_days,
        "observed_weeks": max(max(covered.values(), default=0), 1)
        if observed_days
        else 0,
        "days_per_weekday": days_per_weekday,
        "weekday_dispersion_min": dispersion,
        "week_jaccard": jaccard,
        "midnight_spanning_blocks": midnight,
    }


# --- decision matrix (ADR 0045)


def test_single_observed_day_is_skipped():
    characteristics = _week_characteristics(weekday_days={"Friday": 1}, jaccard={})
    assert AvailabilityModeDecision().decide(characteristics) == MODE_SKIPPED


def test_stable_weekly_pattern_decides_week():
    characteristics = _week_characteristics(
        weekday_days={"Monday": 3, "Tuesday": 3},
        jaccard={"Monday": 1.0, "Tuesday": 1.0},
    )
    assert AvailabilityModeDecision().decide(characteristics) == MODE_WEEK


def test_unstable_weeks_fall_through_to_single():
    characteristics = _week_characteristics(
        weekday_days={"Monday": 5}, jaccard={"Monday": 0.5}
    )
    assert AvailabilityModeDecision().decide(characteristics) == MODE_SINGLE


def test_weekday_without_enough_days_blocks_week():
    characteristics = _week_characteristics(
        weekday_days={"Monday": 3, "Friday": 2},
        jaccard={"Monday": 1.0, "Friday": 1.0},
    )
    assert AvailabilityModeDecision().decide(characteristics) == MODE_SINGLE


def test_missing_stability_evidence_blocks_week():
    # three scattered weekdays, one day each: no dispersion and no jaccard evidence
    characteristics = _week_characteristics(
        weekday_days={
            "Monday": 1,
            "Tuesday": 1,
            "Wednesday": 1,
            "Thursday": 1,
            "Friday": 1,
        },
        jaccard={},
    )
    assert AvailabilityModeDecision().decide(characteristics) == MODE_SINGLE


def test_below_single_horizon_is_skipped():
    characteristics = _week_characteristics(
        weekday_days={"Monday": 2, "Tuesday": 2}, jaccard={}
    )
    assert AvailabilityModeDecision().decide(characteristics) == MODE_SKIPPED


def test_midnight_blocks_do_not_change_the_decision():
    # the R-25 day-boundary split is the export's concern, not the decision's
    characteristics = _week_characteristics(
        weekday_days={"Monday": 3}, jaccard={"Monday": 1.0}, midnight=2
    )
    assert AvailabilityModeDecision().decide(characteristics) == MODE_WEEK


def test_reviewed_override_wins_over_the_proposal():
    decision = AvailabilityModeDecision()
    stable_week = _week_characteristics(
        weekday_days={"Monday": 3}, jaccard={"Monday": 1.0}
    )
    assert decision.decide(stable_week, override=MODE_SINGLE) == MODE_SINGLE


def test_unknown_override_is_ignored_defensively():
    characteristics = _week_characteristics(
        weekday_days={"Monday": 3}, jaccard={"Monday": 1.0}
    )
    assert (
        AvailabilityModeDecision().decide(characteristics, override="night_shift")
        == MODE_WEEK
    )


def test_thresholds_are_constructor_parameters():
    two_days = _week_characteristics(
        weekday_days={"Monday": 2}, jaccard={"Monday": 1.0}
    )
    assert (
        AvailabilityModeDecision(min_observed_days_single=2).decide(two_days)
        == MODE_SINGLE
    )
    # two stable weeks: Week needs three observed days per weekday by default
    assert AvailabilityModeDecision().decide(two_days) == MODE_SKIPPED
    assert (
        AvailabilityModeDecision(min_days_per_weekday=2).decide(two_days) == MODE_WEEK
    )
    one_day = _week_characteristics(weekday_days={"Monday": 1}, jaccard={"Monday": 1.0})
    # a single day carries no dispersion evidence, so a lowered day count alone
    # still cannot derive a Week pattern
    assert (
        AvailabilityModeDecision(min_days_per_weekday=1).decide(one_day) == MODE_SKIPPED
    )


# --- artifact proposals


def test_save_mode_proposals_upserts_and_preserves_sections(tmp_path):
    path = tmp_path / "availability_review" / "availability_overrides.yml"
    save_mode_proposals(path, {"A": {"mode": MODE_SKIPPED}})

    with open(path) as file:
        artifact = yaml.safe_load(file)
    artifact["characteristics"] = {"A": {"observed_days": 9}}
    artifact["overrides"] = {"A": MODE_SINGLE}
    artifact["reviewed_at"] = None
    with open(path, "w") as file:
        yaml.safe_dump(artifact, file, sort_keys=False)

    save_mode_proposals(path, {"B": {"mode": MODE_WEEK}})

    updated = load_availability_overrides(path)
    assert updated["proposal"] == {
        "A": {"mode": MODE_SKIPPED},
        "B": {"mode": MODE_WEEK},
    }
    assert updated["overrides"] == {"A": MODE_SINGLE}
    assert updated["reviewed_at"] is None


# --- create_model integration


def _blocky_executions(process, resource, day: str, count: int):
    base = datetime.fromisoformat(f"{day} 08:00:00")
    return [
        _process_execution(
            process,
            resource,
            (base + timedelta(minutes=20 * i)).isoformat(),
            (base + timedelta(minutes=20 * i + 10)).isoformat(),
        )
        for i in range(count)
    ]


def _fragmented_executions(process, resource, day: str, count: int):
    base = datetime.fromisoformat(f"{day} 08:00:00")
    return [
        _process_execution(
            process,
            resource,
            (base + timedelta(hours=3 * i)).isoformat(),
            (base + timedelta(hours=3 * i, minutes=10)).isoformat(),
        )
        for i in range(count)
    ]


def test_create_model_records_skipped_for_short_horizon(tmp_path):
    from test_sm_update_plan_actual import create_minimal_state_model

    state_model, process, resource, _ = create_minimal_state_model()
    artifact_path = default_availability_overrides_path(tmp_path / "pipeline_spec.yaml")
    updater = ResourceAvailabilityModelUpdate(availability_overrides_path=artifact_path)

    executions = _blocky_executions(process, resource, "2026-01-05", 6)
    updater.create_model(resource, executions, state_model)

    artifact = load_availability_overrides(artifact_path)
    assert artifact["proposal"][resource.name] == {"mode": MODE_SKIPPED}


def test_create_model_records_skipped_for_fragmented_resource(tmp_path):
    from test_sm_update_plan_actual import create_minimal_state_model

    state_model, process, resource, _ = create_minimal_state_model()
    artifact_path = default_availability_overrides_path(tmp_path / "pipeline_spec.yaml")
    updater = ResourceAvailabilityModelUpdate(availability_overrides_path=artifact_path)

    executions = _fragmented_executions(process, resource, "2026-01-05", 6)
    updater.create_model(resource, executions, state_model)

    artifact = load_availability_overrides(artifact_path)
    assert artifact["proposal"][resource.name] == {"mode": MODE_SKIPPED}
    # skipped with provenance: the characteristics of the skipped resource remain readable
    assert artifact["characteristics"][resource.name]["observed_days"] == 1


def test_create_model_applies_reviewed_override_on_rerun(tmp_path):
    from test_sm_update_plan_actual import create_minimal_state_model

    state_model, process, resource, _ = create_minimal_state_model()
    artifact_path = default_availability_overrides_path(tmp_path / "pipeline_spec.yaml")
    updater = ResourceAvailabilityModelUpdate(availability_overrides_path=artifact_path)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with open(artifact_path, "w") as file:
        yaml.safe_dump(
            {"overrides": {resource.name: MODE_WEEK}, "reviewed_at": None},
            file,
            sort_keys=False,
        )

    executions = _blocky_executions(process, resource, "2026-01-05", 6)
    updater.create_model(resource, executions, state_model)

    artifact = load_availability_overrides(artifact_path)
    assert artifact["proposal"][resource.name] == {"mode": MODE_WEEK}
    assert artifact["overrides"][resource.name] == MODE_WEEK
    assert artifact["reviewed_at"] is None
