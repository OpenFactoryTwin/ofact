# tests/test_availability_characteristics.py — characterization and artifact tests (E-026, T-0244)
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the availability characterization and artifact of ADR 0045.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_availability_characteristics.py
"""

from datetime import datetime

import pandas as pd

from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
    characterize_availability,
    default_availability_overrides_path,
    load_availability_overrides,
    save_characteristics,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.resource_availability_model import (
    ResourceAvailabilityModelUpdate,
    _merge_availability_blocks,
)


def _df(*rows: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"start": datetime.fromisoformat(s), "end": datetime.fromisoformat(e)}
            for s, e in rows
        ]
    )


# --- golden master: _merge_availability_blocks (characterization tests first, T-0244)


def test_merge_empty_dataframe_returns_empty_list():
    assert _merge_availability_blocks(pd.DataFrame(columns=["start", "end"])) == []


def test_merge_consecutive_intervals_become_one_block():
    blocks = _merge_availability_blocks(
        _df(
            ("2026-01-05 08:00", "2026-01-05 08:30"),
            ("2026-01-05 08:33", "2026-01-05 09:00"),
        ),
        max_gap_minutes=5,
    )
    assert blocks == [
        {
            "start": pd.Timestamp("2026-01-05 08:00"),
            "end": pd.Timestamp("2026-01-05 09:00"),
            "operations": 2,
        }
    ]


def test_merge_gap_above_threshold_starts_new_block():
    blocks = _merge_availability_blocks(
        _df(
            ("2026-01-05 08:00", "2026-01-05 08:30"),
            ("2026-01-05 08:40", "2026-01-05 09:00"),
        ),
        max_gap_minutes=5,
    )
    assert [b["operations"] for b in blocks] == [1, 1]


def test_merge_gap_exactly_at_threshold_stays_in_one_block():
    blocks = _merge_availability_blocks(
        _df(
            ("2026-01-05 08:00", "2026-01-05 08:30"),
            ("2026-01-05 08:35", "2026-01-05 09:00"),
        ),
        max_gap_minutes=5,
    )
    # a new block starts only when the gap EXCEEDS the threshold (start - prev_end > gap)
    assert len(blocks) == 1


def test_merge_unsorted_input_is_sorted_by_start():
    blocks = _merge_availability_blocks(
        _df(
            ("2026-01-05 10:00", "2026-01-05 11:00"),
            ("2026-01-05 08:00", "2026-01-05 08:10"),
        ),
        max_gap_minutes=5,
    )
    assert [b["start"] for b in blocks] == [
        pd.Timestamp("2026-01-05 08:00"),
        pd.Timestamp("2026-01-05 10:00"),
    ]


# --- golden master: _is_schedulable


def _blocks(operations: list[int]) -> list[dict]:
    return [{"start": None, "end": None, "operations": count} for count in operations]


def test_is_schedulable_false_below_min_process_executions():
    updater = ResourceAvailabilityModelUpdate(min_process_executions=5)
    assert updater._is_schedulable(_blocks([1, 1, 1, 1])) is False


def test_is_schedulable_false_below_min_operations_per_block():
    updater = ResourceAvailabilityModelUpdate(
        min_process_executions=5, min_operations_per_block=2.0
    )
    assert updater._is_schedulable(_blocks([1, 1, 1, 1, 1, 1])) is False


def test_is_schedulable_true_for_dense_blocks():
    updater = ResourceAvailabilityModelUpdate(
        min_process_executions=5, min_operations_per_block=2.0
    )
    assert updater._is_schedulable(_blocks([3, 4])) is True


def test_is_schedulable_false_for_empty_blocks():
    updater = ResourceAvailabilityModelUpdate()
    assert updater._is_schedulable([]) is False


# --- characterize_availability


def test_characterize_empty_blocks_reports_zero_horizon():
    characteristics = characterize_availability([])
    assert characteristics["observed_days"] == 0
    assert characteristics["operations"] == 0
    assert characteristics["days_per_weekday"]["Friday"] == 0


def test_characterize_single_day_counts_one_observed_day():
    blocks = [
        {
            "start": pd.Timestamp("2026-01-05 08:00"),
            "end": pd.Timestamp("2026-01-05 08:59"),
            "operations": 3,
        },
        {
            "start": pd.Timestamp("2026-01-05 11:00"),
            "end": pd.Timestamp("2026-01-05 12:29"),
            "operations": 5,
        },
    ]
    characteristics = characterize_availability(blocks)
    assert characteristics["observed_days"] == 1
    assert characteristics["blocks"] == 2
    assert characteristics["operations"] == 8
    assert characteristics["days_per_weekday"]["Monday"] == 1
    # a single day carries no dispersion and no stability statement
    assert characteristics["weekday_dispersion_min"]["Monday"]["start_std_min"] is None
    assert (
        "week_jaccard" not in characteristics
        or "Monday" not in characteristics["week_jaccard"]
    )


def test_characterize_identical_weeks_have_full_stability():
    monday_a = {
        "start": pd.Timestamp("2026-01-05 08:00"),
        "end": pd.Timestamp("2026-01-05 12:00"),
        "operations": 5,
    }
    monday_b = {
        "start": pd.Timestamp("2026-01-12 08:00"),
        "end": pd.Timestamp("2026-01-12 12:00"),
        "operations": 5,
    }
    characteristics = characterize_availability([monday_a, monday_b])
    assert characteristics["observed_days"] == 2
    assert characteristics["observed_weeks"] == 2
    assert characteristics["week_jaccard"]["Monday"] == 1.0
    assert characteristics["weekday_dispersion_min"]["Monday"]["start_std_min"] == 0.0


def test_characterize_shifted_weeks_reduce_stability():
    monday_a = {
        "start": pd.Timestamp("2026-01-05 08:00"),
        "end": pd.Timestamp("2026-01-05 12:00"),
        "operations": 5,
    }
    monday_b = {
        "start": pd.Timestamp("2026-01-12 10:00"),
        "end": pd.Timestamp("2026-01-12 12:00"),
        "operations": 5,
    }
    characteristics = characterize_availability([monday_a, monday_b])
    assert 0.0 < characteristics["week_jaccard"]["Monday"] < 1.0


def test_characterize_counts_midnight_spanning_blocks():
    blocks = [
        {
            "start": pd.Timestamp("2026-01-05 22:00"),
            "end": pd.Timestamp("2026-01-06 02:00"),
            "operations": 9,
        },
        {
            "start": pd.Timestamp("2026-01-06 10:00"),
            "end": pd.Timestamp("2026-01-06 11:00"),
            "operations": 3,
        },
    ]
    characteristics = characterize_availability(blocks)
    assert characteristics["midnight_spanning_blocks"] == 1


# --- artifact round trip


def test_save_load_characteristics_round_trip(tmp_path):
    path = tmp_path / "availability_review" / "availability_overrides.yml"
    characteristics = characterize_availability([])
    save_characteristics(path, {"Test Resource": characteristics})
    assert (
        load_availability_overrides(path)["characteristics"]["Test Resource"]
        == characteristics
    )


def test_save_preserves_other_artifact_sections(tmp_path):
    import yaml

    path = tmp_path / "availability_review" / "availability_overrides.yml"
    save_characteristics(path, {"First Resource": characterize_availability([])})
    artifact = load_availability_overrides(path)
    artifact["reviewed_at"] = None
    artifact["overrides"] = {"First Resource": "week"}
    with open(path, "w") as file:
        yaml.safe_dump(artifact, file, sort_keys=False)

    save_characteristics(path, {"Second Resource": characterize_availability([])})

    updated = load_availability_overrides(path)
    assert set(updated["characteristics"]) == {"First Resource", "Second Resource"}
    assert updated["overrides"] == {"First Resource": "week"}
    assert updated["reviewed_at"] is None


def test_default_artifact_path_sits_beside_the_spec(tmp_path):
    spec_path = tmp_path / "models" / "generation" / "pipeline_spec.yaml"
    assert (
        default_availability_overrides_path(spec_path)
        == tmp_path
        / "models"
        / "generation"
        / "availability_review"
        / "availability_overrides.yml"
    )


# --- create_model integration (real domain objects, no mocks)


def _process_execution(process, resource, start: str, end: str):
    import ofact.twin.state_model.processes as processes

    return processes.ProcessExecution(
        event_type=processes.ProcessExecutionTypes.PLAN,
        process=process,
        executed_start_time=datetime.fromisoformat(start),
        executed_end_time=datetime.fromisoformat(end),
        resources_used=[(resource,)],
        main_resource=resource,
        etn_specification=False,
    )


def test_create_model_records_characteristics_in_artifact(tmp_path):
    from test_sm_update_plan_actual import create_minimal_state_model

    state_model, process, resource, _ = create_minimal_state_model()
    artifact_path = default_availability_overrides_path(tmp_path / "pipeline_spec.yaml")
    updater = ResourceAvailabilityModelUpdate(availability_overrides_path=artifact_path)

    executions = [
        _process_execution(
            process, resource, "2026-01-05 08:00:00", "2026-01-05 08:10:00"
        ),
        _process_execution(
            process, resource, "2026-01-05 08:20:00", "2026-01-05 08:30:00"
        ),
    ]
    updater.create_model(resource, executions, state_model)

    characteristics = load_availability_overrides(artifact_path)["characteristics"][
        resource.name
    ]
    assert characteristics["observed_days"] == 1
    assert characteristics["operations"] == 2


def test_create_model_without_artifact_path_writes_nothing(tmp_path):
    from test_sm_update_plan_actual import create_minimal_state_model

    state_model, process, resource, _ = create_minimal_state_model()
    updater = ResourceAvailabilityModelUpdate()

    executions = [
        _process_execution(
            process, resource, "2026-01-05 08:00:00", "2026-01-05 08:10:00"
        ),
    ]
    updater.create_model(resource, executions, state_model)

    assert list(tmp_path.iterdir()) == []
