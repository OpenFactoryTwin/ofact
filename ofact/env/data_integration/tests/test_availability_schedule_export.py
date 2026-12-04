# tests/test_availability_schedule_export.py — export and apply-chain tests (E-026, T-0246)
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the availability schedule export and its round trip through the apply chain.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_availability_schedule_export.py
"""

from datetime import datetime, time, timedelta

import pandas as pd

from ofact.env.data_integration.refinement_and_update.static_model_update.availability.mode import (
    MODE_SINGLE,
    MODE_SKIPPED,
    MODE_WEEK,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.schedule_export import (
    EXPORT_FILE_NAME,
    default_schedule_export_path,
    derive_single_slots,
    derive_weekday_slots,
    export_schedule_file,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.resource_availability_model import (
    ResourceAvailabilityModelUpdate,
)
from ofact.planning_services.model_generation.resource_settings import (
    get_schedules_resource,
    update_digital_twin_schedules,
)
from test_availability_characteristics import _process_execution


def _block(day: str, start: str, end: str) -> dict:
    start_ts = pd.Timestamp(f"{day} {start}")
    end_ts = pd.Timestamp(f"{day} {end}")
    if end_ts <= start_ts:  # end time on the next day (block over midnight)
        end_ts += pd.Timedelta(days=1)
    return {"start": start_ts, "end": end_ts, "operations": 3}


# --- slot derivation (incl. R-25 midnight split)


def test_r25_midnight_block_keeps_only_the_start_day_part():
    slots_per_weekday = derive_weekday_slots([_block("2026-01-05", "22:00", "01:00")])
    assert set(slots_per_weekday) == {"Monday"}  # Tuesday part dropped (R-25)
    assert slots_per_weekday["Monday"] == {
        time(22, 0),
        time(22, 15),
        time(22, 30),
        time(22, 45),
        time(23, 0),
        time(23, 15),
        time(23, 30),
        time(23, 45),
    }


def test_derive_weekday_slots_unions_observation_days():
    slots_per_weekday = derive_weekday_slots(
        [_block("2026-01-05", "08:00", "09:00"), _block("2026-01-12", "09:30", "10:00")]
    )
    assert slots_per_weekday["Monday"] >= {
        time(8, 0),
        time(8, 45),
        time(9, 30),
        time(9, 45),
    }


def test_derive_single_slots_unions_all_days():
    slots = derive_single_slots(
        [_block("2026-01-05", "08:00", "09:00"), _block("2026-02-10", "14:00", "15:00")]
    )
    assert slots >= {time(8, 0), time(14, 0)}


# --- export rules


def test_export_without_non_skipped_modes_writes_no_file(tmp_path):
    path = tmp_path / EXPORT_FILE_NAME
    result = export_schedule_file(
        path, {"AGV": (MODE_SKIPPED, None), "Warehouse": (MODE_SKIPPED, None)}
    )
    assert result is None
    assert not path.exists()


def test_mixed_modes_export_week_and_drop_single_resources(tmp_path):
    path = tmp_path / EXPORT_FILE_NAME
    export_schedule_file(
        path,
        {
            "AGV": (MODE_WEEK, {"Monday": {time(8, 0), time(8, 15)}}),
            "Employee": (MODE_SINGLE, {time(9, 0)}),
        },
    )

    weekdays = get_schedules_resource(path)
    assert len(weekdays) == 5  # Week mode: Monday..Friday sheets
    assert set(weekdays[0]) == {
        "AGV"
    }  # Single-decided resource not exported in a Week file
    assert set(weekdays[2]) == set()  # no statement for AGV on Wednesday


def test_derived_file_path_never_targets_schedule_s1(tmp_path):
    assert default_schedule_export_path(tmp_path).name == EXPORT_FILE_NAME


# --- round trips through the real apply chain


def test_single_mode_export_survives_the_reader_round_trip(tmp_path):
    path = tmp_path / EXPORT_FILE_NAME
    slots = {time(8, 0), time(8, 15), time(8, 30), time(13, 0), time(13, 15)}
    export_schedule_file(path, {"Employee": (MODE_SINGLE, slots)})

    days = get_schedules_resource(path)
    assert len(days) == 1  # Single mode: one schedule day

    available_times = days[0]["Employee"]
    assert available_times == [
        (time(8, 0), time(8, 45)),
        (time(13, 0), time(13, 30)),
    ]


def test_week_mode_export_survives_the_reader_round_trip(tmp_path):
    path = tmp_path / EXPORT_FILE_NAME
    export_schedule_file(
        path,
        {
            "AGV": (
                MODE_WEEK,
                {
                    "Monday": {time(8, 0), time(8, 15)},
                    "Tuesday": {time(9, 0), time(9, 15)},
                },
            )
        },
    )

    days = get_schedules_resource(path)
    assert len(days) == 5

    assert days[0]["AGV"] == [(time(8, 0), time(8, 30))]
    assert days[1]["AGV"] == [(time(9, 0), time(9, 30))]
    assert "AGV" not in days[2]


def test_derived_schedule_applies_into_the_availability_plan(tmp_path):
    from test_sm_update_plan_actual import create_minimal_state_model

    state_model, _, resource, _ = create_minimal_state_model()
    from ofact.twin.state_model.time import AvailabilityPlan

    resource.availability_plan = AvailabilityPlan(name=resource.name)
    path = tmp_path / EXPORT_FILE_NAME
    slots = {time(8, 0), time(8, 15), time(8, 30)}
    export_schedule_file(path, {resource.name: (MODE_SINGLE, slots)})

    schedules = get_schedules_resource(path)
    update_digital_twin_schedules(
        [resource], schedules, pd.Timestamp("2026-01-05 07:00")
    )

    schedule_df = resource.availability_plan.get_schedule(
        pd.Timestamp("2026-01-05 06:00")
    )
    free_intervals = {
        (pd.Timestamp(row[0]), pd.Timestamp(row[1]))
        for row in schedule_df.itertuples(index=False, name=None)
    }
    # the simulation effect is observable: 08:00–08:45 is free, the rest is blocked
    assert (
        pd.Timestamp("2026-01-05 08:00"),
        pd.Timestamp("2026-01-05 08:45"),
    ) in free_intervals


# --- create_model integration


def test_create_model_collects_decided_availability_and_exports(tmp_path):
    from test_sm_update_plan_actual import create_minimal_state_model

    state_model, process, resource, _ = create_minimal_state_model()
    artifact_path = tmp_path / "availability_review" / "availability_overrides.yml"
    export_path = tmp_path / EXPORT_FILE_NAME
    updater = ResourceAvailabilityModelUpdate(
        availability_overrides_path=artifact_path, schedule_export_path=export_path
    )

    executions = []
    for monday, tuesday in [
        ("2026-01-05", "2026-01-06"),
        ("2026-01-12", "2026-01-13"),
        ("2026-01-19", "2026-01-20"),
    ]:
        for day in (monday, tuesday):
            base = datetime.fromisoformat(f"{day} 08:00:00")
            for i in range(8):  # one coherent block per day (08:00–12:00)
                start = base + timedelta(minutes=30 * i)
                end = start + timedelta(minutes=30)
                executions.append(
                    _process_execution(
                        process, resource, start.isoformat(), end.isoformat()
                    )
                )

    updater.create_model(resource, executions, state_model)

    import yaml

    with open(artifact_path) as file:
        artifact = yaml.safe_load(file)
    assert artifact["proposal"][resource.name] == {"mode": MODE_WEEK}

    written = updater.export_derived_schedule()
    assert written == export_path
    days = get_schedules_resource(export_path)
    assert days[0][resource.name] == [(time(8, 0), time(12, 0))]
    assert days[1][resource.name] == [(time(8, 0), time(12, 0))]
    # the pattern makes no statement for the unobserved weekdays
    assert resource.name not in days[2]


def test_skipped_decision_leaves_no_export_and_no_entry(tmp_path):
    from test_sm_update_plan_actual import create_minimal_state_model

    state_model, process, resource, _ = create_minimal_state_model()
    export_path = tmp_path / EXPORT_FILE_NAME
    updater = ResourceAvailabilityModelUpdate(schedule_export_path=export_path)

    # single observed day -> decision "skipped" -> no export
    executions = [
        _process_execution(
            process, resource, "2026-01-05 08:00:00", "2026-01-05 08:30:00"
        ),
        _process_execution(
            process, resource, "2026-01-05 08:30:00", "2026-01-05 09:00:00"
        ),
        _process_execution(
            process, resource, "2026-01-05 09:00:00", "2026-01-05 09:30:00"
        ),
    ]
    updater.create_model(resource, executions, state_model)

    assert updater.export_derived_schedule() is None
    assert not export_path.exists()
