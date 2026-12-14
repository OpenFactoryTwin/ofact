# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the resource subtype classification of the SubtypeClassification.

The bipartite mobility approach (notebook Scenario3_ProcessDiscovery_Clean_v2,
section 4) classifies participating resources as mobile (NonStationaryResource')
or stationary (StationaryResource'); origin, destination and main resource
columns do not participate (ADR 0033); degenerate and ambiguous cases keep the
mapped default.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_resource_subtype_classification.py
"""

import numpy as np
import pandas as pd

from ofact.env.data_integration.preprocessing.classification.subtype_classification import (
    SubtypeClassification,
    _duration_cv,
    _mobile_cluster_index,
    _two_means_labels_1d,
)
from ofact.env.data_integration.preprocessing.data_entry_mapping import (
    DataEntryMapping,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardClasses as C,
    EventLogProcessExecutionAttributes as A,
)


def _mapper(identification, state_model_class=None, state_model_attribute=None):
    """One CLASSIFY_SUBTYPE mapper; identification is fixed, so column names are stable."""
    return DataEntryMapping(
        external_name=f"external column {identification}",
        identification=identification,
        state_model_class=state_model_class,
        state_model_attribute=state_model_attribute,
        special_handling=["CLASSIFY_SUBTYPE"],
    )


def _classification():
    """Mappers for a log with two participating resource columns, an origin, a
    destination and a main resource column, plus start/end time columns."""
    mappers = [
        _mapper(1, C.STATIONARY_RESOURCE.string),
        _mapper(2, C.STATIONARY_RESOURCE.string),
        _mapper(3, C.STATIONARY_RESOURCE.string, A.ORIGIN.string),
        _mapper(4, C.STATIONARY_RESOURCE.string, A.DESTINATION.string),
        _mapper(5, C.STATIONARY_RESOURCE.string, A.MAIN_RESOURCE.string),
        DataEntryMapping(
            external_name="external column 6",
            identification=6,
            state_model_attribute=A.EXECUTION_START_TIME.string,
        ),
        DataEntryMapping(
            external_name="external column 7",
            identification=7,
            state_model_attribute=A.EXECUTION_END_TIME.string,
        ),
    ]
    return SubtypeClassification(mappers)


def _event_log(events, extra_columns=None):
    """Build a standardized log from (resource_1, resource_2, duration) events."""
    frame = pd.DataFrame(
        {
            "StationaryResource'_1": [event[0] for event in events],
            "StationaryResource'_2": [event[1] for event in events],
            "executed_start_time_6": pd.Timestamp("2026-01-01")
            + pd.to_timedelta(list(range(len(events))), unit="h"),
        }
    )
    frame["executed_end_time_7"] = frame["executed_start_time_6"] + pd.to_timedelta(
        [event[2] for event in events], unit="s"
    )
    for name, values in (extra_columns or {}).items():
        frame[name] = values
    return frame


# movers with strongly varying event durations interact with stations with
# constant ones: mover_1 [10, 100, 1000], mover_2 [1000, 2000]
MOVER_STATION_EVENTS = [
    ("mover_1", "station_1", 10),
    ("mover_1", "station_2", 100),
    ("mover_1", "station_3", 1000),
    ("mover_2", "station_3", 1000),
    ("mover_2", "station_4", 2000),
]
EXPECTED_MOBILITY = {
    "mover_1": C.NON_STATIONARY_RESOURCE.string,
    "mover_2": C.NON_STATIONARY_RESOURCE.string,
    "station_1": C.STATIONARY_RESOURCE.string,
    "station_2": C.STATIONARY_RESOURCE.string,
    "station_3": C.STATIONARY_RESOURCE.string,
    "station_4": C.STATIONARY_RESOURCE.string,
}


def test_movers_and_stations_are_classified():
    classification = _classification()
    result = classification.classify_resource_subtypes(_event_log(MOVER_STATION_EVENTS))
    assert result == EXPECTED_MOBILITY


def test_origin_destination_and_main_resource_do_not_participate():
    classification = _classification()
    log = _event_log(
        MOVER_STATION_EVENTS,
        extra_columns={
            "StationaryResource'_origin_3": ["warehouse_1"] * 5,
            "StationaryResource'_destination_4": ["warehouse_2"] * 5,
            "StationaryResource'_main_resource_5": ["coordination_office"] * 5,
        },
    )
    result = classification.classify_resource_subtypes(log)
    assert result == EXPECTED_MOBILITY
    assert "warehouse_1" not in result
    assert "warehouse_2" not in result
    assert "coordination_office" not in result


def test_row_wise_result_maps_names_to_classes_and_keeps_the_default():
    classification = _classification()
    log = _event_log(
        MOVER_STATION_EVENTS + [(None, "station_1", 200)],
        extra_columns={"StationaryResource'_main_resource_5": ["mover_1"] * 6},
    )
    classification.classify(logs_by_source={"executions": log})
    assert list(log["StationaryResource'_1"]) == [
        C.NON_STATIONARY_RESOURCE.string,
        C.NON_STATIONARY_RESOURCE.string,
        C.NON_STATIONARY_RESOURCE.string,
        C.NON_STATIONARY_RESOURCE.string,
        C.NON_STATIONARY_RESOURCE.string,
        C.STATIONARY_RESOURCE.string,  # row without mover name stays default
    ]
    assert (
        list(log["StationaryResource'_main_resource_5"])
        == [C.NON_STATIONARY_RESOURCE.string] * 6
    )


def test_without_subtype_mappers_the_result_is_empty():
    mapper = DataEntryMapping(
        external_name="external column 1",
        identification=1,
        state_model_class=C.STATIONARY_RESOURCE.string,
    )
    classification = SubtypeClassification([mapper])
    assert (
        classification.classify_resource_subtypes(_event_log(MOVER_STATION_EVENTS))
        == {}
    )


def test_process_only_flags_do_not_trigger_resource_classification():
    process_mapper = DataEntryMapping(
        external_name="external column 1",
        identification=1,
        state_model_class=C.PROCESS.string,
        special_handling=["CLASSIFY_SUBTYPE"],
    )
    resource_mapper = DataEntryMapping(
        external_name="external column 2",
        identification=2,
        state_model_class=C.STATIONARY_RESOURCE.string,
    )
    classification = SubtypeClassification([process_mapper, resource_mapper])
    assert (
        classification.classify_resource_subtypes(_event_log(MOVER_STATION_EVENTS))
        == {}
    )


def test_resource_flags_do_not_enter_the_process_classification():
    process_mapper = DataEntryMapping(
        external_name="external column 8",
        identification=8,
        state_model_class=C.PROCESS.string,
        state_model_attribute=A.PROCESS.string,
    )
    mappers = [
        _mapper(1, C.STATIONARY_RESOURCE.string),
        _mapper(2, C.STATIONARY_RESOURCE.string),
        process_mapper,
    ]
    log = _event_log(
        MOVER_STATION_EVENTS,
        {process_mapper.get_new_column_name(): ["transport"] * 5},
    )
    assert SubtypeClassification(mappers).classify_process_subtypes(log) == {}


def test_identical_durations_keep_the_default():
    classification = _classification()
    events = [
        ("mover_1", "station_1", 100),
        ("mover_2", "station_2", 100),
    ]
    assert classification.classify_resource_subtypes(_event_log(events)) == {}


def test_missing_time_columns_keep_the_default():
    classification = _classification()
    log = _event_log(MOVER_STATION_EVENTS).drop(
        columns=["executed_start_time_6", "executed_end_time_7"]
    )
    assert classification.classify_resource_subtypes(log) == {}


def test_single_resource_keeps_the_default():
    classification = _classification()
    events = [("mover_1", None, 100), ("mover_1", None, 500)]
    assert classification.classify_resource_subtypes(_event_log(events)) == {}


def test_two_means_labels_1d_separates_the_bipartite_sides():
    values = np.array([1.732, -1.414, -1.0, 1.414, -1.0, -1.0])
    assert _two_means_labels_1d(values).tolist() == [1, 0, 0, 1, 0, 0]


def test_two_means_labels_1d_without_separation_returns_none():
    assert _two_means_labels_1d(np.array([2.0, 2.0, 2.0])) is None


def test_mobile_cluster_index_requires_agreeing_profiles():
    own_cv = np.array([1.6, 1.6, 0.0, 0.0])
    labels = np.array([1, 1, 0, 0])
    partner_cv = np.array([0.0, 0.0, 1.3, 1.3])
    assert _mobile_cluster_index(own_cv, partner_cv, labels) == 1
    reversed_partner_cv = np.array([1.3, 1.3, 0.0, 0.0])
    assert _mobile_cluster_index(own_cv, reversed_partner_cv, labels) is None


def test_duration_cv_follows_the_paper_definition():
    assert _duration_cv([100]) == 0.0
    assert _duration_cv([100, 100]) == 0.0
    assert _duration_cv([-1, -1, -1]) == 0.0
    durations = pd.Series([10, 100, 1000])
    assert round(_duration_cv([10, 100, 1000]), 3) == round(
        float(durations.std(ddof=1)) / float(durations.mean()), 3
    )


# ── the generic Resource is always classified (user, 2026-12-02) ─────────────


def test_a_generic_resource_column_is_a_classified_stationary_resource():
    mapper = DataEntryMapping(
        external_name="resource", identification=1, state_model_class=C.RESOURCE.string
    )

    assert mapper.state_model_class == C.STATIONARY_RESOURCE.string
    assert mapper.is_classified_subtype()
    assert mapper.get_new_column_name() == "StationaryResource'_1"


def test_a_generic_resource_keeps_its_tokens_without_a_second_classification():
    mapper = DataEntryMapping(
        external_name="resource",
        identification=1,
        state_model_class=C.RESOURCE.string,
        special_handling=["ffill", {"CLASSIFY_SUBTYPE": {"interactive": True}}],
    )

    assert mapper.special_handling == [
        "ffill",
        {"CLASSIFY_SUBTYPE": {"interactive": True}},
    ]


def test_generic_resource_columns_are_classified_into_movers_and_stations():
    mappers = [
        DataEntryMapping(
            external_name=f"resource {i}",
            identification=i,
            state_model_class=C.RESOURCE.string,
        )
        for i in (1, 2)
    ] + [
        DataEntryMapping(
            external_name="start",
            identification=6,
            state_model_attribute=A.EXECUTION_START_TIME.string,
        ),
        DataEntryMapping(
            external_name="end",
            identification=7,
            state_model_attribute=A.EXECUTION_END_TIME.string,
        ),
    ]

    result = SubtypeClassification(mappers).classify_resource_subtypes(
        _event_log(MOVER_STATION_EVENTS)
    )

    assert result == EXPECTED_MOBILITY
    assert C.RESOURCE.string not in result.values()
