# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the reviewable subtype classification (ADR 0041):
parametrized token, override refinement, the persisted artifact and the
SubtypeReview pipeline step with its pause and resume behavior.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_subtype_review.py
"""

import logging

import pandas as pd
import pytest

from ofact.env.data_integration.mapper_initialization import (
    _validated_special_handling_entry,
)

from ofact.env.data_integration.pipeline_type import PipelineType
from ofact.env.data_integration.pipeline.run import PipelineRun, StepStatus
from ofact.env.data_integration.preprocessing.classification.subtype_classification import (
    SubtypeClassification,
)
from ofact.env.data_integration.preprocessing.classification.subtype_review import (
    default_subtype_overrides_path,
    family_overrides,
    load_subtype_overrides,
    proposals_equal,
    save_subtype_overrides,
)
from ofact.env.data_integration.preprocessing.data_entry_mapping import (
    DataEntryMapping,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardClasses as C,
    EventLogProcessExecutionAttributes as A,
)
from ofact.env.data_integration.preprocessing.main import SourceDataProcessing

# mover events with varying durations vs. stations with constant ones
MOVER_EVENTS = [
    ("mover_1", "station_1", 10),
    ("mover_1", "station_2", 100),
    ("mover_1", "station_3", 1000),
    ("mover_2", "station_3", 1000),
    ("mover_2", "station_4", 2000),
]


def _mapper(
    identification,
    state_model_class=None,
    state_model_attribute=None,
    special_handling=None,
):
    return DataEntryMapping(
        external_name=f"external column {identification}",
        identification=identification,
        state_model_class=state_model_class,
        state_model_attribute=state_model_attribute,
        special_handling=special_handling,
    )


def _flagged_resource_mappers():
    """Interactive resource mappers (participating columns + start/end times)."""
    return [
        _mapper(
            1,
            C.STATIONARY_RESOURCE.string,
            None,
            [{"CLASSIFY_SUBTYPE": {"interactive": True}}],
        ),
        _mapper(
            2,
            C.STATIONARY_RESOURCE.string,
            None,
            [{"CLASSIFY_SUBTYPE": {"interactive": True}}],
        ),
        _mapper(6, None, A.EXECUTION_START_TIME.string),
        _mapper(7, None, A.EXECUTION_END_TIME.string),
    ]


def _event_log(events):
    return pd.DataFrame(
        {
            "StationaryResource'_1": [event[0] for event in events],
            "StationaryResource'_2": [event[1] for event in events],
            "executed_start_time_6": pd.Timestamp("2026-01-01")
            + pd.to_timedelta(list(range(len(events))), unit="h"),
            "executed_end_time_7": pd.Timestamp("2026-01-01")
            + pd.to_timedelta(list(range(len(events))), unit="h")
            + pd.to_timedelta([event[2] for event in events], unit="s"),
        }
    )


class _PreprocessingModule:
    def __init__(self, sources):
        self.source_specific_modules = sources

    def set_interim_writer(self, writer):
        pass


class _GenerationModule:
    def set_interim_writer(self, writer):
        pass


class _Modules:
    def __init__(self, sources):
        self._preprocessing_module = _PreprocessingModule(sources)

    def get_preprocessing_module(self):
        return self._preprocessing_module

    def get_generation_or_integration_module(self):
        return _GenerationModule()


def _run_with_source(mappers, df, path):
    source = SourceDataProcessing(
        standardization_module=None,
        preprocessing_module=None,
        data_entry_mapper=mappers,
        source_name="executions",
    )
    run = PipelineRun(
        _Modules([source]),
        PipelineType.MODEL_GENERATION,
        interim_results=False,
        subtype_overrides_path=path,
    )
    run._aggregated_event_logs = {source: df}
    return run


# ── token parameter ─────────────────────────────────────────────────────────
def test_bare_token_has_no_parameters_and_is_not_interactive():
    mapper = _mapper(1, C.STATIONARY_RESOURCE.string, None, ["CLASSIFY_SUBTYPE"])
    assert mapper.get_subtype_classification_parameters() == {}
    classification = SubtypeClassification([mapper])
    assert not classification.is_interactive()
    assert classification.requested_families() == {"resource"}


def test_parameterized_token_switches_the_review_on():
    mapper = _mapper(
        1,
        C.STATIONARY_RESOURCE.string,
        None,
        [{"CLASSIFY_SUBTYPE": {"interactive": True}}],
    )
    assert mapper.get_subtype_classification_parameters() == {"interactive": True}

    process_mapper = _mapper(
        2, C.PROCESS.string, None, [{"CLASSIFY_SUBTYPE": {"interactive": "no"}}]
    )
    classification = SubtypeClassification([mapper, process_mapper])
    assert classification.is_interactive()  # any mapper suffices
    assert classification.requested_families() == {"process", "resource"}


def test_non_subtype_mapper_requests_nothing():
    classification = SubtypeClassification([_mapper(1, C.STATIONARY_RESOURCE.string)])
    assert classification.requested_families() == set()
    assert not classification.is_interactive()


def test_parameterized_classify_subtype_token_passes_the_load_validation():
    """The mapper-load validation accepts the ADR 0041 token form."""
    entry = {"CLASSIFY_SUBTYPE": {"interactive": True}}
    assert _validated_special_handling_entry(entry) is entry
    assert _validated_special_handling_entry("CLASSIFY_SUBTYPE") == "CLASSIFY_SUBTYPE"
    assert _validated_special_handling_entry({"CLASSIFY_SUBTYPE": {}}) == (
        {"CLASSIFY_SUBTYPE": {}}
    )


def test_unknown_classify_subtype_parameter_is_rejected():
    with pytest.raises(ValueError, match="Unknown CLASSIFY_SUBTYPE parameters"):
        _validated_special_handling_entry({"CLASSIFY_SUBTYPE": {"popup": True}})


# ── artifact helpers ────────────────────────────────────────────────────────
def test_artifact_round_trip_and_path_helper(tmp_path):
    spec_path = tmp_path / "models" / "generation" / "pipeline_spec.yaml"
    assert default_subtype_overrides_path(spec_path) == (
        spec_path.parent / "subtype_review" / "subtype_overrides.yml"
    )
    assert load_subtype_overrides(None) is None

    artifact_path = default_subtype_overrides_path(spec_path)
    proposal = {"resource": {"mover_1": C.NON_STATIONARY_RESOURCE.string}}
    overrides = {"resource": {"mover_1": C.STATIONARY_RESOURCE.string}}
    save_subtype_overrides(
        artifact_path, proposal=proposal, overrides=overrides, reviewed_at="2026-11-20"
    )
    assert artifact_path.is_file()  # the review folder was created
    artifact = load_subtype_overrides(artifact_path)
    assert artifact["reviewed_at"] == "2026-11-20"
    assert proposals_equal(artifact["proposal"], proposal)
    assert family_overrides(artifact) == {
        "process": {},
        "resource": {"mover_1": C.STATIONARY_RESOURCE.string},
    }
    assert not proposals_equal(artifact["proposal"], {"resource": {}})
    assert proposals_equal(None, {"process": {}, "resource": {}})


# ── override refinement ──────────────────────────────────────────────────────
def test_resource_override_refines_the_mobility_classification():
    mappers = [
        _mapper(1, C.STATIONARY_RESOURCE.string, None, ["CLASSIFY_SUBTYPE"]),
        _mapper(2, C.STATIONARY_RESOURCE.string, None, ["CLASSIFY_SUBTYPE"]),
        _mapper(6, None, A.EXECUTION_START_TIME.string),
        _mapper(7, None, A.EXECUTION_END_TIME.string),
    ]
    overrides = {"resource": {"mover_1": C.STATIONARY_RESOURCE.string}}
    classification = SubtypeClassification(mappers, subtype_overrides=overrides)
    predicted = classification.classify_resource_subtypes(_event_log(MOVER_EVENTS))
    assert predicted["mover_1"] == C.STATIONARY_RESOURCE.string
    assert predicted["mover_2"] == C.NON_STATIONARY_RESOURCE.string


def test_stale_override_is_warned_about_and_ignored(caplog):
    mappers = [
        _mapper(1, C.STATIONARY_RESOURCE.string, None, ["CLASSIFY_SUBTYPE"]),
        _mapper(2, C.STATIONARY_RESOURCE.string, None, ["CLASSIFY_SUBTYPE"]),
        _mapper(6, None, A.EXECUTION_START_TIME.string),
        _mapper(7, None, A.EXECUTION_END_TIME.string),
    ]
    classification = SubtypeClassification(
        mappers,
        subtype_overrides={
            "resource": {"ghost_resource": C.STATIONARY_RESOURCE.string}
        },
    )
    with caplog.at_level(logging.WARNING):
        predicted = classification.classify_resource_subtypes(_event_log(MOVER_EVENTS))
    assert "ghost_resource" not in predicted
    assert "unknown resource 'ghost_resource'" in caplog.text


def test_process_override_refines_the_process_classification():
    # a process mapper whose default is ValueAddedProcess'; the events all run
    # at the same location, so the computed proposal stays ValueAddedProcess'
    mappers = [
        _mapper(
            1,
            C.VALUE_ADDED_PROCESS.string,
            A.PROCESS.string,
            ["CLASSIFY_SUBTYPE"],
        ),
        _mapper(2, None, A.ORIGIN.string),
        _mapper(3, None, A.DESTINATION.string),
    ]
    log = pd.DataFrame(
        {
            "ValueAddedProcess'_process_1": ["screen_printing", "screen_printing"],
            "origin_2": ["printing_ws", "printing_ws"],
            "destination_3": ["printing_ws", "printing_ws"],
        }
    )

    computed = SubtypeClassification(mappers).classify_process_subtypes(log)
    assert computed["screen_printing"] == C.VALUE_ADDED_PROCESS.string

    overrides = {"process": {"screen_printing": C.PROCESS.string}}
    classification = SubtypeClassification(mappers, subtype_overrides=overrides)
    assert (
        classification.classify_process_subtypes(log)["screen_printing"]
        == C.PROCESS.string  # reviewed override wins over the VAP proposal
    )


# ── SubtypeReview step ──────────────────────────────────────────────────────
def test_step_is_skipped_without_subtype_mappers():
    run = _run_with_source(
        [_mapper(6, None, A.EXECUTION_START_TIME.string)],
        _event_log(MOVER_EVENTS),
        None,
    )
    result = run.run_subtype_review()
    assert result["status"] == StepStatus.SKIPPED


def test_bare_token_auto_approves_and_writes_the_artifact(tmp_path):
    path = tmp_path / "subtype_overrides.yml"
    mappers = [
        _mapper(1, C.STATIONARY_RESOURCE.string, None, ["CLASSIFY_SUBTYPE"]),
        _mapper(2, C.STATIONARY_RESOURCE.string, None, ["CLASSIFY_SUBTYPE"]),
        _mapper(6, None, A.EXECUTION_START_TIME.string),
        _mapper(7, None, A.EXECUTION_END_TIME.string),
    ]
    run = _run_with_source(mappers, _event_log(MOVER_EVENTS), path)

    result = run.run_subtype_review()
    assert result["status"] == StepStatus.DONE

    artifact = load_subtype_overrides(path)
    assert artifact["reviewed_at"] is not None
    assert (
        artifact["proposal"]["resource"]["mover_1"] == C.NON_STATIONARY_RESOURCE.string
    )
    assert family_overrides(artifact)["resource"] == {}

    # second run: proposal unchanged -> idle through without touching the artifact
    second = _run_with_source(mappers, _event_log(MOVER_EVENTS), path)
    result = second.run_subtype_review()
    assert result["status"] == StepStatus.DONE
    assert "unchanged" in result["msg"]


def test_interactive_review_pauses_and_approval_resumes(tmp_path):
    path = tmp_path / "subtype_overrides.yml"
    mappers = _flagged_resource_mappers()
    run = _run_with_source(mappers, _event_log(MOVER_EVENTS), path)

    result = run.run_subtype_review()
    assert result["status"] == StepStatus.REVIEW_PENDING

    artifact = load_subtype_overrides(path)
    assert artifact["reviewed_at"] is None  # proposal written, not reviewed

    # the object level refuses while the review is pending
    generation = run.run_generation_or_integration()
    assert generation["status"] == StepStatus.ERROR
    assert "review pending" in generation["msg"]

    # approval with one correction persists the reviewed overrides
    approval = run.approve_subtype_review(
        resource={"mover_1": C.STATIONARY_RESOURCE.string}
    )
    assert approval["status"] == StepStatus.DONE
    artifact = load_subtype_overrides(path)
    assert artifact["reviewed_at"] is not None
    assert artifact["overrides"]["resource"]["mover_1"] == C.STATIONARY_RESOURCE.string

    # resume: unchanged proposal -> no new pause (interactive ignored)
    resumed = run.run_subtype_review()
    assert resumed["status"] == StepStatus.DONE
    assert "unchanged" in resumed["msg"]


def test_new_data_triggers_a_new_review(tmp_path):
    path = tmp_path / "subtype_overrides.yml"
    mappers = _flagged_resource_mappers()
    run = _run_with_source(mappers, _event_log(MOVER_EVENTS), path)
    assert run.run_subtype_review()["status"] == StepStatus.REVIEW_PENDING
    run.approve_subtype_review()

    # the event log gains a new station -> the proposal changes
    changed = _run_with_source(
        mappers,
        _event_log(MOVER_EVENTS + [("mover_2", "station_9", 500)]),
        path,
    )
    result = changed.run_subtype_review()
    assert result["status"] == StepStatus.REVIEW_PENDING  # review needed again


def test_reverted_override_disappears_on_reapproval(tmp_path):
    path = tmp_path / "subtype_overrides.yml"
    mappers = _flagged_resource_mappers()
    run = _run_with_source(mappers, _event_log(MOVER_EVENTS), path)
    run.run_subtype_review()
    run.approve_subtype_review(resource={"mover_1": C.STATIONARY_RESOURCE.string})

    # second review cycle: the user reverts the correction in the modal —
    # the submitted section replaces the old one, the override must vanish
    changed = _run_with_source(
        mappers,
        _event_log(MOVER_EVENTS + [("mover_2", "station_9", 500)]),
        path,
    )
    changed.run_subtype_review()
    changed.approve_subtype_review(resource={})
    assert family_overrides(load_subtype_overrides(path))["resource"] == {}


def test_approved_overrides_reach_the_object_level(tmp_path):
    """The contract between step and TablePreparation: artifact -> classifier."""
    path = tmp_path / "subtype_overrides.yml"
    mappers = _flagged_resource_mappers()
    run = _run_with_source(mappers, _event_log(MOVER_EVENTS), path)
    run.run_subtype_review()
    run.approve_subtype_review(resource={"mover_1": C.STATIONARY_RESOURCE.string})

    artifact = load_subtype_overrides(path)
    classification = SubtypeClassification(
        mappers, subtype_overrides=family_overrides(artifact)
    )
    predicted = classification.classify_resource_subtypes(_event_log(MOVER_EVENTS))
    assert predicted["mover_1"] == C.STATIONARY_RESOURCE.string  # reviewed class
    assert predicted["mover_2"] == C.NON_STATIONARY_RESOURCE.string  # proposal kept
