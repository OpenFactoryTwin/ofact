# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the dominant value rule of the process time selection (T-0321).

When at least 90 % of the process times lie within ±5 % of the median, the Process
gets a SingleValue model fitted on them; the other times (e.g. lengthened by a
failure) are reported as outliers in the review evidence (ADR 0057).

Usage example:
    pytest -q ofact/env/data_integration/tests/test_process_time_dominance.py
"""

from datetime import datetime, timedelta

import pytest

import ofact.twin.state_model.processes as pro
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model import (
    ProcessTimeModelUpdate,
    dominant_times,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model_review import (
    load_process_time_model_overrides,
)
from ofact.env.data_integration.tests.test_process_time_model_review import (
    _minimal_process,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact.twin.state_model.process_models import (
    SimpleNormalDistributedProcessTimeModel,
    SimpleSingleValueDistributedProcessTimeModel,
)


def _executions(process, seconds: list[float]) -> list:
    start = datetime(2026, 12, 7, 7)
    return [
        pro.ProcessExecution(
            event_type=ProcessExecutionTypes.ACTUAL,
            process=process,
            executed_start_time=start + timedelta(hours=index),
            executed_end_time=start + timedelta(hours=index, seconds=duration),
        )
        for index, duration in enumerate(seconds)
    ]


def _proposal(tmp_path, seconds: list[float], **settings) -> tuple:
    artifact_path = tmp_path / "process_time_model_review" / "overrides.yml"
    process = _minimal_process()
    update = ProcessTimeModelUpdate(review_overrides_path=artifact_path, **settings)
    update.create_model(
        process=process,
        process_executions=_executions(process, seconds),
        state_model=None,
    )
    artifact = load_process_time_model_overrides(artifact_path)
    return process.lead_time_controller.process_time_model, artifact["proposal"][
        "Test Process"
    ]


def test_the_times_near_the_median_are_split_from_the_others():
    near, others = dominant_times([420.0, 3120.0, 430.0, 400.0, 380.0])

    assert near == [420.0, 430.0, 400.0]
    assert others == [3120.0, 380.0]


def test_a_dominant_value_makes_single_value_and_reports_the_outliers(tmp_path):
    model, proposal = _proposal(tmp_path, [420.0] * 18 + [3120.0] * 2)

    assert isinstance(model, SimpleSingleValueDistributedProcessTimeModel)
    assert model.value == pytest.approx(420.0)
    assert proposal["model_type"] == "SingleValue"
    assert proposal["evidence"]["outliers"] == [3120.0, 3120.0]


def test_below_the_share_the_selection_is_as_before(tmp_path):
    _model, proposal = _proposal(
        tmp_path, [420.0] * 17 + [3120.0] * 3, outlier_handling=False
    )

    assert proposal["model_type"] != "SingleValue"
    assert "outliers" not in proposal["evidence"]


def test_an_explicit_model_type_wins_over_the_dominant_value(tmp_path):
    model, proposal = _proposal(
        tmp_path, [420.0] * 18 + [3120.0] * 2, model_type="NormalDistribution"
    )

    assert isinstance(model, SimpleNormalDistributedProcessTimeModel)
    assert proposal["model_type"] == "NormalDistribution"
