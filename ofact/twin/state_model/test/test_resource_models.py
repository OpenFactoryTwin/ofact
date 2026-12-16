# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the resource failure models of the State Model.

The ResourceFailureModel samples operating and repair times; the
ResourceFailureController runs the failure / repair cycle of a resource
(ADR 0036). Single value distributions make the cycle exact: a failure every
100 s of operation, 10 s repair.

Usage example:
    pytest -q ofact/twin/state_model/test/test_resource_models.py
"""

from datetime import datetime, timedelta

import pytest

from ofact.twin.state_model import entities as ent
from ofact.twin.state_model.probabilities import SingleValueDistribution
from ofact.twin.state_model.resource_models import (
    ResourceFailureController,
    ResourceFailureModel,
)

_START = datetime(2026, 1, 1)


def _model(time_to_failure=100, repair=10):
    return ResourceFailureModel(
        mean_time_to_failure=SingleValueDistribution(time_to_failure),
        mean_time_to_repair=SingleValueDistribution(repair),
    )


def _at(seconds):
    return _START + timedelta(seconds=seconds)


def test_the_model_samples_operating_and_repair_times():
    model = _model()

    assert model.get_time_to_next_failure() == 100
    assert model.get_repair_duration() == 10
    assert model.get_expected_repair_duration() == 10


def test_a_resource_is_available_until_its_first_failure():
    controller = ResourceFailureController(_model())

    assert controller.get_next_available_time(_START) is None
    assert controller.get_next_available_time(_at(99)) is None


def test_a_failed_resource_is_available_again_after_the_repair():
    controller = ResourceFailureController(_model())
    controller.get_next_available_time(_START)

    assert controller.get_next_available_time(_at(100)) == _at(110)
    assert controller.get_next_available_time(_at(115)) is None


def test_the_cycle_continues_after_a_repair():
    controller = ResourceFailureController(_model())
    controller.get_next_available_time(_START)

    # failures at 100 and 210 (100 s operation after the repair until 110)
    assert controller.get_next_available_time(_at(215)) == _at(220)


def test_the_downtime_of_a_work_window_counts_every_repair_in_it():
    controller = ResourceFailureController(_model())
    controller.get_next_available_time(_START)

    # 250 s of work from the start: failures after 100 s and 200 s of work
    assert controller.get_repair_downtime_during_window(_START, 250) == 20


def test_a_window_before_the_next_failure_has_no_downtime():
    controller = ResourceFailureController(_model())
    controller.get_next_available_time(_START)

    assert controller.get_repair_downtime_during_window(_START, 50) == 0


def test_a_copied_controller_starts_its_own_cycle():
    controller = ResourceFailureController(_model())
    controller.get_next_available_time(_START)
    controller.get_next_available_time(_at(100))

    copied = controller.copy()

    assert copied.get_model() is not controller.get_model()
    assert copied.get_next_available_time(_at(100)) is None


def test_a_resource_without_a_failure_controller_has_no_failure_downtime():
    station = ent.WorkStation("printer", ent.EntityType("station"), capacity=1)

    assert station.get_failure_downtime(3600) == 0.0


def test_failure_downtime_with_a_controller_is_not_supported():
    station = ent.WorkStation(
        "printer",
        ent.EntityType("station"),
        capacity=1,
        resource_failure_controller=ResourceFailureController(_model()),
    )

    with pytest.raises(NotImplementedError):
        station.get_failure_downtime(3600)
