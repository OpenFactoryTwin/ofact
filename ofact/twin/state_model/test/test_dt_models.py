# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the base classes DTModel and StaticModelController.

A ResourceFailureModel with its ResourceFailureController serves as the
concrete DTModel / StaticModelController pair.

Usage example:
    pytest -q ofact/twin/state_model/test/test_dt_models.py
"""

import pytest

from ofact.twin.state_model.probabilities import SingleValueDistribution
from ofact.twin.state_model.resource_models import (
    ResourceFailureController,
    ResourceFailureModel,
)


def _model(is_re_trainable=False):
    return ResourceFailureModel(
        mean_time_to_failure=SingleValueDistribution(100),
        mean_time_to_repair=SingleValueDistribution(10),
        is_re_trainable=is_re_trainable,
    )


def test_a_model_is_not_re_trainable_by_default():
    assert not _model().is_re_trainable()
    assert _model(is_re_trainable=True).is_re_trainable()


def test_a_model_without_the_attribute_is_not_re_trainable():
    model = _model(is_re_trainable=True)
    del model._is_re_trainable

    assert not model.is_re_trainable()


def test_the_controller_reports_the_re_trainability_of_its_model():
    assert not ResourceFailureController(_model()).model_is_re_trainable()
    assert ResourceFailureController(
        _model(is_re_trainable=True)
    ).model_is_re_trainable()


def test_a_controller_without_a_re_trainable_model_skips_the_learning_steps():
    controller = ResourceFailureController(_model())

    controller.save_model()
    controller.update_initial()
    controller.update_learning_parameters(digital_twin_model=None)
    controller.delete_run_time_attributes()
    controller.set_digital_twin(digital_twin_model=None)

    assert controller.get_model().get_time_to_next_failure() == 100


def test_a_controller_refuses_a_model_without_re_trainability():
    controller = ResourceFailureController(_model())
    controller._resource_failure_model = SingleValueDistribution(1)

    with pytest.raises(Exception):
        controller.model_is_re_trainable()
