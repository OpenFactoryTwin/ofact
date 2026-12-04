# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the manual model generation mapper.

Usage example:
    pytest -q ofact_ui/tests/modules/manual_model_generation/test_mapper.py
"""

import pytest

from ofact.twin.state_model.resource_models import ResourceFailureController
from ofact_ui.modules.manual_model_generation.mapper import (
    DTObjectInputAttributesMapper,
    EditorTypes,
)

_RESOURCE_CLASSES = [
    "Resource",
    "StationaryResource",
    "Storage",
    "WorkStation",
    "Warehouse",
    "ConveyorBelt",
    "NonStationaryResource",
    "ActiveMovingResource",
    "PassiveMovingResource",
]


@pytest.mark.parametrize("class_name", _RESOURCE_CLASSES)
def test_resource_failure_controller_is_a_dropdown(class_name):
    settings = DTObjectInputAttributesMapper.get_init_parameter_editor_settings(
        class_name
    )
    controller = settings["resource_failure_controller"]
    assert (controller.editor_type, controller.allowed_types) == (
        EditorTypes.DROPDOWN,
        [ResourceFailureController],
    )
