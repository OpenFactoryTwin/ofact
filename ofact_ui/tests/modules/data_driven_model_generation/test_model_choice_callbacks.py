# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the config-picker attention blink.

It exercises ``blink_config_picker`` as a pure function of
(mode, project_path, config_value): with a project selected on the
data-driven path, the empty config dropdown in the Model Generation header
gets the ``mg-attention-blink`` class; choosing a config removes it.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_model_choice_callbacks.py
"""

from ofact_ui.modules.data_driven_model_generation.callbacks.model_choice_callbacks import (
    blink_config_picker,
)


_MODE_FROM_DATA = "from_data"
_PROJECT = "/projects/t_shirt"
_CONFIG = f"{_PROJECT}/models/generation/run13.yaml"


def test_blinks_when_project_selected_without_config():
    assert blink_config_picker(_MODE_FROM_DATA, _PROJECT, None) == "mg-attention-blink"


def test_stops_blinking_once_a_config_is_chosen():
    assert blink_config_picker(_MODE_FROM_DATA, _PROJECT, _CONFIG) == ""


def test_new_config_sentinel_stops_the_blink():
    assert blink_config_picker(_MODE_FROM_DATA, _PROJECT, "__new__") == ""


def test_no_blink_before_a_project_is_selected():
    assert blink_config_picker(_MODE_FROM_DATA, "", None) == ""


def test_no_blink_in_manual_mode():
    assert blink_config_picker("manual", _PROJECT, None) == ""
