# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test module for the distribution column converter.

Usage example:
    pytest -q ofact/twin/repository_services/deserialization/test/test_twin_mapping.py
"""

import pytest

from ofact.twin.repository_services.deserialization.twin_mapping import (
    convert_str_to_distribution,
)
from ofact.twin.state_model.probabilities import (
    NormalDistribution,
    ProbabilityDistribution,
    SingleValueDistribution,
)


def test_converter_parses_the_distribution_notation():
    distribution = convert_str_to_distribution("SingleValueDistribution(1.5)")
    assert isinstance(distribution, SingleValueDistribution)
    assert distribution.get_expected_value() == 1.5


def test_converter_parses_a_normal_distribution_notation():
    distribution = convert_str_to_distribution("NormalDistribution(10, 2)")
    assert isinstance(distribution, NormalDistribution)
    assert distribution.get_expected_value() == 10


def test_converter_passes_numeric_cells_through():
    # legacy ActiveMovingResource speed columns store plain numbers
    assert convert_str_to_distribution(1.0) == 1.0
    assert convert_str_to_distribution(2) == 2


def test_converter_rebuilds_the_dict_form_of_older_writers():
    distribution = convert_str_to_distribution(
        {"version": "1.0.0", "object_type": "SingleValueDistribution", "value": 1.0}
    )
    assert isinstance(distribution, ProbabilityDistribution)
    assert distribution.get_expected_value() == 1.0


def test_converter_rejects_an_unknown_dict_object_type():
    with pytest.raises(Exception):
        convert_str_to_distribution({"object_type": "NoDistribution", "value": 1.0})


def test_converter_rejects_an_unparsable_string():
    with pytest.raises(Exception):
        convert_str_to_distribution("not a distribution")
