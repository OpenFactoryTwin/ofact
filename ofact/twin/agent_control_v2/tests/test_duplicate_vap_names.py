# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the warning for value-added Processes that share a name (E-025 F22).

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_duplicate_vap_names.py
"""

from pathlib import Path

import pytest

from ofact.twin.agent_control_v2.simulate import duplicate_vap_name_warnings
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact.twin.state_model.processes import ValueAddedProcess

_STATE = Path(__file__).resolve().parents[4] / "projects/t_shirt/models/state"


def _load(name):
    return deserialize_state_model(
        source_file_path=_STATE / f"{name}.xlsx", deserialization_required=True
    )


@pytest.fixture(scope="module")
def new_product():
    return _load("t_shirt_factory_new_product")


def test_the_new_product_model_has_unique_vap_names(new_product):
    assert duplicate_vap_name_warnings(new_product) == []


def test_several_good_receipts_are_no_reason_to_warn():
    assert duplicate_vap_name_warnings(_load("t_shirt_factory")) == []


def test_two_vaps_with_one_name_are_reported(new_product):
    vaps = sorted(
        (
            p
            for p in new_product.get_all_processes()
            if isinstance(p, ValueAddedProcess)
        ),
        key=lambda p: p.name,
    )
    double = next(p for p in vaps if p.name == "produce black t shirt (double)")
    double.name = "produce black t shirt"
    try:
        warnings = duplicate_vap_name_warnings(new_product)
    finally:
        double.name = "produce black t shirt (double)"
    assert len(warnings) == 1
    assert "'produce black t shirt' is used by 2 Processes" in warnings[0]
    assert "double_black_t_shirt_vap" in warnings[0]
