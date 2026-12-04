# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the round-trip test of optional resource failure models (T-0142).

A ResourceFailureController is optional on a resource; when set, it must survive
saving and loading as Static State Model (xlsx) and as Dynamic State Model (pkl).

Usage example:
    pytest -q ofact/twin/repository_services/serialization/test/test_resource_failure_round_trip.py
"""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)
from ofact.twin.state_model.probabilities import SingleValueDistribution
from ofact.twin.state_model.resource_models import (
    ResourceFailureController,
    ResourceFailureModel,
)

_STATE_DIR = (
    Path(__file__).resolve().parents[5] / "projects" / "t_shirt" / "models" / "state"
)
_T_SHIRT_XLSX = _STATE_DIR / "t_shirt_factory.xlsx"
# a model with failure definitions; generated models derive none (T-0313, T-0329)
_FAILURES_XLSX = _STATE_DIR / "t_shirt_factory_no_flexibility_dtg_printer_failures.xlsx"


def _load_xlsx(path):
    return deserialize_state_model(source_file_path=path, deserialization_required=True)


def _resource(state_model, name):
    return next(r for r in state_model.get_all_resources() if r.name == name)


@pytest.fixture
def state_model_with_failure():
    state_model = _load_xlsx(_T_SHIRT_XLSX)
    resource = state_model.get_stationary_resources()[0]
    model = ResourceFailureModel(
        mean_time_to_failure=SingleValueDistribution(3600.0),
        mean_time_to_repair=SingleValueDistribution(600.0),
        external_identifications={"static_model": ["_round_trip_rfm"]},
    )
    resource._resource_failure_controller = ResourceFailureController(
        resource_failure_model=model,
        external_identifications={"static_model": ["_round_trip_rfc"]},
    )
    others = [r.name for r in state_model.get_all_resources() if r is not resource]
    return state_model, resource.name, others


def _assert_failure_kept(state_model, name):
    controller = _resource(state_model, name)._resource_failure_controller
    assert isinstance(controller, ResourceFailureController)
    model = controller._resource_failure_model
    assert model._mean_time_to_failure.get_expected_value() == 3600.0
    assert model._mean_time_to_repair.get_expected_value() == 600.0


def _assert_only_failure_controller(state_model, others):
    with_controller = [
        r
        for r in state_model.get_all_resources()
        if r._resource_failure_controller is not None
    ]
    assert len(with_controller) == 1
    assert len(state_model.get_all_resources()) == len(others) + 1


def test_static_round_trip_keeps_the_failure_controller(
    state_model_with_failure, tmp_path
):
    state_model, name, _ = state_model_with_failure
    target = tmp_path / "model.xlsx"
    serialize_state_model(state_model=state_model, target_file_path=target)
    _assert_failure_kept(_load_xlsx(target), name)


def test_static_round_trip_keeps_resources_without_failure_controller(
    state_model_with_failure, tmp_path
):
    state_model, _, others = state_model_with_failure
    target = tmp_path / "model.xlsx"
    serialize_state_model(state_model=state_model, target_file_path=target)
    _assert_only_failure_controller(_load_xlsx(target), others)


def test_dynamic_round_trip_keeps_the_failure_controller(
    state_model_with_failure, tmp_path
):
    state_model, name, _ = state_model_with_failure
    target = tmp_path / "model.pkl"
    serialize_state_model(
        state_model=state_model, target_file_path=target, dynamics=True
    )
    reloaded = deserialize_state_model(
        source_file_path=target, persistence_format="pkl", dynamics=True
    )
    _assert_failure_kept(reloaded, name)


def test_dynamic_round_trip_keeps_resources_without_failure_controller(
    state_model_with_failure, tmp_path
):
    state_model, _, others = state_model_with_failure
    target = tmp_path / "model.pkl"
    serialize_state_model(
        state_model=state_model, target_file_path=target, dynamics=True
    )
    reloaded = deserialize_state_model(
        source_file_path=target, persistence_format="pkl", dynamics=True
    )
    _assert_only_failure_controller(reloaded, others)


def _without_failure_definitions(source: Path, target: Path) -> None:
    """A copy whose resources keep their controller labels, the definitions gone."""
    workbook = openpyxl.load_workbook(source)
    sheet = workbook["ResourceFailureModel"]
    # rows 1-2 are the header, the definitions follow
    sheet.delete_rows(3, sheet.max_row)
    workbook.save(target)


def test_undefined_controller_label_loads_as_none_with_warning(tmp_path):
    copy = tmp_path / "failures.xlsx"
    _without_failure_definitions(_FAILURES_XLSX, copy)
    assert pd.read_excel(copy, "ResourceFailureModel", header=1).dropna(how="all").empty
    with pytest.warns(UserWarning, match="ResourceFailureController"):
        state_model = _load_xlsx(copy)
    assert not any(
        isinstance(r._resource_failure_controller, str)
        for r in state_model.get_all_resources()
    )


def test_dynamic_round_trip_keeps_a_value_added_process_without_feature(tmp_path):
    state_model = _load_xlsx(_T_SHIRT_XLSX)
    process = next(
        p
        for p in state_model.get_all_processes()
        if type(p).__name__ == "ValueAddedProcess"
    )
    process.feature = None
    target = tmp_path / "model.pkl"
    serialize_state_model(
        state_model=state_model, target_file_path=target, dynamics=True
    )
    reloaded = deserialize_state_model(
        source_file_path=target, persistence_format="pkl", dynamics=True
    )
    same = next(p for p in reloaded.get_all_processes() if p.name == process.name)
    assert same.feature is None
