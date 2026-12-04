# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the round-trip test of the ActiveMovingResource speed column.

A speed is a float or a ProbabilityDistribution (ADR 0040); both forms must
survive saving and loading as Static State Model (xlsx) and as Dynamic State
Model (pkl). The legacy dict-shaped cell content of older writers must load
back as a distribution as well.

Usage example:
    pytest -q ofact/twin/repository_services/serialization/test/test_amr_speed_round_trip.py
"""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest

from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)
from ofact.twin.state_model.entities import ActiveMovingResource
from ofact.twin.state_model.probabilities import (
    ProbabilityDistribution,
    SingleValueDistribution,
)

_STATE_DIR = (
    Path(__file__).resolve().parents[5] / "projects" / "t_shirt" / "models" / "state"
)
_T_SHIRT_XLSX = _STATE_DIR / "t_shirt_factory.xlsx"


def _load_xlsx(path):
    return deserialize_state_model(source_file_path=path, deserialization_required=True)


def _add_amr(state_model, speed) -> str:
    entity_type = state_model.get_active_moving_resources()[0].entity_type
    amr = ActiveMovingResource(
        name="Round Trip AGV",
        entity_type=entity_type,
        speed=speed,
        external_identifications={"static_model": ["_round_trip_agv"]},
    )
    state_model.add_active_moving_resource(amr)
    return amr.name


def _resource(state_model, name):
    return next(r for r in state_model.get_all_resources() if r.name == name)


@pytest.fixture
def state_model_with_moving_agv():
    state_model = _load_xlsx(_T_SHIRT_XLSX)
    _add_amr(state_model, SingleValueDistribution(2.5))
    return state_model


def test_static_round_trip_keeps_a_distribution_speed(
    state_model_with_moving_agv, tmp_path
):
    target = tmp_path / "model.xlsx"
    serialize_state_model(
        state_model=state_model_with_moving_agv, target_file_path=target
    )
    reloaded = _load_xlsx(target)
    speed = _resource(reloaded, "Round Trip AGV").speed
    assert isinstance(speed, ProbabilityDistribution)
    assert speed.get_expected_value() == 2.5


def test_static_round_trip_keeps_a_numeric_speed(tmp_path):
    state_model = _load_xlsx(_T_SHIRT_XLSX)
    _add_amr(state_model, 3.5)
    target = tmp_path / "model.xlsx"
    serialize_state_model(state_model=state_model, target_file_path=target)
    reloaded = _load_xlsx(target)
    speed = _resource(reloaded, "Round Trip AGV").speed
    assert speed == 3.5


def test_static_round_trip_loads_the_legacy_dict_speed_cell(tmp_path):
    """Older writers stored the distribution dict as a string; it loads back."""
    state_model = _load_xlsx(_T_SHIRT_XLSX)
    _add_amr(state_model, SingleValueDistribution(1.0))
    target = tmp_path / "model.xlsx"
    serialize_state_model(state_model=state_model, target_file_path=target)

    workbook = openpyxl.load_workbook(target)
    sheet = workbook["ActiveMovingResource"]
    header = [cell.value for cell in sheet[2]]
    speed_column = next(
        i for i, title in enumerate(header) if title and "speed" in title.lower()
    )
    for row in sheet.iter_rows(min_row=5):
        if row[speed_column].value is not None:
            row[speed_column].value = str(
                {
                    "version": "1.0.0",
                    "object_type": "SingleValueDistribution",
                    "value": 1.0,
                }
            )
    workbook.save(target)

    reloaded = _load_xlsx(target)
    speed = _resource(reloaded, "Round Trip AGV").speed
    assert isinstance(speed, ProbabilityDistribution)
    assert speed.get_expected_value() == 1.0


def test_dynamic_round_trip_keeps_a_distribution_speed(
    state_model_with_moving_agv, tmp_path
):
    target = tmp_path / "model.pkl"
    serialize_state_model(
        state_model=state_model_with_moving_agv, target_file_path=target, dynamics=True
    )
    reloaded = deserialize_state_model(
        source_file_path=target, persistence_format="pkl", dynamics=True
    )
    speed = _resource(reloaded, "Round Trip AGV").speed
    assert isinstance(speed, ProbabilityDistribution)
    assert speed.get_expected_value() == 2.5
