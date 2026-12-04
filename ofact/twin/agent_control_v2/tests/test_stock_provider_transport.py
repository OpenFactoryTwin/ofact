# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for StockProvider.transport_process with two stations (T-0144).

With a second screen printer in the Transition Models (duplicated station or
resource pool), a ValueAddedProcess lists both stations as origin and
destination; it must not be taken for a transport between them.

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_stock_provider_transport.py
"""

from pathlib import Path

import pytest

from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.services.stock_provider import StockProvider
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact.twin.state_model.processes import ValueAddedProcess

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "t_shirt_factory.xlsx"
)


@pytest.fixture(scope="module")
def two_printers():
    state_model = deserialize_state_model(
        source_file_path=_T_SHIRT_XLSX, deserialization_required=True
    )
    copy = StateModelAdaption(state_model).duplicate_resource(
        "screen_printer_ws", "screen_printer2_ws"
    )
    source = next(
        r
        for r in state_model.get_all_resources()
        if r.external_identifications["static_model"] == ["_screen_printer_ws"]
    )
    return state_model, source, copy


def test_a_value_added_process_is_no_transport_between_two_stations(two_printers):
    state_model, source, copy = two_printers
    process = StockProvider(state_model).transport_process(source, copy)
    assert not isinstance(process, ValueAddedProcess)


def test_the_station_change_uses_a_transport_process(two_printers):
    state_model, source, copy = two_printers
    process = StockProvider(state_model).transport_process(source, copy)
    assert process is not None
    assert source in process.get_possible_origins()
    assert copy in process.get_possible_destinations()
