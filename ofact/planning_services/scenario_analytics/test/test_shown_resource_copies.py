# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that copies of shown Resources appear in the charts (E-025 F24, T-0247).

Usage example:
    pytest -q ofact/planning_services/scenario_analytics/test/test_shown_resource_copies.py
"""

import contextlib
import io
from pathlib import Path

import pytest

from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model as deserialize_dynamic,
)
from ofact.planning_services.scenario_analytics import scenario_kpis
from ofact.planning_services.scenario_generation.adaption_proposals import (
    NewResourceProposal,
)
from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.repository_services.persistence import deserialize_state_model

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects/t_shirt"
_FACTORY = _T_SHIRT / "models/state/t_shirt_factory.xlsx"
_SHOWN = ["Screen Printer", "Direct to Garment Printer", "Main Warehouse"]
_COPY = "Direct to Garment Printer (dtg_printer2_ws)"


@pytest.fixture(scope="module")
def with_copy():
    state_model = deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )
    NewResourceProposal(name="dtg_printer2_ws", template="dtg_printer_ws").apply(
        StateModelAdaption(state_model)
    )
    return state_model


def test_the_copy_of_a_shown_resource_is_in_the_utilization():
    with contextlib.redirect_stdout(io.StringIO()):
        executed = deserialize_dynamic(
            _T_SHIRT / "data/t_shirt_factory_S4.pkl", dynamics=True
        )
    NewResourceProposal(name="dtg_printer2_ws", template="dtg_printer_ws").apply(
        StateModelAdaption(executed)
    )
    chart = scenario_kpis.create_utilization_chart(executed, shown_resources=_SHOWN)
    names = set(chart[chart.columns[0]])
    assert _COPY in names
    assert "White T Shirt" not in names  # not listed, not a copy of a listed one


def test_the_shown_names_include_copies(with_copy):
    names = {resource.name for resource in with_copy.get_all_resources()}
    shown = scenario_kpis.shown_with_copies(_SHOWN, names)
    assert _COPY in shown and "Screen Printer" in shown


def test_without_a_filter_nothing_changes(with_copy):
    assert scenario_kpis.shown_with_copies(None, {"A", "A (b)"}) is None
