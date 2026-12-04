# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the verification of a proposal by Simulation (T-0222).

A small t_shirt run (2 Orders, 1 h) on a project copy is repeated as base and as variant
with a second DTG printer; the run is time-boxed.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_variant_check.py
"""

import shutil
import time
from pathlib import Path

import pytest

from ofact.cross_cutting.llm.model import ToolCall
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.analytics.callbacks import runtime, variant_check
from ofact_ui.modules.factotum.agent import (
    assistant_registry,
    is_verification,
    proposal_card_data,
    verification_update,
)
from ofact_ui.modules.shared import current_state_model

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_ADAPTION = {"template": "dtg_printer_ws"}


@pytest.fixture
def project(tmp_path):
    for sub in ("models/state", "models/scenarios", "models/agents"):
        (tmp_path / sub).mkdir(parents=True)
    shutil.copy(
        _T_SHIRT / "models/state/t_shirt_factory.xlsx",
        tmp_path / "models/state/t_shirt_factory.xlsx",
    )
    shutil.copy(
        _T_SHIRT / "models/scenarios/t_shirt.yaml", tmp_path / "models/scenarios"
    )
    shutil.copy(
        _T_SHIRT / "models/agents/t_shirt_agents_v2.yaml", tmp_path / "models/agents"
    )
    return tmp_path


@pytest.fixture
def column(project):
    """Column V1: a finished simulation of the copied t_shirt project."""
    saved = (dict(runtime.STATE_MODELS), dict(runtime.COLUMN_INFO))
    params = {
        "agents_file": "t_shirt.yaml",
        "factory_file": "t_shirt_factory",
        "order_amount": 2,
        "start_datetime": "2025-07-04T07:00",
        "hours": 1,
        "mode": "simulation",
    }
    runtime.STATE_MODELS["sa-v1"] = deserialize_state_model(
        source_file_path=project / "models/state/t_shirt_factory.xlsx",
        deserialization_required=True,
    )
    runtime.COLUMN_INFO["sa-v1"] = {
        "label": "V1",
        "mode": "simulation",
        "params": params,
        "scenario_path": project,
    }
    yield params
    runtime.STATE_MODELS.clear()
    runtime.STATE_MODELS.update(saved[0])
    runtime.COLUMN_INFO.clear()
    runtime.COLUMN_INFO.update(saved[1])


def test_request_is_validated_and_runs_nothing(column):
    checks = len(variant_check.CHECKS)
    request = variant_check.variant_request("V1", "new_resource", _ADAPTION)
    assert request == {
        "kind": "simulate_variant",
        "column": "V1",
        "adaption": {
            "kind": "new_resource",
            "name": "dtg_printer2_ws",
            "template": "dtg_printer_ws",
        },
    }
    assert len(variant_check.CHECKS) == checks


def test_a_replay_column_cannot_be_verified(column):
    runtime.COLUMN_INFO["sa-v1"]["mode"] = "replay"
    with pytest.raises(ValueError, match="no simulation run"):
        variant_check.variant_request("V1", "new_resource", _ADAPTION)


def test_a_column_on_the_unsaved_current_model_cannot_be_verified(column):
    column["factory_file"] = current_state_model.CURRENT_MODEL_OPTION
    with pytest.raises(ValueError, match="unsaved current StateModel"):
        variant_check.variant_request("V1", "new_resource", _ADAPTION)


def test_an_invalid_adaption_is_rejected(column):
    with pytest.raises(ValueError):
        variant_check.variant_request("V1", "new_resource", {"template": "laser"})


def test_the_tool_gives_a_request_card_with_the_simulate_button(column):
    registry = assistant_registry()
    result = registry.call(
        ToolCall(
            "c1",
            "simulate_variant",
            {"column": "V1", "kind": "new_resource", "parameters": _ADAPTION},
        )
    )
    assert not registry.is_read_only("simulate_variant") and not result.error
    payload = result.proposal.to_dict()
    assert is_verification(payload)
    assert proposal_card_data(payload)["title"].startswith(
        "Prüfung per Simulation – Spalte V1: Basis vs. A new resource"
    )


def test_confirmed_check_runs_base_and_variant_and_reports_the_difference(
    column, project
):
    before = (project / "models/state/t_shirt_factory.xlsx").stat().st_mtime_ns
    request = variant_check.variant_request("V1", "new_resource", _ADAPTION)
    check_id = variant_check.start_check(request)
    deadline = time.time() + 600
    line, final = verification_update(check_id)
    while final is None and time.time() < deadline:
        assert line.startswith("Prüfung läuft")
        time.sleep(2)
        line, final = verification_update(check_id)
    assert final is not None, "the check did not finish in time"
    assert final.startswith("Prüfung per Simulation – Spalte V1")
    status = variant_check.check_status(check_id)
    assert status["status"] == "done", status
    assert "delivery_reliability" in status["result"]["comparison"]["kpis"]
    assert (project / "models/state/t_shirt_factory.xlsx").stat().st_mtime_ns == before
