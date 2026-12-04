# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the read-only column results for the assistant (T-0218).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_column_results.py
"""

import contextlib
import io
from pathlib import Path

import pytest

from ofact.cross_cutting.llm.model import ToolCall
from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact_ui.modules.analytics.callbacks import column_results, runtime
from ofact_ui.modules.factotum.agent import assistant_registry, page_context

_S4 = (
    Path(__file__).resolve().parents[4] / "projects/t_shirt/data/t_shirt_factory_S4.pkl"
)


@pytest.fixture(scope="module")
def executed():
    with contextlib.redirect_stdout(io.StringIO()):
        return deserialize_state_model(_S4, dynamics=True)


@pytest.fixture
def columns(executed):
    """S1 done (Replay), S2 running, S3 queued, S4 failed; sa-s9 removed (info only)."""
    stores = (
        runtime.STATE_MODELS,
        runtime.SIMULATION_RUNNING,
        runtime.SIMULATION_ERRORS,
        runtime.COLUMN_INFO,
    )
    saved = [dict(store) for store in stores] + [list(runtime.SIMULATION_QUEUE)]
    for store in stores:
        store.clear()
    runtime.SIMULATION_QUEUE.clear()
    for prefix, label, mode in (
        ("sa-s1", "S1", "replay"),
        ("sa-s2", "S2", "simulation"),
        ("sa-s3", "S3", "simulation"),
        ("sa-s4", "S4", "simulation"),
        ("sa-s9", "S9", "replay"),
    ):
        runtime.COLUMN_INFO[prefix] = {
            "label": label,
            "mode": mode,
            "schedule_name": "baseline",
        }
    runtime.STATE_MODELS["sa-s1"] = executed
    runtime.SIMULATION_RUNNING["sa-s2"] = True
    runtime.SIMULATION_QUEUE.append({"prefix": "sa-s3"})
    runtime.SIMULATION_ERRORS["sa-s4"] = "boom"
    yield
    for store, old in zip(stores, saved):
        store.clear()
        store.update(old)
    runtime.SIMULATION_QUEUE[:] = saved[-1]


def test_overview_lists_columns_by_label_with_status(columns):
    assert [(c["column"], c["status"]) for c in column_results.column_overview()] == [
        ("S1", "done"),
        ("S2", "running"),
        ("S3", "queued"),
        ("S4", "failed"),
    ]


def test_only_finished_columns_carry_a_state_model(columns, executed):
    assert column_results.column_state_models() == {"S1": executed}


def test_a_label_used_twice_gets_its_prefix(columns, executed):
    runtime.COLUMN_INFO["sa-s5"] = {"label": "S1", "mode": "replay"}
    runtime.STATE_MODELS["sa-s5"] = executed
    assert sorted(column_results.column_state_models()) == ["S1 (sa-s1)", "S1 (sa-s5)"]


def test_factotum_reads_facts_of_a_column(columns):
    result = assistant_registry().call(ToolCall("c1", "kpis", {"column": "S1"}))
    assert not result.error and "delivery_reliability" in result.content


def test_a_running_column_gives_a_clear_hint(columns):
    result = assistant_registry().call(ToolCall("c1", "kpis", {"column": "S2"}))
    assert result.error and "status: running" in result.content


def test_list_columns_shows_the_overview(columns):
    result = assistant_registry().call(ToolCall("c1", "list_columns", {}))
    assert '"column": "S3"' in result.content and '"status": "queued"' in result.content


def test_fact_tools_are_read_only(columns):
    from ofact.planning_services.assistant.facts import TOOLS

    registry = assistant_registry()
    assert all(registry.is_read_only(name) for name in TOOLS)
    # the write tools only propose / request; they never apply or run (T-0220, T-0222)
    assert {t.name for t in registry.tools() if not registry.is_read_only(t.name)} == {
        "propose_adaption",
        "simulate_variant",
    }


def test_page_context_names_columns_by_label(columns):
    assert "S1 (done, replay)" in page_context()
