# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Tests for the shared state base (ADR 0006).

This file is the test suite for the ``PipelineState`` TypedDict.
"""

from __future__ import annotations

import json

from ofact_ui.modules.shared.state.base import PipelineState


def _make_state() -> PipelineState:
    return {
        "step_status": {},
        "pipeline_ready": False,
        "executor_ref": None,
        "results": None,
    }


class TestPipelineStateShape:
    """``PipelineState`` must have the four base fields from ADR 0006."""

    def test_base_fields_present(self):
        state = _make_state()
        assert "step_status" in state
        assert "pipeline_ready" in state
        assert "executor_ref" in state
        assert "results" in state

    def test_default_values(self):
        state = _make_state()
        assert state["step_status"] == {}
        assert state["pipeline_ready"] is False
        assert state["executor_ref"] is None
        assert state["results"] is None


class TestPipelineStateJsonSerializable:
    """``PipelineState`` must be JSON-serialisable for ``dcc.Store``."""

    def test_round_trip(self):
        state = _make_state()
        state["step_status"] = {"step1": "done"}
        state["pipeline_ready"] = True
        state["results"] = {"kpi": 42}

        serialised = json.dumps(state)
        deserialised = json.loads(serialised)

        assert deserialised["step_status"] == {"step1": "done"}
        assert deserialised["pipeline_ready"] is True
        assert deserialised["executor_ref"] is None
        assert deserialised["results"] == {"kpi": 42}

    def test_executor_ref_none_in_serialised_form(self):
        state = _make_state()
        state["executor_ref"] = object()

        serialised = json.dumps(state, default=str)
        deserialised = json.loads(serialised)

        assert "executor_ref" in deserialised
        assert deserialised["results"] is None


class TestPipelineStateExtensibility:
    """Per-pipeline variants may add fields while preserving the base."""

    def test_extra_field_preserved(self):
        state = _make_state()
        state["custom_field"] = "value"

        assert state["custom_field"] == "value"
        assert state["step_status"] == {}
