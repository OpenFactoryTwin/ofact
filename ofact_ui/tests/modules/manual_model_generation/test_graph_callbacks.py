# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite of the level 3 graph refresh callbacks.

Importing ``callbacks.py`` registers both graph callbacks on the shared Dash
app, so collection doubles as a registration check (MG precedent:
``test_column_callbacks.py``). Callback bodies stay free of ``dash.ctx`` and
are called as plain functions; rendering tests use the real t_shirt scenario
workbook loaded once per module.

Usage example:
    pytest ofact_ui/tests/modules/manual_model_generation -q
"""

from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path

import plotly.graph_objects as go
import pytest
from dash.exceptions import PreventUpdate

from ofact_ui.modules.manual_model_generation.callbacks import (
    _render_graphs,
    refresh_model_adaption_graphs,
    update_model_adaption_graphs,
)
from ofact_ui.modules.manual_model_generation.control_adaption import control_adaption
from ofact_ui.modules.data_driven_model_generation.dash_app import app

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "generated_model.xlsx"
)


@pytest.fixture(scope="module")
def t_shirt_state_model(tmp_path_factory):
    """Load the t_shirt scenario workbook as the active MAD state model."""
    state_dir = tmp_path_factory.mktemp("proj") / "models" / "state"
    state_dir.mkdir(parents=True)
    target = state_dir / "generated_model.xlsx"
    shutil.copy(_T_SHIRT_XLSX, target)
    assert control_adaption.load_state_model(str(target)) == "ok"
    yield control_adaption.get_state_model()
    control_adaption.reset()


def _fake_missing_state_model(monkeypatch):
    """Make ``get_state_model`` return None without importing MG pipeline_runner."""
    monkeypatch.setattr(control_adaption, "_state_model", None)

    class _NoModelState:
        def get_state_model(self):
            return None

    fake_module = types.ModuleType(
        "ofact_ui.modules.data_driven_model_generation.control_generation"
    )
    fake_module.control_generation = _NoModelState()
    monkeypatch.setitem(
        sys.modules,
        "ofact_ui.modules.data_driven_model_generation.control_generation",
        fake_module,
    )


# ── Registration ─────────────────────────────────────────────────────────────


class TestGraphCallbackRegistration:
    """Both graph callbacks are registered on the shared app."""

    def _entries_with_input(self, store_id: str) -> list[dict]:
        entries = []
        for entry in app._callback_list:
            inputs = [(i["id"], i["property"]) for i in entry["inputs"]]
            if (store_id, "data") in inputs:
                entries.append(entry)
        return entries

    def test_exec_state_callback_targets_both_graphs(self):
        # MG callbacks also read mg-store-exec-state (by design); filter for
        # the MAD graph callback instead of asserting a global count.
        entries = [
            e
            for e in self._entries_with_input("mg-store-exec-state")
            if "mg-ma-process-network.figure" in e["output"]
        ]
        assert len(entries) == 1
        assert "mg-ma-process-overview.figure" in entries[0]["output"]

    def test_refresh_callback_targets_both_graphs_as_duplicate(self):
        entries = self._entries_with_input("mg-ma-store-refresh")
        assert len(entries) == 1
        assert "mg-ma-process-network.figure" in entries[0]["output"]
        assert "mg-ma-process-overview.figure" in entries[0]["output"]
        assert entries[0]["prevent_initial_call"] is True


# ── Exec-state guard ─────────────────────────────────────────────────────────


class TestUpdateModelAdaptionGraphsGuard:
    """The exec-state callback renders only on ProcessModelUpdate done."""

    def test_none_raises_prevent_update(self):
        with pytest.raises(PreventUpdate):
            update_model_adaption_graphs(None)

    def test_empty_dict_raises_prevent_update(self):
        with pytest.raises(PreventUpdate):
            update_model_adaption_graphs({})

    def test_running_raises_prevent_update(self):
        with pytest.raises(PreventUpdate):
            update_model_adaption_graphs({"ProcessModelUpdate": "running"})


# ── Rendering from the loaded state model ────────────────────────────────────


class TestUpdateModelAdaptionGraphsRender:
    def test_done_renders_populated_figures(self, t_shirt_state_model):
        network, overview = update_model_adaption_graphs({"ProcessModelUpdate": "done"})
        assert isinstance(network, go.Figure) and network.data
        assert isinstance(overview, go.Figure) and overview.data


class TestRefreshModelAdaptionGraphs:
    """The refresh trigger re-renders both figures from the state model."""

    def test_network_trace_carries_node_names_as_customdata(self, t_shirt_state_model):
        from ofact.twin.state_model.processes import ValueAddedProcess

        network, _ = refresh_model_adaption_graphs(1)
        trace = network.data[0]
        assert trace.type == "scatter"
        assert set(trace.customdata) == set(trace.text)
        expected = {
            p.name
            for p in t_shirt_state_model.get_all_processes()
            if isinstance(p, ValueAddedProcess)
        }
        assert set(trace.customdata) == expected

    def test_overview_is_table(self, t_shirt_state_model):
        _, overview = refresh_model_adaption_graphs(1)
        assert isinstance(overview.data[0], go.Table)


def _expected_names(names: list[str]) -> str:
    # Mirrors the overview table's list formatting (limit 4, "(+n)" suffix)
    if not names:
        return "–"
    rest = len(names) - 4
    return ", ".join(names[:4]) + (f" (+{rest})" if rest > 0 else "")


class TestOverviewTableRelationshipColumns:
    """The overview table lists predecessor groups and successors per VAP."""

    def _header_and_cells(self, overview) -> tuple[list[str], list[list[str]]]:
        table = overview.data[0]
        headers = [
            h.replace("<b>", "").replace("</b>", "") for h in table.header.values
        ]
        return headers, list(table.cells.values)

    def test_column_headers(self, t_shirt_state_model):
        _, overview = refresh_model_adaption_graphs(1)
        headers, _ = self._header_and_cells(overview)
        assert headers == ["Process", "Predecessors", "Successors"]

    def test_predecessor_cells_match_model_groups(self, t_shirt_state_model):
        from ofact.twin.state_model.processes import ValueAddedProcess
        from ofact_ui.modules.manual_model_generation.process_editing import (
            predecessor_group_summary,
        )

        vaps = [
            p
            for p in t_shirt_state_model.get_all_processes()
            if isinstance(p, ValueAddedProcess)
        ]
        _, overview = refresh_model_adaption_graphs(1)
        headers, cells = self._header_and_cells(overview)
        pred_cells = cells[headers.index("Predecessors")]
        assert len(pred_cells) == len(vaps)
        for p, cell in zip(vaps, pred_cells):
            expected = "<br>".join(predecessor_group_summary(p)) or "–"
            assert cell == expected

    def test_successor_cells_match_model(self, t_shirt_state_model):
        from ofact.twin.state_model.processes import ValueAddedProcess

        vaps = [
            p
            for p in t_shirt_state_model.get_all_processes()
            if isinstance(p, ValueAddedProcess)
        ]
        _, overview = refresh_model_adaption_graphs(1)
        headers, cells = self._header_and_cells(overview)
        succ_cells = cells[headers.index("Successors")]
        assert len(succ_cells) == len(vaps)
        for p, cell in zip(vaps, succ_cells):
            names = [s.name for s in (p.successors or []) if s is not None]
            assert cell == _expected_names(names)


# ── Error paths ──────────────────────────────────────────────────────────────


class TestGraphRenderErrorPaths:
    """Missing models and renderer crashes surface as error figures."""

    def test_refresh_without_model_returns_error_figures(self, monkeypatch):
        _fake_missing_state_model(monkeypatch)
        network, overview = refresh_model_adaption_graphs(1)
        assert not network.data and not overview.data
        assert "State model not loaded" in network.layout.annotations[0].text
        assert "State model not loaded" in overview.layout.annotations[0].text

    def test_renderer_exception_becomes_error_figure(self, monkeypatch):
        monkeypatch.setattr(control_adaption, "_state_model", object())
        network, _ = _render_graphs()
        assert not network.data
        assert "AttributeError" in network.layout.annotations[0].text
