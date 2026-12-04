# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Characterisation tests for MAD pipeline control/state (ADR 0006, T-0034).

This file is the test suite for the ``ControlAdaption`` singleton and the
``StateAdaption`` TypedDict. It characterises the synchronous load/edit/save
behaviour defined in ADR 0006 (per-pipeline variant).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from ofact_ui.modules.manual_model_generation.control_adaption import (
    ControlAdaption,
    control_adaption,
)
from ofact_ui.modules.manual_model_generation.state_adaption import StateAdaption
from ofact_ui.modules.shared.control.base import PipelineControl
from ofact_ui.modules.shared.state.base import PipelineState

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "generated_model.xlsx"
)


def _copy_xlsx_fixture(tmp_path):
    """Copy the t_shirt scenario state model into a tmp ``models/state`` dir."""
    state_dir = tmp_path / "proj" / "models" / "state"
    state_dir.mkdir(parents=True)
    target = state_dir / "generated_model.xlsx"
    shutil.copy(_T_SHIRT_XLSX, target)
    return tmp_path / "proj", target


@pytest.fixture(autouse=True)
def _reset_control_adaption():
    """Reset the singleton to a clean state before and after each test."""
    control_adaption.reset()
    yield
    control_adaption.reset()


# ── Inheritance ─────────────────────────────────────────────────────────────


class TestControlAdaptionInheritance:
    """``ControlAdaption`` must extend the shared ``PipelineControl`` base."""

    def test_is_pipeline_control(self):
        assert isinstance(control_adaption, PipelineControl)

    def test_class_is_subclass(self):
        assert issubclass(ControlAdaption, PipelineControl)


# ── Status ──────────────────────────────────────────────────────────────────


class TestControlAdaptionStatus:
    """``get_status`` returns a single-key dict keyed by ``"adaption"``."""

    def test_initial_status_is_idle(self):
        assert control_adaption.get_status() == {"adaption": "idle"}

    def test_status_after_set_params(self):
        control_adaption.set_params({"class": "Part"})
        assert control_adaption.get_status() == {"adaption": "applied"}

    def test_status_after_reset(self):
        control_adaption.set_params({"class": "Part"})
        control_adaption.reset()
        assert control_adaption.get_status() == {"adaption": "idle"}


# ── Params ───────────────────────────────────────────────────────────────────


class TestControlAdaptionParams:
    """``get_params``/``set_params`` merge behaviour."""

    def test_initial_params_empty(self):
        assert control_adaption.get_params() == {}

    def test_get_params_returns_copy(self):
        control_adaption.set_params({"class": "Part"})
        result = control_adaption.get_params()
        result["class"] = "MUTATED"
        assert control_adaption.get_params()["class"] == "Part"

    def test_set_params_merges(self):
        control_adaption.set_params({"class": "Part"})
        control_adaption.set_params({"parameters": {"name": "gear"}})
        assert control_adaption.get_params() == {
            "class": "Part",
            "parameters": {"name": "gear"},
        }

    def test_set_params_empty_dict_does_not_change_status(self):
        control_adaption.set_params({"class": "Part"})
        control_adaption.set_params({})
        assert control_adaption.get_status() == {"adaption": "applied"}

    def test_set_params_first_call_with_data_sets_applied(self):
        control_adaption.set_params({"class": "Resource"})
        assert control_adaption.get_status()["adaption"] == "applied"


# ── Reset ────────────────────────────────────────────────────────────────────


class TestControlAdaptionReset:
    """``reset`` clears all internal state."""

    def test_reset_clears_params(self):
        control_adaption.set_params({"class": "Part"})
        control_adaption.reset()
        assert control_adaption.get_params() == {}

    def test_reset_clears_project_path(self):
        control_adaption._project_path = "/some/project"
        control_adaption.reset()
        assert control_adaption._project_path is None

    def test_reset_clears_state_model(self):
        control_adaption._state_model = object()
        control_adaption.reset()
        assert control_adaption._state_model is None

    def test_reset_clears_status(self):
        control_adaption.set_params({"class": "Part"})
        control_adaption.reset()
        assert control_adaption.get_status() == {"adaption": "idle"}


# ── store_results ────────────────────────────────────────────────────────────


class TestControlAdaptionStoreResults:
    """``store_results`` error paths when no state model / project path."""

    def test_no_state_model_returns_error(self):
        result = control_adaption.store_results()
        assert result["status"] == "error"
        assert "No state model loaded" in result["msg"]

    def test_no_project_path_returns_error(self):
        control_adaption._state_model = object()
        result = control_adaption.store_results()
        assert result["status"] == "error"
        assert "Project path unknown" in result["msg"]


# ── run_step / run_all ──────────────────────────────────────────────────────


class TestControlAdaptionRunDefaults:
    """MAD does not support multi-step execution (ADR 0006)."""

    def test_run_step_raises_not_implemented(self):
        with pytest.raises(NotImplementedError, match="does not support run_step"):
            control_adaption.run_step("step1")

    def test_run_all_raises_not_implemented(self):
        with pytest.raises(NotImplementedError, match="does not support run_all"):
            control_adaption.run_all()


# ── get_state_model ──────────────────────────────────────────────────────────


class TestControlAdaptionGetStateModel:
    """``get_state_model`` returns own model or delegates to ``control_generation``."""

    def test_returns_own_state_model_when_set(self):
        sentinel = object()
        control_adaption._state_model = sentinel
        assert control_adaption.get_state_model() is sentinel

    def test_delegates_to_control_generation_when_none(self, monkeypatch):
        control_adaption._state_model = None

        sentinel = object()

        class _FakeControlGeneration:
            def get_state_model(self):
                return sentinel

        import types

        fake_module = types.ModuleType(
            "ofact_ui.modules.data_driven_model_generation.control_generation"
        )
        fake_module.control_generation = _FakeControlGeneration()
        monkeypatch.setitem(
            sys.modules,
            "ofact_ui.modules.data_driven_model_generation.control_generation",
            fake_module,
        )

        result = control_adaption.get_state_model()
        assert result is sentinel


# ── init ─────────────────────────────────────────────────────────────────────


class TestControlAdaptionInit:
    """``init`` loads a state model from disk; error path is characterised here."""

    def test_init_nonexistent_project_returns_error(self):
        result = control_adaption.init("cfg.pkl", "/nonexistent/project/path")
        assert result.startswith("error:")

    def test_init_stores_project_path(self):
        control_adaption.init("cfg.pkl", "/nonexistent/project/path")
        assert control_adaption._project_path == "/nonexistent/project/path"

    def test_init_stores_config_path(self):
        control_adaption.init("my-cfg.pkl", "/nonexistent/project/path")
        assert control_adaption._config_path == "my-cfg.pkl"


# ── load_state_model / new_state_model / store_results ───────────────────────


class TestControlAdaptionLoadStateModel:
    """``load_state_model`` reads a pickle file and tracks its source path."""

    def test_missing_file_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            control_adaption.load_state_model("/nonexistent/model.pkl")

    def test_missing_file_error_message_contains_path(self):
        path = "/nonexistent/model.pkl"
        with pytest.raises(FileNotFoundError, match="nonexistent/model.pkl"):
            control_adaption.load_state_model(path)


class TestControlAdaptionNewStateModel:
    """``new_state_model`` creates, serializes and loads an empty model."""

    def test_returns_ok_and_creates_file(self, tmp_path):
        result = control_adaption.new_state_model("my_model", str(tmp_path))
        assert result == "ok"
        assert (tmp_path / "models" / "state" / "my_model.pkl").is_file()

    def test_adds_pkl_suffix_when_missing(self, tmp_path):
        control_adaption.new_state_model("bare_name", str(tmp_path))
        assert (tmp_path / "models" / "state" / "bare_name.pkl").is_file()

    def test_keeps_existing_pkl_suffix(self, tmp_path):
        control_adaption.new_state_model("named.pkl", str(tmp_path))
        assert (tmp_path / "models" / "state" / "named.pkl").is_file()

    def test_sets_source_file_path(self, tmp_path):
        control_adaption.new_state_model("my_model", str(tmp_path))
        expected = str(tmp_path / "models" / "state" / "my_model.pkl")
        assert control_adaption._source_file_path == expected

    def test_loads_state_model(self, tmp_path):
        control_adaption.new_state_model("my_model", str(tmp_path))
        assert control_adaption.get_state_model() is not None

    def test_derives_project_path_from_source_file(self, tmp_path):
        control_adaption.new_state_model("my_model", str(tmp_path))
        expected = str(tmp_path / "models" / "state" / "my_model.pkl")
        project = control_adaption._project_path
        assert project is not None
        assert Path(project) == tmp_path.resolve()
        assert control_adaption._source_file_path == expected


class TestControlAdaptionStoreResultsTarget:
    """``store_results`` writes back to the file the model was loaded from."""

    def test_saves_to_source_file_path(self, tmp_path):
        control_adaption.new_state_model("my_model", str(tmp_path))
        result = control_adaption.store_results()
        assert result["status"] == "done"
        assert result["target"] == control_adaption._source_file_path
        assert Path(result["target"]).is_file()

    def test_round_trip_preserves_name(self, tmp_path):
        control_adaption.new_state_model("my_model", str(tmp_path))
        control_adaption.get_state_model().name = "edited"
        assert control_adaption.store_results()["status"] == "done"

        control_adaption.load_state_model(control_adaption._source_file_path)
        assert control_adaption.get_state_model().name == "edited"

    def test_fallback_target_when_no_source_file(self, tmp_path):
        control_adaption.new_state_model("my_model", str(tmp_path))
        control_adaption._source_file_path = None
        control_adaption._project_path = str(tmp_path)

        result = control_adaption.store_results()
        assert result["status"] == "done"
        assert Path(result["target"]) == (
            tmp_path / "models" / "state" / "generated_model.pkl"
        )

    def test_fallback_error_without_project_path(self, tmp_path):
        control_adaption.new_state_model("my_model", str(tmp_path))
        control_adaption._source_file_path = None
        control_adaption._project_path = None

        result = control_adaption.store_results()
        assert result["status"] == "error"
        assert "Project path unknown" in result["msg"]


# ── load_state_model / new_state_model / store_results (xlsx) ─────────────────


class TestControlAdaptionLoadStateModelXlsx:
    """``load_state_model`` reads ``.xlsx`` with the repository deserializer."""

    def test_missing_xlsx_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            control_adaption.load_state_model("/nonexistent/model.xlsx")

    def test_load_xlsx_returns_ok(self, tmp_path):
        _, xlsx = _copy_xlsx_fixture(tmp_path)
        assert control_adaption.load_state_model(str(xlsx)) == "ok"

    def test_load_xlsx_sets_source_file_path(self, tmp_path):
        _, xlsx = _copy_xlsx_fixture(tmp_path)
        control_adaption.load_state_model(str(xlsx))
        assert control_adaption._source_file_path == str(xlsx)

    def test_load_xlsx_reads_processes(self, tmp_path):
        _, xlsx = _copy_xlsx_fixture(tmp_path)
        control_adaption.load_state_model(str(xlsx))
        assert len(control_adaption.get_state_model().processes) > 0


class TestControlAdaptionStoreResultsXlsx:
    """``store_results`` writes ``.xlsx`` and protects the in-memory model."""

    def test_save_writes_back_to_source_xlsx(self, tmp_path):
        _, xlsx = _copy_xlsx_fixture(tmp_path)
        control_adaption.load_state_model(str(xlsx))
        result = control_adaption.store_results()
        assert result["status"] == "done"
        assert result["target"] == str(xlsx)

    def test_save_keeps_live_model_usable(self, tmp_path):
        _, xlsx = _copy_xlsx_fixture(tmp_path)
        control_adaption.load_state_model(str(xlsx))
        model = control_adaption.get_state_model()
        model.name = "edited"
        assert control_adaption.store_results()["status"] == "done"
        assert control_adaption.get_state_model() is model
        assert control_adaption.get_state_model().name == "edited"

    def test_save_keeps_explicit_objects_in_memory(self, tmp_path):
        _, xlsx = _copy_xlsx_fixture(tmp_path)
        control_adaption.load_state_model(str(xlsx))
        model = control_adaption.get_state_model()
        model.set_implicit_objects_explicit()
        bodies_before = len(model.physical_bodies)
        assert bodies_before > 0, "fixture must contain derived objects"
        assert control_adaption.store_results()["status"] == "done"
        assert len(control_adaption.get_state_model().physical_bodies) == bodies_before

    def test_save_twice_still_works(self, tmp_path):
        _, xlsx = _copy_xlsx_fixture(tmp_path)
        control_adaption.load_state_model(str(xlsx))
        assert control_adaption.store_results()["status"] == "done"
        assert control_adaption.store_results()["status"] == "done"
        assert len(control_adaption.get_state_model().processes) > 0

    def test_round_trip_preserves_processes(self, tmp_path):
        _, xlsx = _copy_xlsx_fixture(tmp_path)
        control_adaption.load_state_model(str(xlsx))
        model_before = control_adaption.get_state_model()
        names_before = {p.name for p in model_before.get_all_processes()}
        orders_before = len(model_before.order_pool)
        assert control_adaption.store_results()["status"] == "done"
        control_adaption.load_state_model(str(xlsx))
        model_after = control_adaption.get_state_model()
        assert {p.name for p in model_after.get_all_processes()} == names_before
        assert len(model_after.order_pool) == orders_before


class TestControlAdaptionInitGeneratedModelFallback:
    """``init`` prefers ``generated_model.pkl`` and falls back to ``.xlsx``."""

    def test_init_prefers_pkl_over_xlsx(self, tmp_path):
        project, _ = _copy_xlsx_fixture(tmp_path)
        control_adaption.new_state_model("generated_model", str(project))
        assert control_adaption.init("cfg.pkl", str(project)) == "ok"
        assert control_adaption._source_file_path.endswith("generated_model.pkl")

    def test_init_falls_back_to_xlsx(self, tmp_path):
        project, _ = _copy_xlsx_fixture(tmp_path)
        assert control_adaption.init("cfg.pkl", str(project)) == "ok"
        assert control_adaption._source_file_path.endswith("generated_model.xlsx")

    def test_init_xlsx_loads_processes(self, tmp_path):
        project, _ = _copy_xlsx_fixture(tmp_path)
        assert control_adaption.init("cfg.pkl", str(project)) == "ok"
        assert len(control_adaption.get_state_model().processes) > 0


# ── StateAdaption ─────────────────────────────────────────────────────────────


class TestStateAdaptionShape:
    """``StateAdaption`` extends ``PipelineState`` with MAD-only fields."""

    def test_extends_pipeline_state(self):
        base_keys = set(PipelineState.__annotations__)
        mad_keys = set(StateAdaption.__annotations__)
        assert base_keys.issubset(mad_keys)

    def test_base_fields_present(self):
        state: StateAdaption = {
            "step_status": {},
            "pipeline_ready": False,
            "executor_ref": None,
            "results": None,
        }
        assert "step_status" in state
        assert "pipeline_ready" in state
        assert "executor_ref" in state
        assert "results" in state

    def test_mad_fields_present(self):
        state: StateAdaption = {
            "step_status": {},
            "pipeline_ready": False,
            "executor_ref": None,
            "results": None,
            "form_params": {"class": "Part"},
            "project_path": "/proj",
        }
        assert state["form_params"] == {"class": "Part"}
        assert state["project_path"] == "/proj"


class TestStateAdaptionJsonSerializable:
    """``StateAdaption`` must be JSON-serialisable for ``dcc.Store``."""

    def test_round_trip(self):
        state: StateAdaption = {
            "step_status": {"adaption": "applied"},
            "pipeline_ready": True,
            "executor_ref": None,
            "results": {"kpi": 1},
            "form_params": {"class": "Part", "parameters": {}},
            "project_path": "/proj",
        }
        serialised = json.dumps(state)
        deserialised = json.loads(serialised)
        assert deserialised["step_status"] == {"adaption": "applied"}
        assert deserialised["form_params"] == {"class": "Part", "parameters": {}}
        assert deserialised["project_path"] == "/proj"
