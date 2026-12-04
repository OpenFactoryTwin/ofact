# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Tests for the shared control base (ADR 0006).

This file is the test suite for the ``PipelineControl`` abstract base class.
"""

from __future__ import annotations

import pytest

from ofact_ui.modules.shared.control import PipelineControl


def _make_concrete():
    """Return a minimal concrete subclass implementing all abstract methods."""

    class Concrete(PipelineControl):
        def init(self, config_path, project_path):
            return "ok"

        def get_status(self):
            return {"step1": "idle"}

        def reset(self):
            pass

        def store_results(self, file_name="generated_model"):
            return {"status": "done", "msg": ""}

        def get_params(self):
            return {"param1": "value1"}

        def set_params(self, params):
            pass

    return Concrete


class TestPipelineControlAbstract:
    """PipelineControl must not be instantiable directly."""

    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            PipelineControl()

    def test_concrete_subclass_instantiable(self):
        Concrete = _make_concrete()
        instance = Concrete()
        assert isinstance(instance, PipelineControl)


class TestPipelineControlContract:
    """Every abstract method must be implemented by a concrete subclass."""

    def test_all_six_abstract_methods_implemented(self):
        Concrete = _make_concrete()
        instance = Concrete()
        assert instance.init("cfg", "proj") == "ok"
        assert instance.get_status() == {"step1": "idle"}
        instance.reset()
        assert instance.store_results() == {"status": "done", "msg": ""}
        assert instance.get_params() == {"param1": "value1"}
        instance.set_params({"a": "b"})


class TestRunStepRunAllDefaults:
    """``run_step``/``run_all`` default to ``NotImplementedError``.

    MAD leaves them at the default; MG overrides them in T-0034.
    """

    def test_run_step_raises_by_default(self):
        Concrete = _make_concrete()
        instance = Concrete()
        with pytest.raises(NotImplementedError, match="does not support run_step"):
            instance.run_step("step1")

    def test_run_all_raises_by_default(self):
        Concrete = _make_concrete()
        instance = Concrete()
        with pytest.raises(NotImplementedError, match="does not support run_all"):
            instance.run_all()

    def test_run_step_can_be_overridden(self):
        Concrete = _make_concrete()

        class WithStep(Concrete):
            def run_step(self, step):
                return {"step": step, "status": "done"}

        instance = WithStep()
        assert instance.run_step("step1") == {"step": "step1", "status": "done"}

    def test_run_all_can_be_overridden(self):
        Concrete = _make_concrete()

        class WithAll(Concrete):
            def run_all(self):
                return {"status": "done"}

        instance = WithAll()
        assert instance.run_all() == {"status": "done"}


class TestPartialSubclassRejected:
    """A subclass missing any abstract method must not instantiate."""

    @pytest.mark.parametrize(
        "missing_method",
        [
            "init",
            "get_status",
            "reset",
            "store_results",
            "get_params",
            "set_params",
        ],
    )
    def test_missing_method_rejected(self, missing_method):
        implementations = {
            "init": lambda self, config_path, project_path: "ok",
            "get_status": lambda self: {},
            "reset": lambda self: None,
            "store_results": lambda self, file_name="x": {"status": "done"},
            "get_params": lambda self: {},
            "set_params": lambda self, params: None,
        }
        del implementations[missing_method]

        Partial = type("Partial", (PipelineControl,), implementations)

        with pytest.raises(TypeError):
            Partial()
