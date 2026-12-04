# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""MG pipeline control — ``ControlGeneration`` (ADR 0006, per-pipeline).

This file is the data_driven_model_generation control variant. It is a thin wrapper
around the existing ``pipeline_runner`` module: it owns no orchestration
logic of its own, it only adapts the module-level functions in
``pipeline_runner`` to the shared ``PipelineControl`` protocol.

T-0034 deliberately does NOT re-implement MG orchestration (per the task
spec out-of-scope). MG callbacks keep using ``pipeline_runner`` directly;
``ControlGeneration`` exists so other modules (e.g. ``manual_model_generation`` via
``ControlAdaption.get_state_model``) can talk to the active MG pipeline through
the shared interface without importing ``pipeline_runner`` themselves.

Usage example:
    from ofact_ui.modules.data_driven_model_generation.control_generation import control_generation

    control_generation.init(config_path, project_path)
    state_model = control_generation.get_state_model()
"""

from __future__ import annotations

from typing import Any

from ofact_ui.modules.shared.control.base import PipelineControl


class ControlGeneration(PipelineControl):
    """MG pipeline control — thin wrapper over ``pipeline_runner`` (ADR 0006).

    All methods delegate to the existing ``pipeline_runner`` module-level
    functions; no orchestration logic is duplicated. ``get_params``/``set_params``
    are no-ops for MG because MG parameters are managed via Dash stores, not
    via the control object (see ADR 0006 overlap analysis).
    """

    def init(self, config_path: str, project_path: str) -> str:
        from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

        return pipeline_runner.init(config_path, project_path)

    def get_status(self) -> dict[str, str]:
        from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

        return pipeline_runner.get_status()

    def reset(self) -> None:
        from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

        pipeline_runner._executor = None
        pipeline_runner._project_path = None

    def store_results(self, file_name: str = "generated_model") -> dict:
        from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

        return pipeline_runner.store_results(file_name)

    def get_params(self) -> dict[str, Any]:
        # MG parameters are managed via Dash stores (mg-store-*), not via the
        # control object. See ADR 0006 overlap analysis.
        return {}

    def set_params(self, params: dict[str, Any]) -> None:
        # No-op for MG — see get_params docstring.
        return None

    def run_step(self, step: str) -> dict:
        from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

        return pipeline_runner.run_step(step)

    def run_all(self) -> dict:
        from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

        last = {"status": "error", "msg": "No steps ran."}
        for step in pipeline_runner._FALLBACK_STEPS:
            result = pipeline_runner.run_step(step)
            if not isinstance(result, dict):
                continue
            last = result
            if result.get("status") == "error":
                break
        return last

    def get_state_model(self) -> Any:
        """Return the active MG state model, or ``None`` if not initialized.

        This is an MG-only helper (not part of the shared protocol) used by
        ``ControlAdaption.get_state_model`` so MAD callbacks can read the MG
        state model through the shared interface instead of importing
        ``pipeline_runner``.
        """
        from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

        executor = getattr(pipeline_runner, "_executor", None)
        return getattr(executor, "state_model", None) if executor else None


control_generation = ControlGeneration()
