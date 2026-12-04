# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""MG pipeline state — ``StateGeneration`` (ADR 0006, per-pipeline).

This file is the data_driven_model_generation state variant. It extends the shared
``PipelineState`` base with MG-only fields. The MG ``control_generation``
object reads/writes this state; the Dash layer keeps a JSON-serialisable
copy in ``dcc.Store``.

Usage example:
    from ofact_ui.modules.data_driven_model_generation.state_generation import StateGeneration

    state: StateGeneration = {
        "step_status": {},
        "pipeline_ready": False,
        "executor_ref": None,
        "results": None,
        "project_path": None,
        "config_path": None,
    }
"""

from __future__ import annotations

from ofact_ui.modules.shared.state.base import PipelineState


class StateGeneration(PipelineState, total=False):
    """MG pipeline state (ADR 0006, per-pipeline variant).

    Extends the shared base with MG-only fields. ``total=False`` so the base
    fields stay required when constructing the full dict, while the
    MG-only additions are optional.

    Attributes:
        project_path: Resolved project directory, or ``None`` before ``init``.
        config_path: Resolved pipeline config path, or ``None`` before ``init``.
    """

    project_path: str | None
    config_path: str | None
