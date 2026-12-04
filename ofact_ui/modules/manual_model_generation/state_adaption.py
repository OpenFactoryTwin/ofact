# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""MAD pipeline state — ``StateAdaption`` (ADR 0006, per-pipeline).

This file is the manual_model_generation state variant. It extends the shared
``PipelineState`` base with MAD-only fields. Per ADR 0006, the base
``executor_ref`` field holds the state-model reference for MAD (it does
not need a separate ``state_model_ref`` field).

Usage example:
    from ofact_ui.modules.manual_model_generation.state_adaption import StateAdaption

    state: StateAdaption = {
        "step_status": {},
        "pipeline_ready": False,
        "executor_ref": None,
        "results": None,
        "form_params": None,
        "project_path": None,
    }
"""

from __future__ import annotations

from ofact_ui.modules.shared.state.base import PipelineState


class StateAdaption(PipelineState, total=False):
    """MAD pipeline state (ADR 0006, per-pipeline variant).

    Extends the shared base with MAD-only fields. ``total=False`` so the base
    fields stay required when constructing the full dict, while the
    MAD-only additions are optional.

    Attributes:
        form_params: Last ParameterForm payload (``{"class", "parameters"}``)
            or ``None`` if no form was submitted.
        project_path: Resolved project directory, or ``None`` before init.
    """

    form_params: dict | None
    project_path: str | None
