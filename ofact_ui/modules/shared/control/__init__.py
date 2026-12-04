# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Shared control base — process orchestration protocol (ADR 0006).

This file is the package marker for the shared control base. Per-pipeline
variants (``control_generation`` for MG, ``control_adaption`` for MAD) extend
this base in T-0034.

Usage example:
    from ofact_ui.modules.shared.control import PipelineControl
"""

from .base import PipelineControl

__all__ = ["PipelineControl"]
