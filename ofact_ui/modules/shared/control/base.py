# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Shared control base — process orchestration protocol (ADR 0006).

This file defines the abstract base class that every per-pipeline control
variant must implement. It owns signatures, not concrete orchestration logic.
T-0034 creates the per-pipeline variants (``control_generation`` for MG,
``control_adaption`` for MAD) and migrates the scattered MG orchestration
(``pipeline_runner.py`` + ``execution_callbacks.py``) into them.

``control`` reads/writes the pipeline ``state`` (``modules.shared.state``);
``state`` is passive (holds data, no logic). Dash callbacks call into
``control`` methods — they do not implement orchestration logic directly.

Usage example:
    from ofact_ui.modules.shared.control import PipelineControl

    class ControlGeneration(PipelineControl):
        def init(self, config_path, project_path):
            ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class PipelineControl(ABC):
    """Abstract base for per-pipeline process orchestration (ADR 0006).

    Subclasses (``control_generation``, ``control_adaption``) implement the
    pipeline-specific orchestration logic. Six methods are abstract (every
    pipeline must implement them); ``run_step``/``run_all`` have a
    ``NotImplementedError`` default because MAD does not support multi-step
    execution (ADR 0006: the no-op-vs-raise decision is deferred to T-0034).
    """

    @abstractmethod
    def init(self, config_path: str, project_path: str) -> str:
        """Load or initialise the pipeline.

        Args:
            config_path: Path to the pipeline configuration file.
            project_path: Path to the project directory.

        Returns:
            ``"ok"`` on success, ``"error:<message>"`` on failure.
        """

    @abstractmethod
    def get_status(self) -> dict[str, str]:
        """Return a step->status map.

        Status values are ``idle``, ``running``, ``done``, or ``error``.
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset the pipeline to its initial state."""

    @abstractmethod
    def store_results(self, file_name: str = "generated_model") -> dict:
        """Persist pipeline results.

        Args:
            file_name: Base name for the output file (no extension).

        Returns:
            A dict with ``status`` (``"done"`` or ``"error"``) and ``msg``.
        """

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Return the current pipeline parameters."""

    @abstractmethod
    def set_params(self, params: dict[str, Any]) -> None:
        """Update the pipeline parameters.

        Args:
            params: Parameter dict to merge into the current parameters.
        """

    def run_step(self, step: str) -> dict:
        """Advance the pipeline by one step.

        MG implements multi-step dispatch with prerequisite checks; MAD does
        not support multi-step execution and leaves this at the default
        ``NotImplementedError``. Overridden in T-0034.

        Args:
            step: Step identifier.

        Returns:
            A dict with ``step``, ``status``, and optional ``msg``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support run_step")

    def run_all(self) -> dict:
        """Run the entire pipeline to completion.

        MG implements threaded full-pipeline execution; MAD does not support
        it and leaves this at the default ``NotImplementedError``. Overridden
        in T-0034.

        Returns:
            A dict with the final pipeline status.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support run_all")
