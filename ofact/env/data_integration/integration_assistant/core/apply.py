# SPDX-License-Identifier: Apache-2.0
"""
Apply phase: ApplyTarget ABC and ApplyTargetRegistry.

Each ApplyTarget persists a group of confirmed Proposals into one pipeline
artefact.  The registry routes proposals by their apply_target_key().
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ofact.env.data_integration.integration_assistant.core.proposal_base import (
        Proposal,
    )

logger = logging.getLogger(__name__)


class ApplyTarget:
    """
    Apply phase contract.

    Persists confirmed Proposals into a pipeline artefact (file, config, …).
    """

    def apply(
        self,
        proposals: list["Proposal"],
        output_path: Path,
        **kwargs: Any,
    ) -> Path:
        """
        Persist proposals and return the written path.

        Args:
            proposals:   Confirmed Proposal objects (all with matching apply_target_key).
            output_path: Target file or directory.
            **kwargs:    Implementation-specific options.

        Returns:
            Resolved path that was written.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement apply().")


class ApplyTargetRegistry:
    """
    Maps apply_target_key strings → ApplyTarget instances.

    Usage:
        registry = (
            ApplyTargetRegistry()
            .register("mapper_xlsx", MapperXlsxApplyTarget(project_path))
        )
        written = registry.get("mapper_xlsx").apply(proposals, output_path)
    """

    def __init__(self) -> None:
        self._targets: dict[str, ApplyTarget] = {}

    def register(self, key: str, target: ApplyTarget) -> "ApplyTargetRegistry":
        """Register an ApplyTarget under *key*.  Returns self (fluent)."""
        self._targets[key] = target
        return self

    def get(self, key: str) -> ApplyTarget:
        """Return the target for *key*.  Raises ValueError if not found."""
        if key not in self._targets:
            raise ValueError(
                f"No ApplyTarget registered for key '{key}'. "
                f"Available: {list(self._targets)}"
            )
        return self._targets[key]

    def has(self, key: str) -> bool:
        """True if a target is registered for *key*."""
        return key in self._targets

    def keys(self) -> list[str]:
        """All registered keys."""
        return list(self._targets.keys())
