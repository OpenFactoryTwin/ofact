# SPDX-License-Identifier: Apache-2.0
"""
Proposal ABC — Validate-Phase-Vertrag für die generische Pipeline des Data Integration Assistant.

Jedes Interpretationsergebnis (Spalten-Mapping, Prozesswissen, Ressourcen-Layout)
implementiert dieses Interface, damit der Session-Loop task-agnostisch bleibt.
"""

from __future__ import annotations
from abc import ABC, abstractmethod


class Proposal(ABC):
    """
    Validate phase contract.

    Concrete subclasses:
        MappingProposal          → column mapping  (apply_target_key='mapper_xlsx')
        (future) ProcessProposal → process facts   (key='process_model')
        (future) LayoutProposal  → resource layout (key='layout')

    Expected attributes on every concrete implementation (not enforced by ABC,
    but relied upon by IntegrationSession):
        source_name:        str   — human-readable identifier.
        overall_confidence: float — aggregate confidence in [0.0, 1.0].
    """

    @abstractmethod
    def to_diff_view(self) -> list[dict]:
        """
        Human-reviewable list of dicts for UI / logging.

        Each dict represents one proposed change.
        Keys are implementation-specific but should include 'confidence'.
        """

    @abstractmethod
    def apply_target_key(self) -> str:
        """
        Unique key that routes this proposal to its ApplyTarget.

        Must match a key registered in ApplyTargetRegistry.

        Current values:
            'mapper_xlsx'   → MapperXlsxApplyTarget
            (future) 'process_model' / 'layout'
        """
