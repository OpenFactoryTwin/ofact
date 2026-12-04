# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Concrete ApplyTarget implementations.

MapperXlsxApplyTarget — writes MappingProposals to OFacT mapper.xlsx.
                        Corresponds to apply_target_key = 'mapper_xlsx'.
"""

from __future__ import annotations

import logging
from pathlib import Path
import yaml
from typing import Any, Optional

from ofact.env.data_integration.integration_assistant.core.apply import ApplyTarget

logger = logging.getLogger(__name__)


class MapperXlsxApplyTarget(ApplyTarget):
    """
    Persists confirmed MappingProposals as an OFacT pipeline mapper Excel file.

    Delegates to IntegrationSession.export_to_excel() using only the public API.
    Non-MappingProposal items in *proposals* are silently skipped.

    Registration key: 'mapper_xlsx'  (= MappingProposal.apply_target_key())
    """

    APPLY_TARGET_KEY = "mapper_xlsx"

    def __init__(
        self,
        project_path: Optional[Path] = None,
        blocks_path: Optional[Path] = None,
    ) -> None:
        self._project_path = Path(project_path) if project_path else None
        self._blocks_path = Path(blocks_path) if blocks_path else None

    def apply(
        self,
        proposals: list,
        output_path: Path,
        **kwargs: Any,
    ) -> Path:
        """
        Export MappingProposal objects to *output_path* as mapper.xlsx.

        Args:
            proposals:   List of Proposal objects; non-MappingProposal items skipped.
            output_path: Target .xlsx file path.

        Returns:
            The resolved output_path.

        Raises:
            ValueError: If no MappingProposal instances are present.
        """
        from ofact.env.data_integration.integration_assistant.proposal.proposal import (
            MappingProposal,
        )
        from ofact.env.data_integration.integration_assistant.agent.session import (
            export_proposals_to_excel,
        )

        mapping_proposals = [p for p in proposals if isinstance(p, MappingProposal)]
        if not mapping_proposals:
            raise ValueError("MapperXlsxApplyTarget: no MappingProposal found.")

        return export_proposals_to_excel(
            mapping_proposals,
            output_path=Path(output_path),
            project_path=self._project_path,
            blocks_path=self._blocks_path,
        )


class MapperYamlApplyTarget(ApplyTarget):
    """
    Persists confirmed PipelineSpecProposals as building_blocks.yaml.

    Registration key: 'mapper_yaml'  (= PipelineSpecProposal.apply_target_key())
    Non-PipelineSpecProposal items are silently skipped.
    """

    APPLY_TARGET_KEY = "mapper_yaml"

    def apply(
        self,
        proposals: list,
        output_path: Path,
        **kwargs: Any,
    ) -> Path:
        from ofact.env.data_integration.integration_assistant.proposal.proposal import (
            PipelineSpecProposal,
        )

        specs = [p for p in proposals if isinstance(p, PipelineSpecProposal)]
        if not specs:
            raise ValueError("MapperYamlApplyTarget: no PipelineSpecProposal found.")

        # Merge building-block bindings from all confirmed spec proposals.
        blocks: dict[str, str] = {}
        for spec in specs:
            blocks.update(spec.building_blocks)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(blocks, fh, sort_keys=True, allow_unicode=True)

        logger.info("Wrote %d building-block bindings → %s", len(blocks), output_path)
        return output_path


class StateModelApplyTarget(ApplyTarget):
    """
    Applies confirmed StateModelDiffProposals through the change handler.
    Adaption proposals of the Factotum (ADR 0043) are applied by
    ``ofact.planning_services.assistant.apply`` (ADR 0046).

    Registration key: 'state_model'.
    Does NOT write a file — output_path is ignored (kept for ApplyTarget API).
    """

    APPLY_TARGET_KEY = "state_model"

    def __init__(self, change_handler=None) -> None:
        # change_handler: the sm_update change handler bound to the target twin
        self._change_handler = change_handler

    def apply(
        self,
        proposals: list,
        output_path: Optional[Path] = None,  # ignored on purpose
        **kwargs: Any,
    ) -> list:
        from ofact.env.data_integration.integration_assistant.proposal.proposal import (
            StateModelDiffProposal,
        )

        diffs = [p for p in proposals if isinstance(p, StateModelDiffProposal)]
        if not diffs:
            raise ValueError("StateModelApplyTarget: no StateModelDiffProposal found.")
        if self._change_handler is None:
            raise RuntimeError(
                "StateModelApplyTarget: no change handler bound — "
                "cannot apply state-model diffs."
            )

        applied = []
        for diff in diffs:
            diff.validate()  # re-validate defensively before mutating the model
            for change in diff.changes:
                # Delegate to the deterministic change handler — the ONLY path
                # allowed to mutate the state model. No direct object writes here.
                self._change_handler.apply_change(
                    element=change.element,
                    operation=change.operation,
                    object_id=change.object_id,
                    payload=change.payload,
                )
                applied.append(change)

        logger.info("Applied %d state-model changes via change handler.", len(applied))
        return applied
