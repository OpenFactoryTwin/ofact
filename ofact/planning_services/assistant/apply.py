# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file applies confirmed StateModel adaption proposals of the Factotum (ADR 0043).

All proposals are validated first; any finding stops before a change. Moved out of the
data integration's ``StateModelApplyTarget`` (ADR 0046, E-028 T-0262).

Usage example:
    from ofact.planning_services.assistant.apply import apply_adaption_proposals
    apply_adaption_proposals(state_model, [proposal])
"""

from __future__ import annotations

import logging
from typing import Any

from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)

logger = logging.getLogger(__name__)


def apply_adaption_proposals(state_model: Any, proposals: list) -> list:
    """Validate and apply adaption proposals to the StateModel.

    Args:
        state_model: the StateModel the proposals are applied to.
        proposals: confirmed ``StateModelAdaptionProposal`` objects.

    Returns:
        The applied proposals.

    Raises:
        ValueError: if a proposal has findings (nothing is changed then).
    """
    findings = [f for p in proposals for f in p.validate(state_model)]
    if findings:
        raise ValueError("; ".join(findings))
    adaption = StateModelAdaption(state_model)
    for proposal in proposals:
        proposal.apply(adaption)
    logger.info("Applied %d StateModel adaption(s).", len(proposals))
    return proposals
