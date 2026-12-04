# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the Recommend capability of the assistant (T-0219, T-0220).

The LLM reasons on the fact tools (T-0217) and recommends measures. A measure the
software can apply is proposed through the adaption tools (``propose_adaption``,
T-0220) and confirmed by the user; everything else is described as not supported. No
project-specific rule lives here.

Usage example:
    register_recommend_tools(registry, lambda: current_state_model)
    answer = run_assistant(llm, registry, "What should I change in S1?")
    answer.proposals  # proposals to confirm
"""

from __future__ import annotations

from typing import Any, Callable

from ofact.cross_cutting.llm.registry import ToolRegistry
from ofact.planning_services.assistant.adaption import (
    register_adaption_tools,
)

RECOMMEND_RULES = (
    "Questions what to change or how to improve a scenario: read the facts of the "
    "relevant Scenario Analytics columns first (kpis, utilization, waiting_times, "
    "order_mix, compare) and, if needed, the definitions (search_docs). Reason from "
    "these facts only and cite the numbers each recommendation rests on. Propose a "
    "measure only through propose_adaption with a kind from list_adaption_kinds — "
    "these are the only changes the software can apply, and the user confirms them. "
    "Describe other ideas as 'not supported by the software' without proposing them."
)


def register_recommend_tools(
    registry: ToolRegistry, current_state_model: Callable[[], Any]
) -> None:
    """Register the adaption tools (the action space) and the recommend rules.

    Args:
        registry: The assistant's tool registry.
        current_state_model: Returns the StateModel a proposal would adapt, or None.
    """
    register_adaption_tools(registry, current_state_model)
    registry.add_instructions(RECOMMEND_RULES)
