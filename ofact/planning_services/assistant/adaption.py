# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the Act capability of the assistant: self-describing adaption kinds (T-0220).

``list_adaption_kinds`` shows every StateModel adaption kind with the JSON schema of its
parameters (derived from the kind itself, ADR 0043); ``propose_adaption`` lets the LLM
fill one. The kind prepares and validates the parameters; the result is a proposal the
user confirms — nothing is applied here.

Usage example:
    register_adaption_tools(registry, lambda: current_state_model)
    registry.call(ToolCall("c1", "propose_adaption",
                           {"kind": "new_resource", "parameters": {"template": "dtg_printer_ws"}}))
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

from ofact.cross_cutting.llm.model import Tool
from ofact.cross_cutting.llm.registry import ToolRegistry

ACT_RULES = (
    "Requests to change the model (e.g. add a Resource): call list_adaption_kinds, "
    "choose the fitting kind, fill its parameters and call propose_adaption. The user "
    "confirms the proposal; never claim a change was applied. If no kind fits, say "
    "that the software cannot do it yet."
)

LIST_ADAPTION_KINDS = Tool(
    "list_adaption_kinds",
    "List the StateModel adaption kinds the software can apply, each with its meaning "
    "and the JSON schema of its parameters.",
    {"type": "object", "properties": {}},
)

PROPOSE_ADAPTION = Tool(
    "propose_adaption",
    "Propose a StateModel adaption of one kind from list_adaption_kinds. It is "
    "validated and shown to the user, who confirms it; it is not applied by this call.",
    {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "description": "Kind from list_adaption_kinds."},
            "parameters": {
                "type": "object",
                "description": "Parameters following the kind's schema.",
            },
        },
        "required": ["kind", "parameters"],
    },
)


def proposal_payload(proposal: Any) -> dict:
    """``{"kind": ..., <parameters>}`` of a proposal (the Factotum card's payload)."""
    parameters = {
        f.name: getattr(proposal, f.name)
        for f in dataclasses.fields(proposal)
        if f.init
        and not f.name.startswith("_")
        and getattr(proposal, f.name) is not None
    }
    return {"kind": proposal.kind, **parameters}


class ProposalResult:
    """A proposal as tool result; ``to_dict`` gives the card payload (shown to the LLM)."""

    def __init__(self, proposal: Any):
        self.proposal = proposal

    def to_dict(self) -> dict:
        return proposal_payload(self.proposal)


def propose_adaption(state_model: Any, kind: str, parameters: dict) -> ProposalResult:
    """Prepare, build and validate a proposal of ``kind``; findings are raised.

    Raises:
        ValueError: no current StateModel, unknown kind or parameter, or findings.
    """
    from ofact.planning_services.scenario_generation.adaption_proposals import (
        _KINDS,
        proposal_from_dict,
    )

    if state_model is None:
        raise ValueError("no current StateModel to adapt")
    if kind not in _KINDS:
        raise ValueError(
            f"adaption kind {kind!r} is not supported; see list_adaption_kinds"
        )
    prepared = _KINDS[kind].prepare(dict(parameters or {}), state_model)
    try:
        proposal = proposal_from_dict({"kind": kind, **prepared})
    except TypeError as error:  # a required parameter is missing
        raise ValueError(f"missing parameters: {error}") from error
    findings = proposal.validate(state_model)
    if findings:
        raise ValueError("; ".join(findings))
    return ProposalResult(proposal)


def register_adaption_tools(
    registry: ToolRegistry, current_state_model: Callable[[], Any]
) -> None:
    """Register ``list_adaption_kinds`` (read-only), ``propose_adaption`` and the rules.

    Args:
        registry: The assistant's tool registry.
        current_state_model: Returns the StateModel a proposal would adapt, or None.
    """
    from ofact.planning_services.scenario_generation.adaption_proposals import (
        kind_descriptions,
    )

    registry.register(LIST_ADAPTION_KINDS, kind_descriptions)
    registry.register(
        PROPOSE_ADAPTION,
        lambda kind, parameters=None: propose_adaption(
            current_state_model(), kind, parameters or {}
        ),
        read_only=False,
    )
    registry.add_instructions(ACT_RULES)
