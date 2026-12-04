# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the verification tool of the assistant: ``simulate_variant`` (T-0222).

The tool only builds a request to verify a proposed adaption by Simulation (base vs.
variant of a scenario column); the user starts the run, which may take minutes. Where
the request is validated and run is a callable (the Scenario Analytics column check).

Usage example:
    register_verification_tools(registry, variant_request)
    registry.call(ToolCall("c1", "simulate_variant", {"column": "S1",
                  "kind": "new_resource", "parameters": {"template": "dtg_printer_ws"}}))
"""

from __future__ import annotations

from typing import Callable

from ofact.cross_cutting.llm.model import Tool
from ofact.cross_cutting.llm.registry import ToolRegistry

VERIFY_RULES = (
    "To back a proposed measure with numbers, offer a verification: call "
    "simulate_variant with the simulation column and the adaption (kind, parameters). "
    "The user starts it; it compares base and variant with the same parameters. Never "
    "state results of a verification that has not finished."
)

SIMULATE_VARIANT = Tool(
    "simulate_variant",
    "Request a verification of an adaption by Simulation: the column's run is repeated "
    "as is and with the adaption on a scratch copy, then the KPIs are compared. Only "
    "for finished simulation columns. The user starts the run.",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string", "description": "Simulation column label."},
            "kind": {"type": "string", "description": "Adaption kind."},
            "parameters": {"type": "object", "description": "Adaption parameters."},
        },
        "required": ["column", "kind", "parameters"],
    },
)


class VerificationRequest:
    """A request as tool result; ``to_dict`` gives the card payload."""

    def __init__(self, request: dict):
        self.request = request

    def to_dict(self) -> dict:
        return dict(self.request)


def register_verification_tools(
    registry: ToolRegistry, request_for: Callable[[str, str, dict], dict]
) -> None:
    """Register ``simulate_variant`` (write: a request only) and its rules.

    Args:
        registry: The assistant's tool registry.
        request_for: ``(column, kind, parameters) -> request``; raises ``ValueError``
            when the column or the adaption does not allow a verification.
    """
    registry.register(
        SIMULATE_VARIANT,
        lambda column, kind, parameters=None: VerificationRequest(
            request_for(column, kind, parameters or {})
        ),
        read_only=False,
    )
    registry.add_instructions(VERIFY_RULES)
