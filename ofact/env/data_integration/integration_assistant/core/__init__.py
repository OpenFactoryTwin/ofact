# SPDX-License-Identifier: Apache-2.0
"""
Core abstractions for the generic Data Integration Assistant pipeline.

    Identify  → Classifier / ContentClassification
    Understand → Interpreter / InterpreterRegistry
    Validate  → Proposal (ABC)
    Apply     → ApplyTarget / ApplyTargetRegistry

Adding a new capability (e.g. process narrative, resource drawing) only
requires implementing these four interfaces — no core code changes needed.
"""

from ofact.env.data_integration.integration_assistant.core.classification import (
    ContentType,
    ContentClassification,
    Classifier,
)
from ofact.env.data_integration.integration_assistant.core.interpreter import (
    Interpreter,
    InterpreterRegistry,
)
from ofact.env.data_integration.integration_assistant.core.proposal_base import Proposal
from ofact.env.data_integration.integration_assistant.core.apply import (
    ApplyTarget,
    ApplyTargetRegistry,
)

__all__ = [
    "ContentType",
    "ContentClassification",
    "Classifier",
    "Interpreter",
    "InterpreterRegistry",
    "Proposal",
    "ApplyTarget",
    "ApplyTargetRegistry",
]
