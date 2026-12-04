# SPDX-License-Identifier: Apache-2.0
"""
Public API of the capabilities sub-package.

Deterministic + LLM strategies, cross-source linking, and the new
concrete Interpreter / ApplyTarget implementations.
"""

from ofact.env.data_integration.integration_assistant.capabilities.deterministic_handler import (
    SourceTypeHint,
    ColumnPattern,
    DeterministicMappingHandler,
    DEFAULT_PATTERNS,
)
from ofact.env.data_integration.integration_assistant.capabilities.agent_tools import (
    LLMClientProtocol,
    get_vocabulary,
    propose_integration,
    build_integration_proposal,
)
from ofact.env.data_integration.integration_assistant.capabilities.cross_source_linker import (
    CrossSourceLinker,
    LinkProposal,
)
from ofact.env.data_integration.integration_assistant.capabilities.interpreters import (
    StructuredClassifier,
    StructuredDeterministicInterpreter,
    StructuredLLMInterpreter,
)
from ofact.env.data_integration.integration_assistant.capabilities.apply_targets import (
    MapperXlsxApplyTarget,
)

__all__ = [
    # deterministic
    "SourceTypeHint",
    "ColumnPattern",
    "DeterministicMappingHandler",
    "DEFAULT_PATTERNS",
    # LLM tools
    "LLMClientProtocol",
    "get_vocabulary",
    "propose_integration",
    "build_integration_proposal",
    # cross-source linking
    "CrossSourceLinker",
    "LinkProposal",
    # concrete interpreters
    "StructuredClassifier",
    "StructuredDeterministicInterpreter",
    "StructuredLLMInterpreter",
    # apply targets
    "MapperXlsxApplyTarget",
]
