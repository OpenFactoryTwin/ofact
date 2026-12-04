# SPDX-License-Identifier: Apache-2.0
"""
Standard wiring for the Data Integration Assistant pipeline.

Provides two convenience factory functions:

    bootstrap()              → IntegrationSession  (most common entry point)
    build_apply_registry()   → ApplyTargetRegistry  (for session.apply())

The built-in wiring covers the STRUCTURED_MAPPING path:
    Interpret: DeterministicInterpreter → LLMInterpreter (optional fallback)
    Apply:     MapperXlsxApplyTarget    (key = 'mapper_xlsx')

New capabilities (ProcessNarrative, ResourceDrawing, …) can be added by
registering additional Interpreter / ApplyTarget instances into the
registries returned here — no core code needs to change.

Typical usage
-------------
    from pathlib import Path
    from ofact.env.data_integration.integration_assistant.bootstrap import bootstrap, build_apply_registry
    from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
        KnowledgeSourceAdapter,
    )

    # 1. Build session
    session = bootstrap(
        llm_client=my_openai_client,
        project_path=Path("projects/my_project"),
    )

    # 2. Load + process sources
    registry  = KnowledgeSourceAdapterRegistry.default()
    summaries = [registry.get_adapter(p).extract(p) for p in source_paths]
    session.add_sources(summaries)

    # 3. (Optional) Review + refine
    print(session.summary())
    session.refine_column("orders", "OrderID", identification=1)

    # 4. Confirm + export
    session.confirm_all()
    session.export_to_excel(Path("projects/my_project/mapper.xlsx"))

    # -- OR -- route through ApplyTargetRegistry (generic path)
    registry = build_apply_registry(project_path=Path("projects/my_project"))
    session.apply(Path("projects/my_project/mapper.xlsx"), registry)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Registry factories ────────────────────────────────────────────────────────


def build_interpreter_registry(
    llm_client: Optional[Any] = None,
    patterns: Optional[list] = None,
    min_type_confidence: float = 0.45,
):
    """
    Build the standard InterpreterRegistry.

    STRUCTURED_MAPPING chain (in priority order):
        1. StructuredDeterministicInterpreter  — fast, zero LLM cost.
        2. StructuredLLMInterpreter            — fallback if llm_client provided.

    Args:
        llm_client:          LLMClientProtocol implementation (optional).
        patterns:            Custom ColumnPattern list (None → DEFAULT_PATTERNS).
        min_type_confidence: Threshold below which deterministic interpreter
                             raises and the next interpreter in the chain is tried.

    Returns:
        InterpreterRegistry — ready to pass to IntegrationAssistant(interpreter_registry=…).
    """
    from ofact.env.data_integration.integration_assistant.capabilities.interpreters import (
        StructuredDeterministicInterpreter,
        StructuredLLMInterpreter,
    )
    from ofact.env.data_integration.integration_assistant.core.classification import (
        ContentType,
    )
    from ofact.env.data_integration.integration_assistant.core.interpreter import (
        InterpreterRegistry,
    )

    registry = InterpreterRegistry().register(
        ContentType.STRUCTURED_MAPPING,
        StructuredDeterministicInterpreter(
            patterns=patterns,
            min_type_confidence=min_type_confidence,
        ),
    )

    if llm_client is not None:
        registry.register(
            ContentType.STRUCTURED_MAPPING,
            StructuredLLMInterpreter(llm_client),
        )
        logger.debug("bootstrap: LLM fallback interpreter registered.")

    return registry


def build_apply_registry(
    project_path: Optional[Path] = None,
    blocks_path: Optional[Path] = None,
    change_handler: Optional[Any] = None,
):
    """
    Build the standard ApplyTargetRegistry.

    Registered targets:
        'mapper_xlsx' → MapperXlsxApplyTarget   (always)
        'mapper_yaml' → MapperYamlApplyTarget   (always)
        'state_model' → StateModelApplyTarget   (only if change_handler is given)

    Args:
        project_path:   Root directory of the OFacT project (used for relative paths).
        blocks_path:    Path to the blocks defaults file (optional).
        change_handler: The sm_update change handler bound to the target twin.
                        Required to enable the 'state_model' target, which applies
                        StateModelDiffProposals to the live state model instead of
                        writing a file. If None, state-model diffs cannot be applied
                        and only the file-based targets are registered.

    Returns:
        ApplyTargetRegistry — pass to IntegrationSession.apply(output_path, registry).
    """
    from ofact.env.data_integration.integration_assistant.capabilities.apply_targets import (
        MapperXlsxApplyTarget,
        MapperYamlApplyTarget,
        StateModelApplyTarget,
    )
    from ofact.env.data_integration.integration_assistant.core.apply import (
        ApplyTargetRegistry,
    )

    registry = (
        ApplyTargetRegistry()
        .register(
            MapperXlsxApplyTarget.APPLY_TARGET_KEY,
            MapperXlsxApplyTarget(project_path=project_path, blocks_path=blocks_path),
        )
        .register(
            MapperYamlApplyTarget.APPLY_TARGET_KEY,
            MapperYamlApplyTarget(),
        )
    )
    # State-model target only if a change handler is available (needs a live twin).
    if change_handler is not None:
        registry.register(
            StateModelApplyTarget.APPLY_TARGET_KEY,
            StateModelApplyTarget(change_handler),
        )
    return registry


# ── Main entry point ──────────────────────────────────────────────────────────


def bootstrap(
    llm_client: Optional[Any] = None,
    project_path: Optional[Path] = None,
    blocks_path: Optional[Path] = None,
    patterns: Optional[list] = None,
    min_deterministic_confidence: float = 0.45,
):
    """
    Create a fully wired IntegrationSession with standard components.

    The returned session uses the built-in two-stage interpretation path
    (deterministic → LLM fallback) for STRUCTURED_MAPPING sources.
    All other ContentTypes fall back to a placeholder proposal; register
    additional interpreters via session.agent.interpreter_registry if needed.

    Args:
        llm_client:                   LLMClientProtocol implementation (optional).
                                      If None, only the deterministic stage runs.
        project_path:                 Root directory of the OFacT project.
                                      Used for relative paths in mapper exports.
        blocks_path:                  Path to the blocks defaults file (optional).
        patterns:                     Custom ColumnPattern list for the deterministic
                                      handler.  None → DEFAULT_PATTERNS.
        min_deterministic_confidence: Confidence threshold for the deterministic
                                      interpreter.  Default: 0.45.

    Returns:
        IntegrationSession — ready to receive SourceSummaries via add_sources().

    Example:
        session = bootstrap(
            llm_client=my_client,
            project_path=Path("projects/demo"),
        )
        session.add_sources(summaries)
        session.confirm_all()
        session.export_to_excel(Path("projects/demo/mapper.xlsx"))
    """
    from ofact.env.data_integration.integration_assistant.agent.integration_assistant import (
        IntegrationAssistant,
    )
    from ofact.env.data_integration.integration_assistant.agent.session import (
        IntegrationSession,
    )

    project_path = Path(project_path) if project_path else None
    blocks_path = Path(blocks_path) if blocks_path else None

    # ← build + wire the registry
    interpreter_registry = build_interpreter_registry(
        llm_client=llm_client,
        patterns=patterns,
        min_type_confidence=min_deterministic_confidence,
    )

    agent = IntegrationAssistant(
        llm_client=llm_client,
        patterns=patterns,
        min_deterministic_confidence=min_deterministic_confidence,
        interpreter_registry=interpreter_registry,  # ← was missing
    )

    session = IntegrationSession(
        agent=agent,
        project_path=project_path,
        blocks_path=blocks_path,
    )
    logger.info(
        "Data Integration Assistant bootstrap complete — llm=%s  project=%s.",
        "configured" if llm_client else "not configured",
        project_path or "(not set)",
    )
    return session
