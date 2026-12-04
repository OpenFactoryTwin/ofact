# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the public API of the Assistant packages at their ADR 0046 locations.

Every name another package imported from the former ``env/data_integration/copilot`` is
listed at its new location (E-028 T-0264 inventory). Entries of a move that is not done
yet are expected to fail (``xfail``, strict); each move task removes the mark of its
entries, so an unmarked entry must import.

Usage example:
    pytest -q ofact/tests/test_assistant_public_api.py
"""

import importlib

import pytest

_LLM = "ofact.cross_cutting.llm"
_TOOLS = "ofact.planning_services.assistant"
_INTEGRATION = "ofact.env.data_integration.integration_assistant"

# (new module, name, move task); the move task is still open while it is listed in PENDING
PUBLIC_API = [
    (f"{_LLM}.client", "available_models", "T-0260"),
    (f"{_LLM}.client", "default_text_model", "T-0260"),
    (f"{_LLM}.client", "get_llm_client", "T-0260"),
    (f"{_LLM}.model", "AssistantReply", "T-0260"),
    (f"{_LLM}.model", "ScriptedLLM", "T-0260"),
    (f"{_LLM}.model", "ToolCall", "T-0260"),
    (f"{_LLM}.loop", "TraceEntry", "T-0260"),
    (f"{_LLM}.loop", "run_assistant", "T-0260"),
    (f"{_LLM}.registry", "Source", "T-0260"),
    (f"{_LLM}.registry", "ToolRegistry", "T-0260"),
    (f"{_LLM}.knowledge", "DocsIndex", "T-0260"),
    (f"{_LLM}.knowledge", "register_knowledge_tools", "T-0260"),
    (f"{_LLM}.knowledge", "search_docs", "T-0260"),
    (f"{_TOOLS}.adaption", "propose_adaption", "T-0261"),
    (f"{_TOOLS}.facts", "TOOLS", "T-0261"),
    (f"{_TOOLS}.facts", "register_fact_tools", "T-0261"),
    (f"{_TOOLS}.recommend", "register_recommend_tools", "T-0261"),
    (f"{_TOOLS}.verify", "register_verification_tools", "T-0261"),
    # Factotum parts out of the data integration (T-0262 part A, user 2026-11-26)
    (f"{_TOOLS}.adaption_interpreter", "interpret_adaption", "T-0262a"),
    (f"{_TOOLS}.apply", "apply_adaption_proposals", "T-0262a"),
    (f"{_INTEGRATION}.capabilities.apply_targets", "StateModelApplyTarget", "T-0262"),
    (f"{_INTEGRATION}.core", "source_classification", "T-0262"),
    (f"{_INTEGRATION}.core.column_mapping", "SUPPORTED_CLASSIFICATIONS", "T-0262"),
    (f"{_INTEGRATION}.core.column_mapping", "propose_columns", "T-0262"),
    (f"{_INTEGRATION}.core.source_classification", "PROFILES", "T-0262"),
    (f"{_INTEGRATION}.core.source_classification", "SourceEvidence", "T-0262"),
    (f"{_INTEGRATION}.core.source_classification", "ADAPTER_BY_SUFFIX", "T-0265"),
    (f"{_INTEGRATION}.core.source_classification", "classify", "T-0262"),
    (
        f"{_INTEGRATION}.core.source_classification",
        "load_source_classifications",
        "T-0262",
    ),
    (f"{_INTEGRATION}.proposal.proposal", "ColumnMappingProposal", "T-0262"),
]
PENDING: set[str] = set()


def _cases():
    for module, name, task in PUBLIC_API:
        marks = (
            [pytest.mark.xfail(reason=f"moved in {task}", strict=True)]
            if task in PENDING
            else []
        )
        yield pytest.param(module, name, marks=marks, id=f"{module}:{name}")


def _from_import(module: str, name: str):
    """Like ``from module import name``: an attribute, else a submodule."""
    imported = importlib.import_module(module)
    if hasattr(imported, name):
        return getattr(imported, name)
    return importlib.import_module(f"{module}.{name}")


@pytest.mark.parametrize("module, name", _cases())
def test_public_name_is_importable_at_its_new_location(module, name):
    assert _from_import(module, name) is not None
