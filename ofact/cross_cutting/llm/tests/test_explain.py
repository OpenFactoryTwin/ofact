# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests explain answers with cited sources (ADR 0044, T-0216).

Usage example:
    pytest -q ofact/cross_cutting/llm/tests/test_explain.py
"""

from pathlib import Path

import pytest

from ofact.cross_cutting.llm.knowledge import (
    EXPLAIN_RULES,
    register_knowledge_tools,
)
from ofact.cross_cutting.llm.model import (
    AssistantReply,
    ScriptedLLM,
    ToolCall,
)
from ofact.cross_cutting.llm.loop import NOT_FOUND, run_assistant
from ofact.cross_cutting.llm.registry import Source, ToolRegistry

_GLOSSARY = """# 12. Glossary

| Term | Meaning |
|------|---------|
| Resource | Entity that transforms other entities. |
"""


@pytest.fixture
def registry(tmp_path: Path) -> ToolRegistry:
    (tmp_path / "docs/architecture").mkdir(parents=True)
    (tmp_path / "docs/architecture/12-glossary.md").write_text(_GLOSSARY)
    (tmp_path / "ofact_ui").mkdir()
    (tmp_path / "ofact_ui/README.md").write_text(
        "# UI\n\n## Scenario Analytics\n\nCompares scenario columns with KPIs.\n"
    )
    registry = ToolRegistry()
    register_knowledge_tools(registry, tmp_path)
    return registry


def _search(query: str) -> AssistantReply:
    return AssistantReply(tool_calls=(ToolCall("c1", "search_docs", {"query": query}),))


def test_explain_rules_reach_the_system_prompt(registry):
    llm = ScriptedLLM([AssistantReply(text="Hi")])
    run_assistant(llm, registry, "Hi")
    assert EXPLAIN_RULES in llm.requests[0][0][0]["content"]


def test_glossary_question_is_answered_with_its_source(registry):
    llm = ScriptedLLM(
        [
            _search("Resource"),
            AssistantReply(
                text="A Resource transforms entities "
                "(docs/architecture/12-glossary.md § Resource)."
            ),
        ]
    )
    answer = run_assistant(llm, registry, "What is a Resource?")
    assert answer.cited_sources() == [
        Source("docs/architecture/12-glossary.md", "Resource")
    ]


def test_page_question_is_answered_with_its_source(registry):
    llm = ScriptedLLM(
        [
            _search("Scenario Analytics page"),
            AssistantReply(text="Scenario Analytics compares columns."),
        ]
    )
    answer = run_assistant(llm, registry, "What does Scenario Analytics show?")
    assert Source("ofact_ui/README.md", "Scenario Analytics") in answer.cited_sources()


def test_uncited_answer_lists_the_consulted_sections(registry):
    llm = ScriptedLLM([_search("Resource"), AssistantReply(text="It transforms.")])
    answer = run_assistant(llm, registry, "?")
    assert answer.cited_sources() == answer.sources and answer.sources


def test_search_without_result_ends_with_the_not_found_hint(registry):
    llm = ScriptedLLM([_search("banana"), AssistantReply(text="Bananas are ...")])
    answer = run_assistant(llm, registry, "What is a banana?")
    assert answer.text.endswith(NOT_FOUND) and answer.sources == []


def test_hint_is_not_repeated(registry):
    llm = ScriptedLLM([_search("banana"), AssistantReply(text=NOT_FOUND)])
    assert run_assistant(llm, registry, "?").text == NOT_FOUND


def test_no_search_no_hint(registry):
    llm = ScriptedLLM([AssistantReply(text="Hello")])
    assert run_assistant(llm, registry, "Hi").text == "Hello"
