# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the docs index and the tool ``search_docs`` (T-0215).

Usage example:
    pytest -q ofact/cross_cutting/llm/tests/test_knowledge.py
"""

import os
import time
from pathlib import Path

import pytest

from ofact.cross_cutting.llm.knowledge import (
    DocsIndex,
    DocSection,
    register_knowledge_tools,
    search_docs,
    split_markdown,
)
from ofact.cross_cutting.llm.model import ToolCall
from ofact.cross_cutting.llm.registry import ToolRegistry

_GLOSSARY = """---
status: as-is
---

<!-- marker -->

# 12. Glossary

| Term | Meaning |
|------|---------|
| **Entities** | |
| Resource | Entity that transforms other entities. |
| Process Execution | Execution of a Process by Resources, planned or executed. |
"""

_ADR = """# 0042. A StateModel is exported as OCEL

## Context

Users want event logs.

## Decision

The button Export OCEL writes orders.xlsx and executions.xlsx.
"""


@pytest.fixture
def repository(tmp_path) -> Path:
    (tmp_path / "docs/architecture/adr").mkdir(parents=True)
    (tmp_path / "docs/architecture/12-glossary.md").write_text(_GLOSSARY)
    (tmp_path / "docs/architecture/adr/0042-ocel.md").write_text(_ADR)
    (tmp_path / "ofact_ui").mkdir()
    (tmp_path / "ofact_ui/README.md").write_text("# UI\n\nStart the app with app.py.\n")
    return tmp_path


def test_sections_keep_heading_and_path():
    sections = split_markdown("docs/adr.md", _ADR)
    assert DocSection("docs/adr.md", "Context", "Users want event logs.") in sections


def test_glossary_rows_are_single_entries():
    sections = split_markdown("docs/architecture/12-glossary.md", _GLOSSARY)
    assert [s.heading for s in sections] == ["Resource", "Process Execution"]


def test_frontmatter_and_comments_are_dropped():
    text = " ".join(s.text for s in split_markdown("g.md", _GLOSSARY))
    assert "status" not in text and "marker" not in text


def test_glossary_term_ranks_first(repository):
    index = DocsIndex.of_repository(repository)
    assert index.search("What is a ProcessExecution?")[0][1].heading == (
        "Process Execution"
    )


def test_german_cognate_finds_the_glossary_term(repository):
    index = DocsIndex.of_repository(repository)
    assert index.search("Was ist eine Ressource?")[0][1].heading == "Resource"


def test_no_match_gives_no_sections(repository):
    assert DocsIndex.of_repository(repository).search("banana") == []


def test_ranker_can_be_replaced(repository):
    class First:
        def rank(self, query, sections):
            return [(1.0, sections[0])]

    index = DocsIndex.of_repository(repository, ranker=First())
    assert len(index.search("anything")) == 1


def test_index_is_cached_and_rebuilt_on_change(repository):
    first = DocsIndex.of_repository(repository)
    assert DocsIndex.of_repository(repository) is first
    readme = repository / "ofact_ui/README.md"
    readme.write_text("# UI\n\nThe Factotum answers questions.\n")
    later = time.time() + 5
    os.utime(readme, (later, later))
    assert DocsIndex.of_repository(repository) is not first


def test_tool_returns_path_heading_and_text(repository):
    registry = ToolRegistry()
    register_knowledge_tools(registry, repository)
    result = registry.call(ToolCall("c1", "search_docs", {"query": "export OCEL"}))
    assert not result.error
    assert "docs/architecture/adr/0042-ocel.md" in result.content
    assert registry.is_read_only("search_docs")


def test_tool_limits_the_number_of_sections(repository):
    index = DocsIndex.of_repository(repository)
    assert len(search_docs(index, "Resource Process Execution OCEL", limit=1)) == 1
