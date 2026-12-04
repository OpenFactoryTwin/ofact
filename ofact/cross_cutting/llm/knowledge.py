# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the docs index of the Assistants and their tool ``search_docs`` (T-0215).

The repository docs (arc42 chapters, ADRs, READMEs, UI docs) are split into sections by
heading; every row of a glossary table (first column "Term") is a section of its own. A
``Ranker`` orders the sections for a query — keyword ranking now, embeddings can replace
it later (ADR 0044).

Usage example:
    index = DocsIndex.of_repository(Path("."))
    for score, section in index.search("What is a ProcessExecution?"):
        print(section.path, section.heading)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Optional, Protocol

from ofact.cross_cutting.llm.model import Tool
from ofact.cross_cutting.llm.registry import Source, ToolRegistry

_SOURCES = (
    "docs/architecture/*.md",
    "docs/architecture/adr/*.md",
    "ofact_ui/README.md",
    "ofact_ui/docs/*.md",
    "ofact_ui/modules/**/README.md",
    "ofact/**/README.md",
)
_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
_TOKEN = re.compile(r"[A-Za-zÄÖÜäöüß0-9]+")
_STOP = frozenset(
    "a an and are as at be by can do does for from how i in is it of on or the to what "
    "which with der die das ein eine einen ist sind und oder wie was wo wer mit für von "
    "zu im in den dem des kann ich".split()
)


@dataclass(frozen=True)
class DocSection:
    """One searchable part of a doc file.

    Attributes:
        path: Repository-relative path of the file.
        heading: Heading of the section (or the glossary term).
        text: Text of the section.
    """

    path: str
    heading: str
    text: str


def _tokens(text: str) -> list[str]:
    """Lower-case words; CamelCase is also split into its parts."""
    words = []
    for word in _TOKEN.findall(text):
        parts = re.findall(r"[A-ZÄÖÜ]?[a-zäöüß0-9]+|[A-ZÄÖÜ]+(?![a-z])", word)
        words.append(word.lower())
        if len(parts) > 1:
            words.extend(p.lower() for p in parts)
    return [w for w in words if w not in _STOP and len(w) > 1]


def _glossary_rows(lines: list[str]) -> Optional[list[tuple[str, str]]]:
    """``(term, meaning)`` of a table whose first column is "Term", else None."""
    rows = [line for line in lines if line.lstrip().startswith("|")]
    if not rows:
        return None
    header = [c.strip().lower() for c in rows[0].strip().strip("|").split("|")]
    if not header or header[0] != "term":
        return None
    entries = []
    for row in rows[2:]:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        if len(cells) >= 2 and cells[0] and cells[1]:
            entries.append((cells[0].strip("*` "), " ".join(cells[1:]).strip()))
    return entries


def split_markdown(path: str, text: str) -> list[DocSection]:
    """Split a Markdown file into sections by heading; glossary rows become sections.

    Args:
        path: Repository-relative path, kept in every section.
        text: File content (frontmatter and HTML comments are dropped).

    Returns:
        The sections with non-empty text.
    """
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    sections, heading, lines = [], Path(path).stem, []

    def close():
        glossary = _glossary_rows(lines)
        if glossary:
            sections.extend(
                DocSection(path, term, meaning) for term, meaning in glossary
            )
            return
        body = "\n".join(lines).strip()
        if body:
            sections.append(DocSection(path, heading, body))

    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            close()
            heading, lines = match.group(2).strip(), []
        else:
            lines.append(line)
    close()
    return sections


class Ranker(Protocol):
    """Orders sections by relevance for a query (keyword now, embeddings later)."""

    def rank(
        self, query: str, sections: list[DocSection]
    ) -> list[tuple[float, DocSection]]:
        """Scored sections, best first; sections without relevance are left out."""


def _similar(a: str, b: str) -> bool:
    """Equal words, or close spellings of longer words (e.g. Ressource / Resource)."""
    if a == b:
        return True
    if min(len(a), len(b)) < 5 or a[0] != b[0] or abs(len(a) - len(b)) > 2:
        return False
    matcher = SequenceMatcher(None, a, b)
    return matcher.quick_ratio() >= 0.85 and matcher.ratio() >= 0.85


class KeywordRanker:
    """TF-IDF-like keyword ranking.

    A match in the heading counts three times; a heading fully contained in the query
    (e.g. a glossary term) doubles the score. Tokens are computed once per section list.
    """

    def __init__(self) -> None:
        self._prepared: tuple = (None, None)

    def _prepare(self, sections: list[DocSection]) -> tuple:
        if self._prepared[0] is not sections:
            documents = [
                (Counter(_tokens(s.heading)), Counter(_tokens(s.text)))
                for s in sections
            ]
            vocabulary = set()
            for heading, body in documents:
                vocabulary |= set(heading) | set(body)
            self._prepared = (sections, (documents, vocabulary))
        return self._prepared[1]

    def rank(
        self, query: str, sections: list[DocSection]
    ) -> list[tuple[float, DocSection]]:
        terms = set(_tokens(query))
        if not terms:
            return []
        documents, vocabulary = self._prepare(sections)
        matches = {term: {w for w in vocabulary if _similar(term, w)} for term in terms}
        matched_words = set().union(*matches.values())
        frequency = Counter()
        for heading, body in documents:
            words = set(heading) | set(body)
            for term, similar in matches.items():
                if words & similar:
                    frequency[term] += 1
        scored = []
        for section, (heading, body) in zip(sections, documents):
            score = 0.0
            for term, similar in matches.items():
                hits = sum(3 * heading[w] + body[w] for w in similar)
                if hits:
                    idf = math.log(1 + len(sections) / frequency[term])
                    score += idf * (1 + math.log(hits))
            if not score:
                continue
            if heading and set(heading) <= matched_words:
                score *= 2
            # long sections match more words by chance: a mild length penalty
            length = sum(body.values())
            scored.append((score / (1 + 0.1 * math.log(1 + length)), section))
        return sorted(scored, key=lambda item: -item[0])


class DocsIndex:
    """The sections of a set of doc files with a ranker."""

    def __init__(self, sections: list[DocSection], ranker: Optional[Ranker] = None):
        self.sections = sections
        self.ranker = ranker or KeywordRanker()

    @classmethod
    def of_files(
        cls, root: Path, files: Iterable[Path], ranker: Optional[Ranker] = None
    ) -> "DocsIndex":
        """Index the given files; paths are kept relative to ``root``."""
        sections = []
        for file in sorted(set(files)):
            relative = file.relative_to(root).as_posix()
            sections.extend(split_markdown(relative, file.read_text(encoding="utf-8")))
        return cls(sections, ranker)

    @classmethod
    def of_repository(cls, root: Path, ranker: Optional[Ranker] = None) -> "DocsIndex":
        """Index the repository docs (arc42, ADRs, READMEs, UI docs); cached per state."""
        return _cached_index(root.resolve(), ranker)

    def search(self, query: str, limit: int = 5) -> list[tuple[float, DocSection]]:
        """The best sections for ``query``."""
        return self.ranker.rank(query, self.sections)[:limit]


_CACHE: dict = {}


def _source_files(root: Path) -> list[Path]:
    return [f for pattern in _SOURCES for f in root.glob(pattern) if f.is_file()]


def _cached_index(root: Path, ranker: Optional[Ranker]) -> DocsIndex:
    files = _source_files(root)
    signature = tuple(sorted((str(f), f.stat().st_mtime_ns) for f in files))
    key = (root, type(ranker).__name__ if ranker else None)
    cached = _CACHE.get(key)
    if cached is None or cached[0] != signature:
        cached = (signature, DocsIndex.of_files(root, files, ranker))
        _CACHE[key] = cached
    return cached[1]


SEARCH_DOCS = Tool(
    "search_docs",
    "Search the OFacT documentation (glossary, architecture chapters, ADRs, READMEs, "
    "UI guides). Use English terms of the OFacT glossary in the query. Returns sections "
    "with their file path and heading; cite them in the answer.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search words in English."},
            "limit": {"type": "integer", "description": "Number of sections (1-8)."},
        },
        "required": ["query"],
    },
)


def search_docs(index: DocsIndex, query: str, limit: int = 5) -> list[dict]:
    """``search_docs`` tool result: path, heading and text (cut) of the best sections."""
    limit = max(1, min(int(limit), 8))
    return [
        {"path": s.path, "heading": s.heading, "text": s.text[:800]}
        for _, s in index.search(query, limit)
    ]


EXPLAIN_RULES = (
    "Questions about OFacT (what it can do, pages, terms, architecture): call "
    "search_docs first and answer only from the returned sections. Cite every section "
    "you use as (path § heading). If no returned section answers the question, say that "
    "no source was found in the OFacT documentation instead of guessing."
)


def _sources(result: list[dict]) -> list[Source]:
    return [Source(entry["path"], entry["heading"]) for entry in result]


def register_knowledge_tools(registry: ToolRegistry, root: Path) -> None:
    """Register ``search_docs`` (read-only, cites its sections) and the explain rules."""
    registry.register(
        SEARCH_DOCS,
        lambda query, limit=5: search_docs(DocsIndex.of_repository(root), query, limit),
        cite=_sources,
    )
    registry.add_instructions(EXPLAIN_RULES)
