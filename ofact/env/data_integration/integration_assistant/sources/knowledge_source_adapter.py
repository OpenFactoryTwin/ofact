"""
#############################################################
This program and the accompanying materials are made available under the
terms of the Apache License, Version 2.0 which is available at
https://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
License for the specific language governing permissions and limitations
under the License.

SPDX-License-Identifier: Apache-2.0
#############################################################

Knowledge Source Adapter — abstract base, SourceSummary, and Registry.

This module defines the contract every assistant source adapter must satisfy
and the normalised payload (SourceSummary) that the agent receives regardless
of the underlying file type.

Design
------
                 file on disk
                      │
         KnowledgeSourceAdapter.extract()
                      │
                SourceSummary
                      │
         SourceSummary.to_llm_context()
                      │
               LLM prompt string
                      │
               MappingProposal(s)

The agent always works with a SourceSummary — it never touches raw files or
pandas DataFrames directly.  This makes the agent independent of file format
and easy to unit-test with synthetic summaries.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)


# ── SourceModality ────────────────────────────────────────────────────────────


class SourceModality(Enum):
    """
    The modality of an external knowledge source.

    Determines which KnowledgeSourceAdapter implementation is chosen by the
    Registry and which fields of SourceSummary are populated.

    Members:
        STRUCTURED: Tabular data (XLSX, CSV).  Populates columns, dtypes,
                    sample_rows, n_rows.
        DOCUMENT:   Unstructured text (PDF, Word, Markdown, TXT).
                    Populates raw_text.
        IMAGE:      Planned — not yet implemented.
    """

    STRUCTURED = "structured"
    DOCUMENT = "document"
    IMAGE = "image"  # reserved


# ── SourceSummary ─────────────────────────────────────────────────────────────


@dataclass
class SourceSummary:
    """
    Normalised payload produced by every KnowledgeSourceAdapter.extract().

    The agent receives a SourceSummary regardless of the underlying file type.
    Fields that are not applicable to a given modality are left as
    defaults (empty list / empty string / 0).

    Attributes:
        source_path:  Absolute path to the source file.
        modality:     File modality (STRUCTURED or DOCUMENT).
        columns:      Column names — STRUCTURED only.
        dtypes:       {column: dtype_string} — STRUCTURED only.
        sample_rows:  First n rows as list of dicts — STRUCTURED only.
        n_rows:       Total number of rows in the file — STRUCTURED only.
        raw_text:     Extracted plain text — DOCUMENT only.
        metadata:     Arbitrary extra info (sheet name, page count, …).
        error:        Non-empty string if extraction failed.
                      The agent must check is_ok before using content fields.
    """

    source_path: str
    modality: SourceModality
    columns: list[str] = field(default_factory=list)
    dtypes: dict[str, str] = field(default_factory=dict)
    sample_rows: list[dict] = field(default_factory=list)
    n_rows: int = 0
    raw_text: str = ""
    metadata: dict = field(default_factory=dict)
    error: str = ""

    # ── State ─────────────────────────────────────────────────────────────────

    @property
    def is_ok(self) -> bool:
        """True if extraction succeeded (no error stored)."""
        return not self.error

    # ── LLM context ───────────────────────────────────────────────────────────

    def to_llm_context(self, max_text_chars: int = 4_000) -> str:
        """
        Render the summary as a plain-text string for inclusion in an LLM prompt.

        For STRUCTURED sources, emits column names, dtypes, and sample rows.
        For DOCUMENT sources, emits the raw text (truncated to max_text_chars).
        On error, emits a single ERROR line so the agent can handle gracefully.

        Args:
            max_text_chars: Maximum number of raw_text characters to include
                            for DOCUMENT sources.  Default: 4 000.

        Returns:
            A human-readable, LLM-friendly string representation.
        """
        if not self.is_ok:
            return f"ERROR reading '{Path(self.source_path).name}': {self.error}"

        if self.modality == SourceModality.STRUCTURED:
            lines: list[str] = [
                f"Source file : {Path(self.source_path).name}",
                f"Total rows  : {self.n_rows}",
                f"Columns ({len(self.columns)}): {', '.join(self.columns)}",
                "",
                "Column data types:",
            ]
            for col, dtype in self.dtypes.items():
                lines.append(f"  {col!r}: {dtype}")

            if self.sample_rows:
                lines.append(
                    f"\nSample rows (first {len(self.sample_rows)} of {self.n_rows}):"
                )
                for i, row in enumerate(self.sample_rows, start=1):
                    lines.append(f"  [{i}] {row}")

            if self.metadata:
                lines.append(f"\nMetadata: {self.metadata}")

            return "\n".join(lines)

        if self.modality == SourceModality.DOCUMENT:
            text = self.raw_text
            truncated = len(text) > max_text_chars
            if truncated:
                text = text[:max_text_chars]
            header = (
                f"Source file : {Path(self.source_path).name}\n"
                f"Characters  : {len(self.raw_text)}"
                + (f" (showing first {max_text_chars})" if truncated else "")
                + (f"\nMetadata    : {self.metadata}" if self.metadata else "")
                + "\n\n"
            )
            return header + text

        # ── IMAGE ──────────────────────────────────────────────────────────
        if self.modality == SourceModality.IMAGE:
            meta = self.metadata
            lines: list[str] = [
                f"Source file : {Path(self.source_path).name}",
                f"Dimensions  : {meta.get('width', '?')} × {meta.get('height', '?')} px",
                f"Mode        : {meta.get('mode', '?')}",
                f"Format      : {meta.get('format', '?')}",
            ]
            if "exif" in meta:
                _USEFUL_EXIF = {"DateTime", "Make", "Model", "ImageDescription"}
                exif_lines = [
                    f"  {k}: {v}" for k, v in meta["exif"].items() if k in _USEFUL_EXIF
                ]
                if exif_lines:
                    lines.append("\nEXIF (selected):")
                    lines.extend(exif_lines)

            if self.raw_text:
                text = self.raw_text
                truncated = len(text) > max_text_chars
                if truncated:
                    text = text[:max_text_chars]
                lines.append(
                    f"\nOCR text ({len(self.raw_text):,} chars"
                    + (f", showing first {max_text_chars}" if truncated else "")
                    + "):"
                )
                lines.append(text)
            else:
                lines.append("\nOCR text: (none extracted)")

            return "\n".join(lines)

        # Unknown modality fallback
        return (
            f"Source: {self.source_path} [{self.modality.value}]"
            " — no text extraction available."
        )

    # ── Repr ──────────────────────────────────────────────────────────────────

    def short_repr(self) -> str:
        """One-line human-readable summary for logging."""
        name = Path(self.source_path).name
        if not self.is_ok:
            return f"[ERROR] {name}: {self.error}"
        if self.modality == SourceModality.STRUCTURED:
            return f"[structured] {name} — {len(self.columns)} cols, {self.n_rows} rows"
        if self.modality == SourceModality.IMAGE:
            w = self.metadata.get("width", "?")
            h = self.metadata.get("height", "?")
            ocr_info = f", {len(self.raw_text):,} OCR chars" if self.raw_text else ""
            return f"[image] {name} — {w}×{h} px{ocr_info}"
        return f"[document] {name} — {len(self.raw_text):,} chars"

    def __repr__(self) -> str:
        return f"SourceSummary({self.short_repr()})"


# ── KnowledgeSourceAdapter ────────────────────────────────────────────────────


class KnowledgeSourceAdapter(ABC):
    """
    Abstract base class for all assistant source adapters.

    Each subclass handles ONE family of file types and produces a
    SourceSummary that the agent can reason about when proposing
    DataEntryMappings.

    Contract
    --------
    - extract() must NEVER raise.  All exceptions are caught and stored in
      SourceSummary.error so the agent can handle them gracefully.
    - Subclasses declare supported file extensions via SUPPORTED_SUFFIXES.
    """

    #: Lower-case file extensions with leading dot (e.g. ".xlsx", ".pdf").
    SUPPORTED_SUFFIXES: tuple[str, ...] = ()

    @abstractmethod
    def extract(self, path: str | Path, **kwargs) -> SourceSummary:
        """
        Read the file at *path* and return a SourceSummary.

        Args:
            path:    Path to the source file.
            **kwargs: Adapter-specific options (sheet_name, n_sample, …).

        Returns:
            SourceSummary.  On failure: SourceSummary with error set.
        """

    @classmethod
    def supports(cls, path: str | Path) -> bool:
        """Return True if this adapter can handle the file at *path*."""
        return Path(path).suffix.lower() in cls.SUPPORTED_SUFFIXES


# ── KnowledgeSourceAdapterRegistry ───────────────────────────────────────────


class KnowledgeSourceAdapterRegistry:
    """
    Auto-selects the correct KnowledgeSourceAdapter for a given file path.

    Adapters are registered in priority order; get_adapter(path) returns the
    first registered adapter whose SUPPORTED_SUFFIXES contains the file's
    extension.

    Usage:
        registry = KnowledgeSourceAdapterRegistry.default()
        adapter  = registry.get_adapter("data/bom.xlsx")
        summary  = adapter.extract("data/bom.xlsx", n_sample=10)
    """

    def __init__(self) -> None:
        self._adapters: list[KnowledgeSourceAdapter] = []

    def register(
        self, adapter: KnowledgeSourceAdapter
    ) -> "KnowledgeSourceAdapterRegistry":
        """Register an adapter (appended to the priority list). Returns self."""
        self._adapters.append(adapter)
        return self

    def get_adapter(self, path: str | Path) -> KnowledgeSourceAdapter:
        """
        Return the first registered adapter that supports *path*.

        Args:
            path: File path whose extension is matched against adapters.

        Returns:
            The matching KnowledgeSourceAdapter instance.

        Raises:
            ValueError: If no registered adapter supports the file extension.
        """
        for adapter in self._adapters:
            if adapter.supports(path):
                return adapter

        registered = [type(a).__name__ for a in self._adapters]
        raise ValueError(
            f"No KnowledgeSourceAdapter registered for "
            f"'{Path(path).suffix}' files.\n"
            f"Registered adapters: {registered}"
        )

    @classmethod
    def default(cls) -> "KnowledgeSourceAdapterRegistry":
        from ofact.env.data_integration.integration_assistant.sources.structured_source import (
            CSVKnowledgeAdapter,
            XLSXKnowledgeAdapter,
        )
        from ofact.env.data_integration.integration_assistant.sources.document_source import (
            PDFKnowledgeAdapter,
            PlainTextKnowledgeAdapter,
            WordKnowledgeAdapter,
        )
        from ofact.env.data_integration.integration_assistant.sources.image_source import (
            ImageKnowledgeAdapter,
        )

        registry = cls()
        (
            registry.register(XLSXKnowledgeAdapter())
            .register(CSVKnowledgeAdapter())
            .register(PDFKnowledgeAdapter())
            .register(WordKnowledgeAdapter())
            .register(PlainTextKnowledgeAdapter())
            .register(ImageKnowledgeAdapter())  # ← neu
        )
        logger.debug(
            "KnowledgeSourceAdapterRegistry.default(): %d adapters registered.",
            len(registry._adapters),
        )
        return registry
