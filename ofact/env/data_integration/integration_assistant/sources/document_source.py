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

Document Source Adapters — PDF, Word (.docx), and plain-text extraction.

All adapters follow the KnowledgeSourceAdapter contract:
  - extract() never raises; errors are stored in SourceSummary.error.
  - PDF and Word adapters use lazy imports so missing optional libraries
    produce an informative SourceSummary.error rather than an ImportError
    at module-load time.

Optional dependencies:
    pip install pdfplumber      # PDF text extraction
    pip install python-docx    # Word (.docx) text extraction
    (Markdown / TXT require no extra packages)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    KnowledgeSourceAdapter,
    SourceModality,
    SourceSummary,
)

logger = logging.getLogger(__name__)


# ── PDF ───────────────────────────────────────────────────────────────────────


class PDFKnowledgeAdapter(KnowledgeSourceAdapter):
    """
    Extracts plain text from PDF files using pdfplumber.

    All pages are concatenated with page-header separators.
    Page count and number of pages read are stored in
    SourceSummary.metadata["page_count"] / ["pages_read"].

    Optional dependency: pip install pdfplumber

    Supported kwargs in extract():
        max_pages (int | None): Maximum pages to read. Default: all.
    """

    SUPPORTED_SUFFIXES = (".pdf",)

    def extract(
        self,
        path: str | Path,
        max_pages: Optional[int] = None,
        **kwargs,
    ) -> SourceSummary:
        """
        Extract text from the PDF at *path*.

        Args:
            path:      Path to the PDF file.
            max_pages: Maximum pages to read. Default: None (all pages).

        Returns:
            SourceSummary (DOCUMENT) with raw_text populated.
            On missing pdfplumber or read error: summary with error set.
        """
        path = Path(path)

        # Lazy import — pdfplumber is optional
        try:
            import pdfplumber  # noqa: WPS433
        except ImportError:
            return SourceSummary(
                source_path=str(path),
                modality=SourceModality.DOCUMENT,
                error=(
                    "pdfplumber is not installed. "
                    "Install it via: pip install pdfplumber"
                ),
            )

        try:
            pages_text: list[str] = []
            with pdfplumber.open(path) as pdf:
                page_count = len(pdf.pages)
                pages_to_read = pdf.pages[:max_pages] if max_pages else pdf.pages
                for i, page in enumerate(pages_to_read, start=1):
                    text = page.extract_text() or ""
                    pages_text.append(f"--- Page {i} ---\n{text}")

            raw_text = "\n\n".join(pages_text)
            summary = SourceSummary(
                source_path=str(path),
                modality=SourceModality.DOCUMENT,
                raw_text=raw_text,
                metadata={
                    "page_count": page_count,
                    "pages_read": len(pages_to_read),
                },
            )
            logger.debug("PDFKnowledgeAdapter: %s", summary.short_repr())
            return summary

        except Exception as exc:
            logger.warning("PDFKnowledgeAdapter failed on '%s': %s", path, exc)
            return SourceSummary(
                source_path=str(path),
                modality=SourceModality.DOCUMENT,
                error=str(exc),
            )


# ── Word ──────────────────────────────────────────────────────────────────────


class WordKnowledgeAdapter(KnowledgeSourceAdapter):
    """
    Extracts plain text from Word documents (.docx) using python-docx.

    Non-empty paragraphs are joined with newlines.  Paragraph count is stored
    in SourceSummary.metadata["paragraph_count"].

    Optional dependency: pip install python-docx

    Note: .doc (legacy binary format) is NOT supported.  Convert to .docx first.
    """

    SUPPORTED_SUFFIXES = (".docx",)

    def extract(
        self,
        path: str | Path,
        **kwargs,
    ) -> SourceSummary:
        """
        Extract text from the Word document at *path*.

        Args:
            path: Path to the .docx file.

        Returns:
            SourceSummary (DOCUMENT) with raw_text populated.
            On missing python-docx or read error: summary with error set.
        """
        path = Path(path)

        # Lazy import — python-docx is optional
        try:
            from docx import Document  # noqa: WPS433
        except ImportError:
            return SourceSummary(
                source_path=str(path),
                modality=SourceModality.DOCUMENT,
                error=(
                    "python-docx is not installed. "
                    "Install it via: pip install python-docx"
                ),
            )

        try:
            doc = Document(str(path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            raw_text = "\n".join(paragraphs)

            summary = SourceSummary(
                source_path=str(path),
                modality=SourceModality.DOCUMENT,
                raw_text=raw_text,
                metadata={"paragraph_count": len(paragraphs)},
            )
            logger.debug("WordKnowledgeAdapter: %s", summary.short_repr())
            return summary

        except Exception as exc:
            logger.warning("WordKnowledgeAdapter failed on '%s': %s", path, exc)
            return SourceSummary(
                source_path=str(path),
                modality=SourceModality.DOCUMENT,
                error=str(exc),
            )


# ── Plain text (MD / TXT / RST / LOG) ────────────────────────────────────────


class PlainTextKnowledgeAdapter(KnowledgeSourceAdapter):
    """
    Reads plain text files (Markdown, TXT, RST, LOG) as-is.

    No optional dependencies required.  File size is stored in
    SourceSummary.metadata["size_bytes"].

    Supported kwargs in extract():
        encoding (str): File encoding. Default: "utf-8".
    """

    SUPPORTED_SUFFIXES = (".md", ".txt", ".rst", ".log")

    def extract(
        self,
        path: str | Path,
        encoding: str = "utf-8",
        **kwargs,
    ) -> SourceSummary:
        """
        Read the plain-text file at *path* and return its content.

        Args:
            path:     Path to the text file.
            encoding: File encoding. Default: "utf-8".
                      Decoding errors are replaced (no UnicodeDecodeError).

        Returns:
            SourceSummary (DOCUMENT) with raw_text populated.
            On read error: summary with error set.
        """
        path = Path(path)
        try:
            raw_text = path.read_text(encoding=encoding, errors="replace")
            summary = SourceSummary(
                source_path=str(path),
                modality=SourceModality.DOCUMENT,
                raw_text=raw_text,
                metadata={
                    "encoding": encoding,
                    "size_bytes": path.stat().st_size,
                },
            )
            logger.debug("PlainTextKnowledgeAdapter: %s", summary.short_repr())
            return summary

        except Exception as exc:
            logger.warning("PlainTextKnowledgeAdapter failed on '%s': %s", path, exc)
            return SourceSummary(
                source_path=str(path),
                modality=SourceModality.DOCUMENT,
                error=str(exc),
            )
