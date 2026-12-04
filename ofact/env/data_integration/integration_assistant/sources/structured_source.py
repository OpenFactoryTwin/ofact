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

Structured Source Adapters — XLSX and CSV schema discovery for the Data Integration Assistant.

These adapters are purpose-built for SCHEMA DISCOVERY, not data transformation.
They do NOT reuse XLSXAdapter / CSVAdapter from the pipeline (which require
DataEntryMappings) but instead use pandas directly to inspect the raw file.

What IS reused from the pipeline adapter module:
  - find_delimiter(): automatic CSV delimiter detection — consistent behaviour
    between pipeline ingestion and assistant inspection.

Column name normalisation (newline → space) mirrors
SpreadsheetRawDataPreprocessor._normalize_column_names() so that the assistant
and the pipeline see identical column names.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    KnowledgeSourceAdapter,
    SourceModality,
    SourceSummary,
)
from ofact.env.data_integration.preprocessing.adapter.table import find_delimiter

logger = logging.getLogger(__name__)

_DEFAULT_N_SAMPLE: int = 5


# ── Shared helper ─────────────────────────────────────────────────────────────


def _dataframe_to_summary(
    df: pd.DataFrame,
    source_path: str | Path,
    n_sample: int = _DEFAULT_N_SAMPLE,
    metadata: Optional[dict] = None,
) -> SourceSummary:
    """
    Convert a pandas DataFrame into a SourceSummary.

    Shared between XLSXKnowledgeAdapter and CSVKnowledgeAdapter so that
    both produce identical SourceSummary structures.

    Args:
        df:          The loaded and column-normalised DataFrame.
        source_path: Original file path for SourceSummary.source_path.
        n_sample:    Number of sample rows to include.
        metadata:    Optional extra dict (sheet name, delimiter, …).

    Returns:
        SourceSummary with STRUCTURED modality, all content fields set.
    """
    columns = list(df.columns.astype(str))
    dtypes = {col: str(df[col].dtype) for col in columns}
    # fillna("") + astype(str) ensures JSON-safe sample values
    sample = df.head(n_sample).fillna("").astype(str).to_dict(orient="records")

    return SourceSummary(
        source_path=str(source_path),
        modality=SourceModality.STRUCTURED,
        columns=columns,
        dtypes=dtypes,
        sample_rows=sample,
        n_rows=len(df),
        metadata=metadata or {},
    )


# ── XLSX ──────────────────────────────────────────────────────────────────────


class XLSXKnowledgeAdapter(KnowledgeSourceAdapter):
    """
    Reads an Excel file (.xlsx / .xls / .xlsm) for assistant schema inspection.

    Newlines in column headers are replaced with spaces (consistent with
    SpreadsheetRawDataPreprocessor._normalize_column_names) so the assistant
    and the pipeline see identical column names.

    Supported settings (kwargs in extract()):
        sheet_name (str | int | None): Sheet to read. Default: first sheet (0).
        skiprows   (int | None):       Header rows to skip. Default: None.
        n_sample   (int):              Sample rows. Default: 5.
    """

    SUPPORTED_SUFFIXES = (".xlsx", ".xls", ".xlsm")

    def extract(
        self,
        path: str | Path,
        sheet_name: str | int | None = 0,
        skiprows: Optional[int] = None,
        n_sample: int = _DEFAULT_N_SAMPLE,
        **kwargs,
    ) -> SourceSummary:
        """
        Read the Excel file at *path* and return a SourceSummary.

        Args:
            path:       Path to the Excel file.
            sheet_name: Sheet name or 0-based index. Default: 0 (first sheet).
            skiprows:   Number of header rows to skip. Default: None.
            n_sample:   Number of sample rows in the summary. Default: 5.

        Returns:
            SourceSummary (STRUCTURED).  On failure: summary with error set.
        """
        path = Path(path)
        try:
            df: pd.DataFrame = pd.read_excel(
                path, sheet_name=sheet_name, skiprows=skiprows
            )
            # Normalise column names: replace embedded newlines with spaces
            df.columns = df.columns.astype(str).str.replace("\n", " ", regex=False)

            actual_sheet = (
                sheet_name if isinstance(sheet_name, str) else f"index={sheet_name}"
            )
            metadata = {
                "sheet_name": actual_sheet,
                "skiprows": skiprows,
            }
            summary = _dataframe_to_summary(
                df, path, n_sample=n_sample, metadata=metadata
            )
            logger.debug("XLSXKnowledgeAdapter: %s", summary.short_repr())
            return summary

        except Exception as exc:
            logger.warning("XLSXKnowledgeAdapter failed on '%s': %s", path, exc)
            return SourceSummary(
                source_path=str(path),
                modality=SourceModality.STRUCTURED,
                error=str(exc),
            )


# ── CSV ───────────────────────────────────────────────────────────────────────


class CSVKnowledgeAdapter(KnowledgeSourceAdapter):
    """
    Reads a CSV or TSV file for assistant schema inspection.

    Uses find_delimiter() (from the pipeline adapter module) for automatic
    delimiter detection — consistent with how the pipeline reads the same file.

    Supported settings (kwargs in extract()):
        n_sample (int): Sample rows. Default: 5.
    """

    SUPPORTED_SUFFIXES = (".csv", ".tsv")

    def extract(
        self,
        path: str | Path,
        n_sample: int = _DEFAULT_N_SAMPLE,
        **kwargs,
    ) -> SourceSummary:
        """
        Read the CSV / TSV file at *path* and return a SourceSummary.

        Args:
            path:     Path to the delimited text file.
            n_sample: Number of sample rows in the summary. Default: 5.

        Returns:
            SourceSummary (STRUCTURED).  On failure: summary with error set.
        """
        path = Path(path)
        try:
            delimiter = find_delimiter(str(path))
            df: pd.DataFrame = pd.read_csv(path, sep=delimiter)

            metadata = {"delimiter": repr(delimiter)}
            summary = _dataframe_to_summary(
                df, path, n_sample=n_sample, metadata=metadata
            )
            logger.debug("CSVKnowledgeAdapter: %s", summary.short_repr())
            return summary

        except Exception as exc:
            logger.warning("CSVKnowledgeAdapter failed on '%s': %s", path, exc)
            return SourceSummary(
                source_path=str(path),
                modality=SourceModality.STRUCTURED,
                error=str(exc),
            )
