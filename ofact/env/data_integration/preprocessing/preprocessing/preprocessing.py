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

Preprocessing Module
====================

This module provides the `EventLogPreprocessing` class, which is responsible
for cleaning and transforming a standardized event log DataFrame into a
fully preprocessed format ready for further analysis or simulation.

The preprocessing pipeline includes:
  - Removing nearly empty rows.
  - Replacing or deleting cell values based on mapper configuration.
  - Dropping rows with missing values in mandatory columns.
  - Applying column-level filters.
  - Handling and casting entry types.
  - Merging columns that map to the same state model attribute.
  - Extracting one typed feature from free text (for columns whose
    special_handling contains EXTRACT_VALUE).
  - Grouping similar values to a canonical representative (for columns
    whose special_handling contains GROUP_VALUES or GROUP_VALUES_EMBEDDING).

Dependencies:
    - numpy: Used for NaN handling during value replacement.
    - pandas: Core data structure for event log processing.
    - DataEntryMapping: Defines transformation rules for individual columns.
    - ValueGrouper: Groups lexical near-duplicates (GROUP_VALUES step).
    - ValueExtractor: Extracts one feature from free text (EXTRACT_VALUE step).

Typical usage:
    mappers = [DataEntryMapping(...), ...]
    preprocessor = EventLogPreprocessing(data_entry_mappers=mappers)
    cleaned_log = preprocessor.preprocess(event_log_df)
"""

# This file was developed with AI assistance.

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ofact.env.data_integration.preprocessing.data_entry_mapping import DataEntryMapping
from ofact.env.data_integration.preprocessing.preprocessing.value_extraction import (
    ValueExtractionConfig,
    ValueExtractor,
)
from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
    ValueGrouper,
    ValueGroupingConfig,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
)

if TYPE_CHECKING:
    from pathlib import Path

    from ofact.env.data_integration.interim_results import (
        InterimResultWriter,
    )
    from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
        EmbeddingValueGrouper,
    )

# Similarity thresholds for the GROUP_VALUES_EMBEDDING review sweep.
_GROUPING_SWEEP_THRESHOLDS: tuple[float, ...] = (
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
)


class EventLogPreprocessing:
    """
    Preprocesses a standardized event log DataFrame based on configured DataEntryMappers.

    Responsibilities:
      - Removing nearly empty rows.
      - Cleaning cell values (replacements) based on mapper configuration.
      - Dropping rows where mandatory fields are missing.
      - Applying column-level filters defined in the mappers.
      - Handling entry types and merging columns that map to the same
        reference/state model attribute.
      - Extracting one typed feature from free text in flagged columns
        (EXTRACT_VALUE via ValueExtractor).
      - Grouping similar values in flagged columns to a canonical
        representative (GROUP_VALUES via difflib, GROUP_VALUES_EMBEDDING
        via embeddings).
    """

    def __init__(self, data_entry_mappers: list[DataEntryMapping]) -> None:
        """
        Initializes the EventLogPreprocessing with a list of DataEntryMappers.

        Each mapper defines how a single column in the event log should be
        processed (renaming, filtering, merging, replacing values, etc.).

        Args:
            data_entry_mappers (list[DataEntryMapping]):
                List of DataEntryMapping objects that describe the
                transformation rules for each column.
        """
        self.data_entry_mappers = data_entry_mappers

    def preprocess(
        self,
        event_log: pd.DataFrame,
        preprocessed_table_path: str = "../../data/preprocessed_table.csv",
        store: bool = False,
    ) -> pd.DataFrame:
        """
        Executes the full preprocessing pipeline on the given event log DataFrame.

        Steps:
          1. Remove rows that are almost entirely empty (at least 1 non-NaN value required).
          2. Clean cell values based on replacement rules defined in each mapper.
          3. Drop rows where mandatory columns contain NaN values.
          4. Apply column-level filters defined in the mappers.
          5. Handle entry types per mapper (e.g. type casting, formatting).
          6. Merge columns that share the same reference, state model class,
             and state model attribute, keeping the first non-NaN value per row.
          7. Extract one feature from free text (EXTRACT_VALUE columns).
          8. Group similar values to a canonical representative
             (GROUP_VALUES / GROUP_VALUES_EMBEDDING columns).

        Args:
            event_log (pd.DataFrame):
                The standardized event log DataFrame to preprocess.
            preprocessed_table_path (str, optional):
                File path for saving the preprocessed DataFrame as CSV.
                Default: "../../data/preprocessed_table.csv".
            store (bool, optional):
                If True, the result is saved as a CSV file.
                Default: False.

        Returns:
            pd.DataFrame: The fully preprocessed event log DataFrame.
        """

        # Step 1: Remove rows that are almost entirely empty (min. 1 non-NaN value required)
        event_log.dropna(thresh=1, axis=0, inplace=True)

        # Step 2: Replace or delete cell values as defined in each mapper
        event_log = self._clean_dataframe(event_log)

        # Collects mappers that require column merging, grouped by
        # (reference_identification, state_model_class, state_model_attribute)
        merge_entries = {}

        for data_entry_mapper in self.data_entry_mappers:
            intern_name = data_entry_mapper.get_new_column_name()

            # Step 3: Drop rows where a mandatory column is NaN
            if data_entry_mapper.mandatory:
                event_log = event_log.loc[~event_log[intern_name].isna()]

            # Step 4: Apply column-level filter if configured in the mapper
            if data_entry_mapper.filter_required():
                event_log = data_entry_mapper.execute_filter(event_log)

            # Step 5: Handle the entry type/ handling (e.g. type casting, formatting)
            # Returns whether this column should be merged with related columns
            event_log, merge = data_entry_mapper.handle_entry_type(event_log)

            if merge:
                # Group mappers by their shared target identity for later merging
                merge_entries.setdefault(
                    (
                        data_entry_mapper.reference_identification,
                        data_entry_mapper.state_model_class,
                        data_entry_mapper.state_model_attribute,
                    ),
                    [],
                ).append(data_entry_mapper)

        # Step 6: Merge columns that share the same target identity
        if merge_entries:
            for (_, _, _), entries_mappers in merge_entries.items():
                if len(entries_mappers) > 1:
                    # Collect all column names belonging to this merge group
                    columns_concerned = [
                        entry_mapper.get_new_column_name()
                        for entry_mapper in entries_mappers
                    ]

                    # Keep the first column; merge all others into it
                    first_column, other_columns = (
                        columns_concerned[0],
                        columns_concerned[1:],
                    )

                    for column_concerned in other_columns:
                        # Fill NaN values in the first column with values from the current column
                        event_log[first_column] = event_log[first_column].combine_first(
                            event_log[column_concerned]
                        )

                    # Remove the now-redundant columns
                    event_log.drop(columns=other_columns, inplace=True)

        # Step 7: Extract one feature from free text — before grouping, while
        # the text is still complete
        event_log = self._apply_value_extraction(event_log)

        # Step 8: Group similar values to a canonical representative
        event_log = self._apply_value_grouping(event_log)

        # Optionally persist the preprocessed DataFrame as CSV
        if store:
            event_log.to_csv(preprocessed_table_path)

        return event_log

    def _clean_dataframe(self, raw_data_df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans the DataFrame by replacing cell values as defined in each mapper.

        For each mapper, if a replacement pair (old_value, new_value) is configured
        and both values differ, all occurrences of old_value in the respective column
        are replaced with new_value. If old_value is None, it is treated as NaN.

        Args:
            raw_data_df (pd.DataFrame):
                The DataFrame to clean.

        Returns:
            pd.DataFrame: The cleaned DataFrame with replaced values.
        """

        for data_entry_mapper in self.data_entry_mappers:
            old_value, new_value = data_entry_mapper.replacing

            # Skip if no actual replacement is needed
            if old_value == new_value:
                continue

            # Treat Python None as NumPy NaN for DataFrame compatibility
            if old_value is None:
                old_value = np.nan

            column = data_entry_mapper.get_new_column_name()
            raw_data_df[column] = raw_data_df[column].replace(old_value, new_value)

        return raw_data_df

    def _apply_value_extraction(self, event_log: pd.DataFrame) -> pd.DataFrame:
        """Extract one typed feature from free text in flagged columns.

        Every mapper carrying ``EXTRACT_VALUE`` gets a
        :class:`ValueExtractionConfig` built from the token parameters; the
        feature name defaults to the mapper's column name. The mapper's own
        column is rewritten in place to the extracted value: cells without a
        match become the configured ``default`` (NaN unless set), NaN cells
        stay NaN. Several features of one free-text column are several
        mappers, each with its own column, so they do not interfere.

        A mapper that carries both ``EXTRACT_VALUE`` and a grouping token is
        extracted first and grouped afterwards (step 8).

        Args:
            event_log (pd.DataFrame): The preprocessed event log.

        Returns:
            pd.DataFrame: The event log with flagged columns extracted.

        Raises:
            ValueError: If a token's parameters are invalid (no ``pattern``,
                unknown keys, invalid regex, ...); the message names the column.
        """
        for mapper in self.data_entry_mappers:
            if not mapper.is_value_extraction():
                continue
            column = mapper.get_new_column_name()
            if column not in event_log.columns:
                continue
            parameters = {"name": column, **mapper.get_value_extraction_parameters()}
            try:
                config = ValueExtractionConfig(**parameters)
            except TypeError as exc:
                raise ValueError(
                    f"Column {column!r}: invalid EXTRACT_VALUE parameters"
                    f" {sorted(parameters)}: {exc}"
                ) from exc
            except ValueError as exc:
                raise ValueError(
                    f"Column {column!r}: invalid EXTRACT_VALUE parameters: {exc}"
                ) from exc
            non_null = event_log[column].dropna()
            if non_null.empty:
                continue
            mapping = ValueExtractor(config).extract(non_null.astype(str).tolist())
            event_log[column] = (
                event_log[column]
                .map(lambda v: mapping.get(str(v), config.default), na_action="ignore")
                .astype("object")
            )
        return event_log

    def _apply_value_grouping(self, event_log: pd.DataFrame) -> pd.DataFrame:
        """Group similar values in flagged columns to canonical representatives.

        Two grouping tokens share this step (ADR 0014). ``GROUP_VALUES`` (bare
        or parameterized) groups a column via the stdlib :class:`ValueGrouper`
        (lexical difflib similarity, no model, no ``[embeddings]`` extra); its
        :class:`ValueGroupingConfig` is built from the token parameters
        (``similarity_threshold``, ``custom_overrides`` — the frozen result
        of a taxonomy/LLM review run, ...), defaults for missing keys. ``GROUP_VALUES_EMBEDDING`` (bare or
        parameterized) keeps the embedding path: the column's unique non-null
        values are grouped by :class:`EmbeddingValueGrouper`, and each flagged
        column gets its own :class:`EmbeddingValueGroupingConfig` built from
        the token parameters, falling back to module defaults for missing
        keys (ADR 0014 Decision 3). Grouper instances are cached per run
        keyed by ``model_name``, so several grouped columns never reload the
        same model (ADR 0014 Decision 5). On both paths the column is
        rewritten to the canonical representative of each value and NaN cells
        are preserved.

        A mapper carrying both tokens on one column fails loudly before any
        grouping runs.

        The embedding classes are imported lazily: only when at least one
        embedding-flagged column is present, so the ``[embeddings]`` extra is
        not needed otherwise.

        Args:
            event_log (pd.DataFrame): The preprocessed event log.

        Returns:
            pd.DataFrame: The event log with flagged columns canonicalized.
        """
        lexical_mappers = [m for m in self.data_entry_mappers if m.is_value_grouping()]
        semantic_mappers = [
            m for m in self.data_entry_mappers if m.is_value_grouping_embedding()
        ]
        conflicting = [
            m.get_new_column_name()
            for m in self.data_entry_mappers
            if m.is_value_grouping() and m.is_value_grouping_embedding()
        ]
        if conflicting:
            raise ValueError(
                f"Column(s) {conflicting} carry both GROUP_VALUES and "
                "GROUP_VALUES_EMBEDDING in special_handling; choose exactly "
                "one grouping token per column."
            )
        if not lexical_mappers and not semantic_mappers:
            return event_log

        if lexical_mappers:
            # Bare tokens share one default instance (group() is stateless);
            # a parameterized token gets its own config.
            default_grouper = ValueGrouper()
            for mapper in lexical_mappers:
                column = mapper.get_new_column_name()
                if column not in event_log.columns:
                    continue
                non_null = event_log[column].dropna()
                if non_null.empty:
                    continue
                parameters = mapper.get_value_grouping_parameters(
                    EventLogSpecialHandling.GROUP_VALUES.string
                )
                if parameters:
                    try:
                        grouper = ValueGrouper(ValueGroupingConfig(**parameters))
                    except TypeError as exc:
                        raise ValueError(
                            f"Column {column!r}: invalid GROUP_VALUES parameters"
                            f" {sorted(parameters)}: {exc}"
                        ) from exc
                else:
                    grouper = default_grouper
                self._group_column(event_log, column, non_null, grouper)

        if not semantic_mappers:
            return event_log

        from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
            EmbeddingValueGroupingConfig,
            EmbeddingValueGrouper,
        )

        groupers: dict[str, EmbeddingValueGrouper] = {}
        for mapper in semantic_mappers:
            column = mapper.get_new_column_name()
            if column not in event_log.columns:
                continue
            non_null = event_log[column].dropna()
            if non_null.empty:
                continue
            config = EmbeddingValueGroupingConfig(
                **mapper.get_value_grouping_parameters(
                    EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string
                )
            )
            grouper = groupers.get(config.model_name)
            if grouper is None:
                grouper = EmbeddingValueGrouper(config)
                groupers[config.model_name] = grouper
            else:
                grouper.config = config
            self._group_column(event_log, column, non_null, grouper)
        return event_log

    @staticmethod
    def _group_column(
        event_log: pd.DataFrame,
        column: str,
        non_null_values: pd.Series,
        grouper: ValueGrouper | EmbeddingValueGrouper,
    ) -> None:
        """Group a column's non-null values and rewrite the column in place.

        The values are grouped by the given grouper and the column is
        rewritten to the canonical representative of each value. NaN and
        non-string cells are preserved.

        Args:
            event_log: The event log whose column is rewritten in place.
            column: Name of the column to rewrite.
            non_null_values: The column's non-null cells to group.
            grouper: Grouper providing the variant-to-canonical mapping.
        """
        mapping = grouper.group(non_null_values.astype(str).tolist())
        event_log[column] = event_log[column].map(
            lambda v: mapping.get(v, v) if isinstance(v, str) else v
        )

    def export_grouping_analysis(
        self,
        event_log: pd.DataFrame,
        interim_writer: InterimResultWriter,
        thresholds: tuple[float, ...] | list[float] | None = None,
    ) -> Path | None:
        """Export the GROUP_VALUES_EMBEDDING analysis tables for human review.

        For every flagged column the value frequency list and a threshold sweep
        are computed and written through the given :class:`InterimResultWriter`
        in a single workbook (``GROUPING_ANALYSIS`` stage, xlsx format): sheet
        ``"{column}__frequency"`` holds ``(value, count, share)`` rows,
        ``"{column}__sweep"`` holds one row per similarity threshold with the
        sweep metrics (ADR 0014 Decision 7).

        This method is the artifact-based review loop's export hook; it is
        never called by :meth:`preprocess`.

        Args:
            event_log (pd.DataFrame): The event log to analyse (pre-processing
                state, i.e. before grouping is applied).
            interim_writer (InterimResultWriter): The writer to export through.
            thresholds (optional): Similarity thresholds to sweep; defaults to
                ``_GROUPING_SWEEP_THRESHOLDS``.

        Returns:
            Path | None: The workbook path, or ``None`` when nothing was
            written (writer disabled or no analysis tables).
        """
        flagged = [
            m for m in self.data_entry_mappers if m.is_value_grouping_embedding()
        ]
        if not flagged:
            return None
        if not interim_writer.enabled:
            return None

        from ofact.env.data_integration.interim_results import InterimStage
        from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
            frequency_report,
            sweep_thresholds,
        )

        if thresholds is None:
            thresholds = _GROUPING_SWEEP_THRESHOLDS

        tables: dict[str, pd.DataFrame] = {}
        for mapper in flagged:
            column = mapper.get_new_column_name()
            if column not in event_log.columns:
                continue
            values = event_log[column].dropna().astype(str).tolist()
            if not values:
                continue

            frequency_rows = frequency_report(values)
            tables[f"{column}__frequency"] = pd.DataFrame(
                frequency_rows, columns=["value", "count", "share"]
            )

            parameters = {
                key: value
                for key, value in mapper.get_value_grouping_parameters().items()
                if key != "similarity_threshold"
            }
            sweep = sweep_thresholds(values, list(thresholds), **parameters)
            tables[f"{column}__sweep"] = pd.DataFrame(
                [
                    {"similarity_threshold": threshold, **metrics}
                    for threshold, metrics in sweep.items()
                ]
            )

        if not tables:
            return None
        return interim_writer.write_many(InterimStage.GROUPING_ANALYSIS, tables)
