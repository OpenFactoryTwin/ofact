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

Raw Data Preprocessor Module
=============================

Provides source-specific preprocessing applied **after** data ingestion (Adapter)
and **before** standardization. Each data source category has its own implementation
of the abstract base class ``RawDataPreprocessor``.

Responsibilities per implementation:
  - Apply column-level transformations (e.g. forward-fill, timedelta offsets).
  - Normalize column names.
  - Filter rows based on datetime range and mandatory column groups.

Classes:
    RawDataPreprocessor:            Abstract base class defining the preprocessing interface.
    SpreadsheetRawDataPreprocessor: Implementation for spreadsheet sources (XLSX, CSV).
    DatabaseRawDataPreprocessor:    Implementation for database sources (MSSQL) — pass-through.
    RawDataPreprocessorMapper:      Registry mapping source types to preprocessor classes.
"""

from abc import ABC, abstractmethod
import pandas as pd
from copy import deepcopy
import logging

from ofact.env.data_integration.preprocessing.adapter.table import (
    DataAdapter,
    XLSXAdapter,
    CSVAdapter,
    MSSQLAdapter,
)
from ofact.env.data_integration.preprocessing.data_entry_mapping import DataEntryMapping
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
)

logger = logging.getLogger(__name__)


def _get_partial_dataframe(
    df: pd.DataFrame,
    start_datetime,
    end_datetime,
    column: str,
    allowed_rows_settings: dict,
) -> list:
    """
    Filters the DataFrame to rows whose datetime values in `column` fall
    within the given [start_datetime, end_datetime] range.

    Rows where the datetime column is NaN are included if the column is
    not part of any mandatory group in `allowed_rows_settings`, allowing
    planned (non-timestamped) entries to be retained.

    Args:
        df (pd.DataFrame):
            The DataFrame to filter.
        start_datetime:
            Lower bound of the datetime range (inclusive). May be None.
        end_datetime:
            Upper bound of the datetime range (inclusive). May be None.
        column (str):
            Name of the datetime column to filter on.
        allowed_rows_settings (dict):
            Maps group identifiers to lists of column names.
            At least one column per group must be non-NaN for a row to qualify.
            If empty, NaN rows in `column` are unconditionally included.

    Returns:
        list: List of index labels of rows that pass the datetime filter.
    """
    df_partial = deepcopy(df)

    if allowed_rows_settings:
        mandatory_mask = True
        for combi, mandatory_column_groups in allowed_rows_settings.items():
            if column in mandatory_column_groups:
                for mandatory_column in mandatory_column_groups:
                    # All columns in the group must be non-NaN (self-comparison trick)
                    mandatory_mask &= (
                        df_partial[mandatory_column] == df_partial[mandatory_column]
                    )

        if isinstance(mandatory_mask, bool):
            # Column is not part of any mandatory group → NaN rows are acceptable
            none_values_accepted_mask = df_partial[column] != df_partial[column]
        else:
            none_values_accepted_mask = False
    else:
        # No mandatory settings → NaN rows are always included
        mandatory_mask = False
        none_values_accepted_mask = df_partial[column] != df_partial[column]

    # Parse the column to datetime, coercing unparseable values to NaT
    datetime_series = pd.to_datetime(
        df_partial[column], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce"
    )

    # Apply datetime range filtering based on available bounds
    if start_datetime and end_datetime:
        start_end_datetime_mask = (
            (start_datetime <= datetime_series) & (datetime_series <= end_datetime)
        ) & mandatory_mask | none_values_accepted_mask
        df_partial = df_partial.loc[start_end_datetime_mask]

    elif start_datetime:
        # Only lower bound provided; NaN rows retained to include planned entries
        start_datetime_mask = (
            start_datetime <= datetime_series
        ) & mandatory_mask | none_values_accepted_mask
        df_partial = df_partial.loc[start_datetime_mask]

    elif end_datetime:
        end_datetime_mask = (
            datetime_series <= end_datetime
        ) & mandatory_mask | none_values_accepted_mask
        df_partial = df_partial.loc[end_datetime_mask]

    return list(df_partial.index)


class RawDataPreprocessor(ABC):
    """
    Abstract base class for source-specific raw data preprocessing.

    Defines the preprocessing pipeline executed after data ingestion and
    before standardization. Each data source category provides its own
    implementation of the abstract methods.

    The default ``preprocess`` method orchestrates the following steps:
      1. Apply source-specific column transformations.
      2. Normalize column names.
      3. Filter rows based on datetime range and mandatory column groups.

    Attributes:
        data_entry_mappings (list[DataEntryMapping]):
            Column-level rules used to drive transformations and filtering.
    """

    def __init__(self, data_entry_mappings: list[DataEntryMapping]) -> None:
        """
        Initializes the preprocessor with the given column mappings.

        Args:
            data_entry_mappings (list[DataEntryMapping]):
                Mapping objects defining column-level transformation
                and filtering rules.
        """
        self.data_entry_mappings = data_entry_mappings

    def preprocess(
        self, raw_df: pd.DataFrame, start_datetime=None, end_datetime=None
    ) -> pd.DataFrame:
        """
        Executes the full source-specific preprocessing pipeline.

        Steps:
          1. Apply column transformations (e.g. ffill, timedelta offsets).
          2. Normalize column names (e.g. remove newline characters).
          3. Filter rows to the given datetime range.

        Args:
            raw_df (pd.DataFrame):
                The raw DataFrame as returned by the adapter.
            start_datetime (optional):
                Lower bound of the datetime range for row filtering.
            end_datetime (optional):
                Upper bound of the datetime range for row filtering.

        Returns:
            pd.DataFrame: The preprocessed DataFrame, ready for standardization.
        """
        df = self._apply_column_transformations(raw_df)
        df = self._normalize_column_names(df)
        df = self._filter_rows(df, start_datetime, end_datetime)
        return df

    @abstractmethod
    def _apply_column_transformations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies source-specific column-level transformations.

        Examples: forward-filling NaN values, shifting datetime columns
        by a timedelta offset.

        Args:
            df (pd.DataFrame): The raw DataFrame.

        Returns:
            pd.DataFrame: DataFrame with transformed columns.
        """
        pass

    def _normalize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalizes column names (default: no-op).

        Override in subclasses where column names require cleaning
        (e.g. replacing newline characters with spaces in spreadsheet files).

        Args:
            df (pd.DataFrame): DataFrame with original column names.

        Returns:
            pd.DataFrame: DataFrame with normalized column names.
        """
        return df

    @abstractmethod
    def _filter_rows(
        self, df: pd.DataFrame, start_datetime, end_datetime
    ) -> pd.DataFrame:
        """
        Filters rows based on the datetime range and mandatory column groups.

        Args:
            df (pd.DataFrame): The transformed DataFrame.
            start_datetime: Lower bound of the datetime range. May be None.
            end_datetime:   Upper bound of the datetime range. May be None.

        Returns:
            pd.DataFrame: Filtered DataFrame.
        """
        pass


class SpreadsheetRawDataPreprocessor(RawDataPreprocessor):
    """
    Raw data preprocessor for spreadsheet-based sources (XLSX, CSV).

    Handles:
      - Forward-filling and timedelta offsets on configured columns.
      - Replacing newline characters in column names with spaces.
      - Filtering rows to a datetime range based on time-filter columns
        and mandatory column group settings.
    """

    def _apply_column_transformations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies ffill and timedelta offset transformations as configured
        in each DataEntryMapping's ``special_handling`` field.

        Args:
            df (pd.DataFrame): The raw spreadsheet DataFrame.

        Returns:
            pd.DataFrame: DataFrame with applied column transformations.
        """
        for mapping in self.data_entry_mappings:
            if mapping.special_handling is None:
                continue

            for method in mapping.special_handling:
                external_name = mapping.external_name

                # Fuzzy column name matching: handle columns containing newlines or spaces
                try:
                    df[external_name]
                except KeyError:
                    substrings = external_name.split(" ")
                    for col in df.columns:
                        if all(sub in col for sub in substrings):
                            print(
                                f"Column '{external_name}' not found — replaced by '{col}'"
                            )
                            external_name = col
                            break

                if method == EventLogSpecialHandling.FFILL.string:
                    # Forward-fill: propagate last valid value to subsequent NaN cells
                    df[external_name] = df[external_name].ffill()
                elif EventLogSpecialHandling.TIMEDELTA.string in method:
                    # Shift datetime column by a timedelta offset (+ or -)
                    if method[0] == "+":
                        df[external_name] = df[external_name] + eval(method[1:])
                    elif method[0] == "-":
                        df[external_name] = df[external_name] - eval(method[1:])

        return df

    def _normalize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Replaces newline characters in column names with spaces.

        Args:
            df (pd.DataFrame): DataFrame with raw column names.

        Returns:
            pd.DataFrame: DataFrame with normalized column names.
        """
        df.columns = df.columns.str.replace("\n", " ")
        return df

    def _filter_rows(
        self, df: pd.DataFrame, start_datetime, end_datetime
    ) -> pd.DataFrame:

        allowed_rows_settings = {}
        time_filters = {}

        for mapping in self.data_entry_mappings:
            if mapping.mandatory is not None:
                allowed_rows_settings.setdefault(mapping.mandatory, []).append(
                    mapping.external_name
                )
            if mapping.time_filter is not None:
                time_filters.setdefault(mapping.time_filter, []).append(
                    mapping.external_name
                )

        if not allowed_rows_settings and not time_filters:
            return df

        df_indexes = []
        for _, time_filter_columns in time_filters.items():
            for column in time_filter_columns:
                if column not in df.columns:
                    logger.warning(
                        "Time-filter column '%s' not found in DataFrame. "
                        "Available columns: %s — skipping.",
                        column,
                        list(df.columns),
                    )
                    continue
                df_indexes += _get_partial_dataframe(
                    df, start_datetime, end_datetime, column, allowed_rows_settings
                )

        if allowed_rows_settings and time_filters:
            for _, mandatory_columns in time_filters.items():
                existing = [c for c in mandatory_columns if c in df.columns]
                missing = [c for c in mandatory_columns if c not in df.columns]
                if missing:
                    logger.warning(
                        "Mandatory columns %s not found in DataFrame — ignored.",
                        missing,
                    )
                if existing:
                    possible_indexes = list(df[existing].dropna(thresh=1).index)
                    df_indexes = list(
                        set(df_indexes).intersection(set(possible_indexes))
                    )

        elif allowed_rows_settings:
            for _, mandatory_columns in allowed_rows_settings.items():
                existing = [c for c in mandatory_columns if c in df.columns]
                missing = [c for c in mandatory_columns if c not in df.columns]
                if missing:
                    logger.warning(
                        "Mandatory columns %s not found in DataFrame — ignored.",
                        missing,
                    )
                if existing:
                    df_indexes += list(df.loc[df[existing].notna().any(axis=1)].index)

        return df.loc[list(set(df_indexes))] if df_indexes else df


class DatabaseRawDataPreprocessor(RawDataPreprocessor):
    """
    Raw data preprocessor for database sources (e.g. MSSQL).

    Acts as a pass-through: no preprocessing is required since
    filtering and transformations are handled server-side
    (e.g. via stored procedures).
    """

    def _apply_column_transformations(self, df: pd.DataFrame) -> pd.DataFrame:
        """No transformations required; handled server-side."""
        return df

    def _filter_rows(
        self, df: pd.DataFrame, start_datetime, end_datetime
    ) -> pd.DataFrame:
        """No filtering required; datetime range is passed directly to the database query."""
        return df


class AdapterToRawPreprocessorMapper:
    """
    Maps adapter classes directly to their corresponding
    ``RawDataPreprocessor`` implementation.
    """

    _registry: dict = {
        XLSXAdapter: SpreadsheetRawDataPreprocessor,
        CSVAdapter: SpreadsheetRawDataPreprocessor,
        MSSQLAdapter: DatabaseRawDataPreprocessor,
    }

    @classmethod
    def get_preprocessor(cls, adapter: DataAdapter) -> RawDataPreprocessor:
        """
        Returns the preprocessor class for the given adapter instance.

        Args:
            adapter (DataAdapter): The instantiated adapter for a source.

        Returns:
            RawDataPreprocessor: The matching preprocessor.

        Raises:
            KeyError: If no preprocessor is registered for the adapter type.
        """
        return cls._registry[type(adapter)](
            data_entry_mappings=adapter.data_entry_mappings
        )
