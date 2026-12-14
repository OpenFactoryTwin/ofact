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

Standardize the event log in the OFacT standard, to enable the use of standard algorithms and processing steps.
"""
# This file was developed with AI assistance.

import numpy as np
import pandas as pd

from ofact.env.data_integration.preprocessing.data_entry_mapping import DataEntryMapping
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogProcessExecutionAttributes,
)


def spec_columns_missing_in_source(
    data_entry_mappers: list[DataEntryMapping], source_columns
) -> tuple[list[str], list[str]]:
    """Columns of the pipeline spec that the source data do not contain (ADR 0059).

    Args:
        data_entry_mappers: The column mappers of one source.
        source_columns: The columns of the source data.

    Returns:
        The mapped column names missing in the source (only those without a
        static value) and the source columns no mapper uses, both sorted.
    """
    source_columns = [str(column) for column in source_columns]
    external_names = set()
    missing = set()
    for mapper in data_entry_mappers:
        name = mapper.get_extern_name()
        if not isinstance(name, str) or not name:
            continue
        external_names.add(name)
        value = mapper.get_value()
        has_static_value = value is not None and value == value  # NaN != NaN
        if name not in source_columns and not has_static_value:
            missing.add(name)
    unmapped = [column for column in source_columns if column not in external_names]
    return sorted(missing), sorted(unmapped)


def _merge_columns(event_log, intern_name_mapper: dict):
    """
    Find columns with more than one entry
    """

    # Dictionary to group by the prefix
    entries_to_combine = [
        data_entry_mapper
        for intern_name, data_entry_mapper in intern_name_mapper.items()
        if data_entry_mapper.combination_part is not None
    ]
    combinations = {}
    for entry_to_combine in entries_to_combine:
        if entry_to_combine.get_state_model_class_attribute() is None:
            continue

        combinations.setdefault(
            entry_to_combine.get_state_model_class_attribute(), []
        ).append(entry_to_combine)

    for combination_column, entries in combinations.items():
        combination_columns = [entry.get_new_column_name() for entry in entries]
        event_log_extract = _merge_column_set(event_log[combination_columns], entries)
        event_log[combination_columns[0]] = event_log_extract
        event_log = event_log.drop(columns=combination_columns[1:])

    return event_log


def _merge_column_set(event_log_extract, entries):
    # merging based on the last element of the column name

    if len(event_log_extract.columns) == 1:
        return event_log_extract

    event_log_extract = event_log_extract.copy()  # we mutate below (CoW-safe)

    ensure_wanted_combinations = {
        entry.get_new_column_name(): entry.combination_part[1] for entry in entries
    }
    all_columns = list(ensure_wanted_combinations.keys())
    for column_name, required in ensure_wanted_combinations.items():
        if required:
            event_log_extract.loc[
                event_log_extract[column_name] != event_log_extract[column_name],
                all_columns,
            ] = np.nan

    sorted_column_names_dict = {
        entry.combination_part[0]: entry.get_new_column_name() for entry in entries
    }
    sorted_column_names = [
        sorted_column_names_dict[key] for key in sorted(sorted_column_names_dict)
    ]
    new_column_name = sorted_column_names[0]

    related_elements = event_log_extract[sorted_column_names].dropna(
        thresh=len(sorted_column_names) - 1
    )
    if related_elements.empty:
        return pd.DataFrame(event_log_extract[new_column_name])

    aggregated_column = (
        event_log_extract.loc[related_elements.index, sorted_column_names]
        .apply(_as_join_str)
        .agg(" ".join, axis=1)
    )
    aggregated_column = aggregated_column.str.replace("nan ", "", regex=False)
    aggregated_column = aggregated_column.str.replace(" nan", "", regex=False)

    # Replace the column instead of .loc[:, col] — the latter writes in place and
    # raises LossySetitemError when a float64 column receives strings (pandas >= 2.1).
    event_log_extract[new_column_name] = event_log_extract[new_column_name].astype(
        object
    )
    event_log_extract.loc[related_elements.index, new_column_name] = aggregated_column

    return pd.DataFrame(event_log_extract[new_column_name])


def _as_join_str(series: pd.Series) -> pd.Series:
    """Stringify for concatenation: 1.0 -> "1", NaN -> "nan" (stripped later)."""
    if pd.api.types.is_float_dtype(series):
        return series.map(
            lambda value: (
                str(int(value))
                if pd.notna(value) and float(value).is_integer()
                else str(value)
            )
        )
    return series.astype(str)


def _handle_times(event_log):
    """
    1. Identify the format/type of the time entries
    2. Handle the time entries to get an uniform datetime output
    """
    time_columns = [
        EventLogProcessExecutionAttributes.EVENT_TIME_SINGLE.string,
        EventLogProcessExecutionAttributes.EVENT_TIME_TRACE.string,
        EventLogProcessExecutionAttributes.EXECUTION_START_TIME.string,
        EventLogProcessExecutionAttributes.EXECUTION_END_TIME.string,
    ]
    for time_column in time_columns:
        if time_column not in event_log.columns:
            continue

        available_times_mask = event_log[time_column] == event_log[time_column]
        time_series = event_log[time_column].loc[available_times_mask]
        if time_series.empty:
            continue  # no adaption possible or required

        try:
            time_series = pd.to_datetime(time_series)  # .dt.tz_localize(None)
        except:

            def convert_to_datetime(value):
                try:
                    return pd.to_datetime(value)
                except Exception:
                    return (
                        pd.NaT
                    )  # Rückgabe von NaT, falls die Konvertierung fehlschlägt

            # Konvertieren Sie die Spalte in eine datetime-Serie
            time_series = time_series.apply(convert_to_datetime)

        event_log.loc[available_times_mask, time_column] = time_series

    return event_log


def _check_event_time_available(event_log_columns):
    columns_available = [
        "_".join(column.split("_")[:-1])
        for column in event_log_columns
        if "time" in column
    ]

    if (
        EventLogProcessExecutionAttributes.EVENT_TIME_SINGLE.string
        not in columns_available
        and EventLogProcessExecutionAttributes.EVENT_TIME_TRACE.string
        not in columns_available
        and (
            (
                EventLogProcessExecutionAttributes.EXECUTION_START_TIME.string
                and EventLogProcessExecutionAttributes.EXECUTION_END_TIME.string
            )
            not in columns_available
        )
    ):
        print("Time column not found in event log {}.".format(event_log_columns))


class EventLogStandardization:
    def __init__(self, data_enty_mappers: list[DataEntryMapping]) -> None:
        """
        Take the event log form the system (shop floor, logistics system, ...)
        and convert them based on the column_header_mapper to the standard format.
        """
        self.data_enty_mappers = data_enty_mappers

    def standardize(
        self,
        event_log_df: pd.DataFrame,
        standardized_table_path: str = "../../data/standardized_table.csv",
        store: bool = False,
    ) -> tuple[pd.DataFrame, list]:
        """
        Standardizes an event log DataFrame based on the configured DataEntryMappers.

        The process includes:
          1. Renaming external column names to internal standardized names.
          2. Collecting static values for columns not present in the DataFrame.
          3. Merging columns (via _merge_columns).
          4. Validating and processing time information.

        Args:
            event_log_df (pd.DataFrame):
                Input DataFrame containing the raw event log.
            standardized_table_path (str, optional):
                File path for saving the standardized DataFrame as CSV.
                Default: "../../data/standardized_table.csv".
            store (bool, optional):
                If True, the result is saved as a CSV file.
                Default: False.

        Returns:
            tuple[pd.DataFrame, list]:
                - pd.DataFrame: The standardized event log DataFrame.
                - list: List of (intern_name, value) tuples for static refinements,
                        i.e. fields not present in the input DataFrame that are
                        assigned a fixed value.

        Raises:
            ValueError: If no time information is present in the DataFrame
                        (validated by _check_event_time_available).
        """

        adapted_event_log = pd.DataFrame()

        # Maps internal column names to their corresponding DataEntryMapper objects
        intern_name_mapper = {}

        # Collects static fields (intern_name, fixed value) for columns
        # that are not present in the input DataFrame
        static_refinements = []

        for data_entry_mapper in self.data_enty_mappers:
            intern_name = (
                data_entry_mapper.get_new_column_name()
            )  # Standardized internal name
            extern_name = (
                data_entry_mapper.get_extern_name()
            )  # Column name in the input DataFrame

            if extern_name in event_log_df:
                # Step 1: Map external column to its standardized internal name
                adapted_event_log[intern_name] = event_log_df[extern_name]
            else:
                # Step 2: Column missing in DataFrame → store as static refinement
                value = data_entry_mapper.get_value()
                static_refinements.append((intern_name, value))

            intern_name_mapper[intern_name] = data_entry_mapper

        # Step 3: Merge columns that do not contain lists
        merged_event_log = _merge_columns(adapted_event_log, intern_name_mapper)

        # Step 4: Ensure timestamp information is present (event log requirement)
        _check_event_time_available(merged_event_log.columns)
        time_event_log = _handle_times(merged_event_log)

        # Optionally persist the standardized DataFrame as CSV
        if store:
            time_event_log.to_csv(standardized_table_path)

        return time_event_log, static_refinements
