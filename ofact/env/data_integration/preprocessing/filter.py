"""
Filter operations
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, FrozenSet

import pandas as pd

if TYPE_CHECKING:
    pass


class FilterOptions(Enum):
    DATE_RANGE = "Date Range"
    REGEX = "Regex"
    CONTAINS = "Contains"
    EXACT_MATCH = "Exact Match"
    GREATER_THAN = "Greater Than"
    LESS_THAN = "Less Than"
    IN_LIST = "In List"
    NOT_IN_LIST = "Not In List"
    START_WITH = "Start With"
    ENDS_WITH = "Ends With"

    @classmethod
    def from_string(cls, string: str):
        return FilterOptions[string]


class Filter:
    def __init__(self, settings: dict):
        """
        Filter the data frame columns based on the settings for each column
        Parameters
        ----------
        column_names (list[str]): List of column names associated to the dataframe to be filtered.
        settings (dict): Settings how to filter each column set (one set is seen as AND operation)  # ToDo
        """
        self.settings: dict[FrozenSet[str], tuple[FilterOptions, list]] = settings
        self.entry_mapping = None

    def add_entry_mapping(self, entry_mapping):
        self.entry_mapping = entry_mapping

    def filter(self, df: pd.DataFrame()):
        """
        Filter the data frame based on the settings.

        Parameters
        ----------
        df (pd.DataFrame()): Dataframe to be filtered
        """
        for origin_column_names, (filter_option, parameters) in self.settings.items():
            column_names = self.get_column_names(origin_column_names)
            filter_condition = None  # pd.Series([False] * len(df))
            for idx, column in enumerate(column_names):
                if column not in df.columns:
                    raise Exception(f"Column {column} not found in dataframe")

                match filter_option:
                    case FilterOptions.DATE_RANGE:
                        single_filter_condition = self._get_filter_condition_date_range(
                            df, column, parameters
                        )
                    case FilterOptions.REGEX:
                        single_filter_condition = self._get_filter_condition_regex(
                            df, column, parameters
                        )
                    case FilterOptions.CONTAINS:
                        single_filter_condition = self._get_filter_condition_contains(
                            df, column, parameters
                        )
                    case FilterOptions.EXACT_MATCH:
                        single_filter_condition = (
                            self._get_filter_condition_exact_match(
                                df, column, parameters
                            )
                        )
                    case FilterOptions.GREATER_THAN:
                        single_filter_condition = (
                            self._get_filter_condition_greater_than(
                                df, column, parameters
                            )
                        )
                    case FilterOptions.LESS_THAN:
                        single_filter_condition = self._get_filter_condition_less_than(
                            df, column, parameters
                        )
                    case FilterOptions.IN_LIST:
                        single_filter_condition = self._get_filter_condition_in_list(
                            df, column, parameters
                        )
                    case FilterOptions.NOT_IN_LIST:
                        single_filter_condition = (
                            self._get_filter_condition_not_in_list(
                                df, column, parameters
                            )
                        )
                    case FilterOptions.START_WITH:
                        single_filter_condition = self._get_filter_condition_start_with(
                            df, column, parameters
                        )
                    case FilterOptions.ENDS_WITH:
                        single_filter_condition = self._get_filter_condition_ends_with(
                            df, column, parameters
                        )
                    case _:
                        raise ValueError(f"Invalid filter option: {filter_option}")

                if idx == 0:
                    filter_condition = single_filter_condition
                else:
                    filter_condition |= single_filter_condition

            df = df.loc[filter_condition]

        return df

    def get_column_names(self, column_names):
        # ToDo: if more than one is required
        return [
            self.entry_mapping.get_new_column_name()
            for origin_column_name in list(column_names)
        ]

    def _get_filter_condition_date_range(
        self, df: pd.DataFrame(), column_name: str, parameters: list[object]
    ):
        """Date Range Filter"""
        filter_condition = (df[column_name] >= parameters[0]) & (
            df[column_name] <= parameters[1]
        )
        return filter_condition

    def _get_filter_condition_regex(
        self, df: pd.DataFrame(), column_name: str, parameters: list[object]
    ):
        """Regex Filter"""
        filter_condition = df[column_name].str.contains(
            parameters[0], regex=True, na=False
        )
        return filter_condition

    def _get_filter_condition_contains(
        self, df: pd.DataFrame(), column_name: str, parameters: list[object]
    ):
        """Contains Filter"""
        filter_condition = df[column_name].str.contains(parameters[0], na=False)
        return filter_condition

    def _get_filter_condition_exact_match(
        self, df: pd.DataFrame(), column_name: str, parameters: list[object]
    ):
        """Exact Match Filter"""
        filter_condition = df[column_name] == parameters[0]
        return filter_condition

    def _get_filter_condition_greater_than(
        self, df: pd.DataFrame(), column_name: str, parameters: list[object]
    ):
        """Greater Than Filter"""
        filter_condition = df[column_name] > parameters[0]
        return filter_condition

    def _get_filter_condition_less_than(
        self, df: pd.DataFrame(), column_name: str, parameters: list[object]
    ):
        """Less Than Filter"""
        filter_condition = df[column_name] < parameters[0]
        return filter_condition

    def _get_filter_condition_in_list(
        self, df: pd.DataFrame(), column_name: str, parameters: list[object]
    ):
        """In List"""
        filter_condition = df[column_name].isin(parameters)

        return filter_condition

    def _get_filter_condition_not_in_list(
        self, df: pd.DataFrame(), column_name: str, parameters: list[object]
    ):
        """Not In List"""
        filter_condition = ~df[column_name].isin(parameters)

        return filter_condition

    def _get_filter_condition_start_with(
        self, df: pd.DataFrame(), column_name: str, parameters: list[object]
    ):
        """Starts With Filter"""
        filter_condition = df[column_name].str.startswith(parameters[0])
        return filter_condition

    def _get_filter_condition_ends_with(
        self, df: pd.DataFrame(), column_name: str, parameters: list[object]
    ):
        """Ends With Filter"""
        filter_condition = df[column_name].str.endswith(parameters[0])
        return filter_condition
