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

Data Adapter Module
===================

This module handles the retrieval of raw data from various external sources
(Excel, CSV, MSSQL) and transforms it into a standardized pandas DataFrame
suitable for integration into the digital twin.

Supported data sources:
    - XLSX: Microsoft Excel files (.xlsx)
    - CSV:  Comma-separated value files (.csv), with automatic delimiter detection
    - MSSQL: Microsoft SQL Server databases via stored procedures

The transformation pipeline is driven by ``DataEntryMapping`` objects, which
define column-level rules such as mandatory fields, time filters, forward-filling,
and timedelta offsets.

Classes:
    DataAdapter:    Abstract base class for all data source adapters.
    XLSXAdapter:    Adapter for reading and filtering Excel (.xlsx) files.
    CSVAdapter:     Adapter for reading and filtering CSV files.
    MSSQLAdapter:   Adapter for querying a Microsoft SQL Server database.
    AdapterMapper:  Registry mapping source type identifiers to adapter classes.

Functions:
    find_delimiter:          Automatically detects the delimiter of a CSV file.
    _get_partial_dataframe:  Filters a DataFrame to rows within a datetime range.

Dependencies:
    - numpy:   NaN handling.
    - pandas:  Core DataFrame operations.
    - pyodbc:  Optional; required for MSSQL connections.
    - dotenv:  Optional; required for loading credentials from a .env file.

@last update: 27.01.2023
"""

# Imports Part 1: Standard Imports
import logging
import os
import csv
from abc import abstractmethod
from ast import literal_eval
from datetime import timedelta
from copy import deepcopy
from enum import Enum
from typing import Optional

import numpy as np

# Imports Part 2: PIP Imports
import pandas as pd

# pyodbc is optional; only required for MSSQL connections
try:
    import pyodbc
except ModuleNotFoundError as e:
    pyodbc = None
    print(e)
except ImportError as e:
    pyodbc = None
    print(e)

# dotenv is optional; only required when credentials are stored in a .env file
try:
    from dotenv import load_dotenv

    load_dotenv()
except ModuleNotFoundError as e:
    load_dotenv = None
    print(e)

timedelta()  # ensure import


class DataAdapter:
    """
    Abstract base class for all data source adapters.

    Defines the shared interface and common initialization logic for
    retrieving raw data from an external source and returning it as
    a standardized pandas DataFrame.

    Subclasses must implement `_create_dataframe` to handle
    source-specific data retrieval and initial transformation.

    Attributes:
        external_source_path (str):
            Path or identifier for the external data source
            (e.g. file path, stored procedure name).
        data_entry_mappings (dict):
            Mapping objects that define column-level transformation rules.
        settings (Optional[dict]):
            Optional source-specific settings (e.g. sheet name, skip rows).
    """

    def __init__(
        self,
        external_source_path: str,
        data_entry_mappings: dict,
        settings: Optional[dict] = None,
    ):
        """
        Initializes the DataAdapter with the source path, mappings, and settings.

        Args:
            external_source_path (str):
                Path or identifier for the external data source.
            data_entry_mappings (dict):
                Column-level transformation rules as DataEntryMapping objects.
            settings (Optional[dict]):
                Optional adapter-specific settings. Default: None.
        """
        self.external_source_path = external_source_path
        self.data_entry_mappings: dict = data_entry_mappings
        self.settings = settings

    def get_data(self, start_datetime, end_datetime) -> pd.DataFrame:
        """
        Retrieves raw data from the external source and returns it as a DataFrame.

        Calls the subclass-specific `_create_dataframe` method to load and
        initially transform the data.

        Args:
            start_datetime: Start of the datetime range for filtering.
            end_datetime:   End of the datetime range for filtering.

        Returns:
            pd.DataFrame: The raw, partially standardized event log DataFrame.
        """
        raw_data_df = self._create_dataframe(start_datetime, end_datetime)
        return raw_data_df

    @abstractmethod
    def _create_dataframe(self, start_datetime, end_datetime) -> pd.DataFrame:
        """
        Pulls data from the external source and transforms it into a DataFrame.

        Must be implemented by each subclass to handle source-specific
        data retrieval (e.g. reading a file, executing a SQL query).

        Args:
            start_datetime: Start of the datetime range for filtering.
            end_datetime:   End of the datetime range for filtering.

        Returns:
            pd.DataFrame: The loaded and initially transformed DataFrame.
        """
        pass


class XLSXAdapter(DataAdapter):
    """
    Adapter for reading Microsoft Excel (.xlsx) files.

    Purely responsible for loading the file into a DataFrame.
    All column transformations and row filtering are handled
    by ``SpreadsheetRawDataPreprocessor``.
    """

    def __init__(
        self,
        external_source_path: str,
        data_entry_mappings,
        settings: Optional[dict] = None,
    ):
        """
        Args:
            external_source_path (str): Path to the .xlsx file.
            data_entry_mappings: Column-level transformation rules.
            settings (Optional[dict]):
                Supported keys:
                  - ``sheet_name`` (str): Sheet to read. Default: first sheet.
                  - ``skiprows``   (int): Number of header rows to skip. Default: None.
        """
        super().__init__(
            external_source_path=external_source_path,
            data_entry_mappings=data_entry_mappings,
            settings=settings,
        )

    def _create_dataframe(self, start_datetime, end_datetime) -> pd.DataFrame:
        """
        Reads the Excel file into a raw DataFrame.

        Args:
            start_datetime: Unused; filtering is handled by ``SpreadsheetRawDataPreprocessor``.
            end_datetime:   Unused; filtering is handled by ``SpreadsheetRawDataPreprocessor``.

        Returns:
            pd.DataFrame: Raw DataFrame as read from the Excel file.
        """
        sheet_name = self.settings.get("sheet_name", None)
        skip_rows = self.settings.get("skiprows", None)

        # NaN check: treat NaN sheet_name as None (use default first sheet)
        if sheet_name != sheet_name:
            sheet_name = None

        if sheet_name is None:
            return pd.read_excel(self.external_source_path, skiprows=skip_rows)
        else:
            return pd.read_excel(
                self.external_source_path, sheet_name=sheet_name, skiprows=skip_rows
            )


def find_delimiter(filename: str) -> str:
    """
    Automatically detects the delimiter of a CSV file by sniffing its content.

    Reads the first 5000 characters of the file and uses Python's built-in
    ``csv.Sniffer`` to infer the delimiter (e.g. ``,``, ``;``, ``\\t``).

    Args:
        filename (str): Path to the CSV file.

    Returns:
        str: The detected delimiter character.
    """
    sniffer = csv.Sniffer()
    with open(filename) as fp:
        delimiter: str = sniffer.sniff(fp.read(5000)).delimiter
    return delimiter


class CSVAdapter(DataAdapter):
    """
    Adapter for reading CSV files.

    Purely responsible for loading the file into a DataFrame using
    automatic delimiter detection. All row filtering is handled
    by ``SpreadsheetRawDataPreprocessor``.
    """

    def __init__(
        self,
        external_source_path: str,
        data_entry_mappings,
        settings: Optional[dict] = None,
    ):
        """
        Args:
            external_source_path (str): Path to the .csv file.
            data_entry_mappings: Column-level transformation rules.
            settings (Optional[dict]): Optional adapter-specific settings. Default: None.
        """
        super().__init__(
            external_source_path=external_source_path,
            data_entry_mappings=data_entry_mappings,
            settings=settings,
        )

    def _create_dataframe(self, start_datetime, end_datetime) -> pd.DataFrame:
        """
        Reads the CSV file into a raw DataFrame using automatic delimiter detection.

        Args:
            start_datetime: Unused; filtering is handled by ``SpreadsheetRawDataPreprocessor``.
            end_datetime:   Unused; filtering is handled by ``SpreadsheetRawDataPreprocessor``.

        Returns:
            pd.DataFrame: Raw DataFrame as read from the CSV file.
        """
        delimiter = find_delimiter(self.external_source_path)
        return pd.read_csv(self.external_source_path, sep=delimiter)


class MSSQLAdapter(DataAdapter):
    """
    Adapter for retrieving data from a Microsoft SQL Server database.

    Executes a stored procedure with a datetime range and returns
    the result as a pandas DataFrame. The database connection is shared
    as a class-level variable so it is established only once per session.

    Credentials are loaded from environment variables (optionally via a .env file):
      - ``DB_DRIVER``, ``DB_SERVER``, ``DB_DB_NAME``
      - ``DB_USE_WIN_AUTH``: If ``True``, Windows Authentication is used.
      - ``DB_AUTH_USER``, ``DB_AUTH_PASSWORD``: Required if not using Windows Auth.

    Attributes:
        db_connection: Shared class-level pyodbc connection object.
    """

    db_connection = None  # Shared connection; established once for all instances

    def __init__(
        self,
        external_source_path: str,
        data_entry_mappings,
        settings: Optional[dict] = None,
    ):
        """
        Initializes the MSSQLAdapter and establishes a database connection if not yet open.

        Args:
            external_source_path (str):
                Name of the stored procedure to execute (used as the SQL command).
            data_entry_mappings: Column-level transformation rules.
            settings (Optional[dict]): Optional adapter-specific settings. Default: None.
        """
        super(MSSQLAdapter, self).__init__(
            external_source_path=external_source_path,
            data_entry_mappings=data_entry_mappings,
            settings=settings,
        )

        # Create a new connection only if none exists yet (shared across instances)
        if MSSQLAdapter.db_connection is None:
            MSSQLAdapter.db_connection = self.mssql_connection()

    def mssql_connection(self):
        """
        Establishes and returns a pyodbc connection to the MSSQL database.

        Reads credentials from environment variables. Supports both
        Windows Authentication and username/password authentication,
        controlled by the ``DB_USE_WIN_AUTH`` environment variable.

        Returns:
            pyodbc.Connection: An active database connection.

        Raises:
            Exception: If the connection attempt fails.
        """
        raw = os.environ.get("DB_USE_WIN_AUTH", "false").strip().lower()
        use_win_auth = raw in ("1", "true", "yes", "y")

        if use_win_auth:
            # Windows Authentication: no explicit user/password required
            connection_str = (
                f"DRIVER={os.environ.get('DB_DRIVER')};"
                f"SERVER={os.environ.get('DB_SERVER')};"
                f"DATABASE={os.environ.get('DB_DB_NAME')};"
                f"ENCRYPT=no;"
                f"TrustServerCertificate=yes;"
                f"Trusted_Connection=yes;"
            )
        else:
            # Standard Authentication: explicit username and password
            connection_str = (
                f"DRIVER={os.environ['DB_DRIVER']};"
                f"SERVER={os.environ['DB_SERVER']};"
                f"DATABASE={os.environ['DB_DB_NAME']};"
                f"ENCRYPT=no;"
                f"UID={os.environ['DB_AUTH_USER']};"
                f"PWD={os.environ['DB_AUTH_PASSWORD']};"
                f"TrustServerCertificate=yes;"
            )

        try:
            db_connection = pyodbc.connect(connection_str)
            logging.debug(
                f"Connected to the database with connection string {connection_str}"
            )
        except pyodbc.Error as ex:
            logging.exception(
                f"Error connecting to the database: %s Connection-String: {connection_str}",
                ex,
            )
            raise Exception(
                f"Error connecting to the database: %s Connection-String: {connection_str}"
            )

        return db_connection

    def _create_dataframe(self, start_datetime, end_datetime) -> pd.DataFrame:
        """
        Executes the configured stored procedure and returns the result as a DataFrame.

        The stored procedure is called with the start and end datetime as string arguments,
        formatted as ``DD.MM.YYYY HH:MM:SS``.

        Args:
            start_datetime: Start of the datetime range passed to the stored procedure.
            end_datetime:   End of the datetime range passed to the stored procedure.

        Returns:
            pd.DataFrame: Query result as a DataFrame.
        """
        sql_query = (
            f"EXEC {self.external_source_path} "
            f"'{self._get_datetime_str(start_datetime)}', "
            f"'{self._get_datetime_str(end_datetime)}'"
        )
        df = pd.read_sql(sql_query, MSSQLAdapter.db_connection)
        return df

    def _get_datetime_str(self, datetime_) -> str:
        """
        Formats a datetime object as a string for use in SQL queries.

        Args:
            datetime_: The datetime object to format.

        Returns:
            str: Datetime string in the format ``DD.MM.YYYY HH:MM:SS``.
        """
        return datetime_.strftime("%d.%m.%Y %H:%M:%S")


class AdapterMapper:  # ToDo deprecated
    """
    Registry that maps data source type identifiers to their adapter classes.

    Provides a centralized lookup so that the correct adapter class can be
    retrieved by source type without hard-coding adapter selection logic elsewhere.

    Usage:
        adapter_class = AdapterMapper.get_adapter_class(AdapterMapper.AdapterTypes.xlsx)
        adapter = adapter_class(source_path, mappings, settings)
    """

    class AdapterTypes(Enum):
        """
        Enumeration of supported data source types.

        Members:
            xlsx:  Microsoft Excel files (.xlsx).
            csv:   Comma-separated value files (.csv).
            mqtt:  MQTT message broker (not yet implemented).
            sql:   Generic SQL source (not yet implemented).
            mssql: Microsoft SQL Server.
        """

        xlsx = "xlsx"
        csv = "csv"
        mqtt = "MQTT"
        sql = "SQL"
        mssql = "MSSQL"

    # Maps each AdapterType to its corresponding adapter class
    adapter_mapper = {
        AdapterTypes.xlsx: XLSXAdapter,
        AdapterTypes.csv: CSVAdapter,
        AdapterTypes.mssql: MSSQLAdapter,
    }

    @classmethod
    def get_adapter_class(cls, source_type: "AdapterMapper.AdapterTypes"):
        """
        Returns the adapter class corresponding to the given source type.

        Args:
            source_type (AdapterTypes):
                The data source type identifier.

        Returns:
            type: The adapter class (e.g. ``XLSXAdapter``, ``CSVAdapter``).

        Raises:
            KeyError: If the source type has no registered adapter.
        """
        adapter_class = cls.adapter_mapper[source_type]
        return adapter_class
