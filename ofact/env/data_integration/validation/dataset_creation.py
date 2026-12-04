from abc import ABCMeta, abstractmethod
import json
import logging
import sys
from pathlib import Path
from typing import *

import pandas as pd

from ofact.planning_services.model_generation.persistence import deserialize_state_model

from ofact.env.data_integration.validation.feature_engineering import add_kpi_features
from ofact.env.data_integration.validation.preprocessing import (
    ValidationDatasetPreprocessing,
)


class ValidationDatasetStructure:
    def __init__(
        self,
        process_execution_id: str,
        start_time: str,
        end_time: str,
        part_id: str,
        resource_id: str,
        order_id: str,
        process_id: str,
        event_type: str,
    ):
        self.process_execution_id = process_execution_id  # done
        self.start_time = start_time  # done
        self.end_time = end_time  # done
        self.part_id = part_id  # have?
        self.resource_id = resource_id  # have
        self.order_id = order_id  # have
        self.process_id = process_id  # have
        self.type = event_type  # ?
        self.is_valid = True  # added, default to True ToDo: what does it mean?

    def to_dict(self) -> dict:
        return {
            "process_execution_id": self.process_execution_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "part_id": self.part_id,
            "resource_id": self.resource_id,
            "order_id": self.order_id,
            "process_id": self.process_id,
            "type": self.type,
            "is_valid": self.is_valid,  # added to dictionary
        }

    @staticmethod
    def create_dataframe() -> pd.DataFrame:
        columns = [
            "process_execution_id",
            "start_time",
            "end_time",
            "duration",  # added new column for duration in seconds
            "part_id",
            "resource_id",
            "order_id",
            "process_id",
            "type",
            "is_valid",  # added new column
        ]

        df = pd.DataFrame(columns=columns)
        df["is_valid"] = True  # default True for is_valid column
        df.set_index("order_id", inplace=True)

        return df

    @staticmethod
    def convert_columns(df: pd.DataFrame) -> pd.DataFrame:

        df["start_time"] = pd.to_datetime(df["start_time"], utc=True)
        df["end_time"] = pd.to_datetime(df["end_time"], utc=True)
        # Calculate duration in seconds as a float
        df["duration"] = (df["end_time"] - df["start_time"]).dt.total_seconds()
        df["process_execution_id"] = df["process_execution_id"].astype(int)
        df["part_id"] = df["part_id"].astype(int)
        df["resource_id"] = df["resource_id"].astype(int)
        df["process_id"] = df["process_id"].astype(int)
        if "is_valid" in df.columns:
            df["is_valid"] = df["is_valid"].astype(bool)

        return df


class ValidationDatasetCreation(metaclass=ABCMeta):
    def __init__(self, input_path, project_path):
        self.input = self._get_input(input_path)

        self.validation_dataset_structure = (
            ValidationDatasetStructure.create_dataframe()
        )

        # Directory where all output files (results and mappings) will be saved.
        self.output_dir = Path(
            str(project_path) + "data/val/" + self._get_data_type_name()
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def _get_input(self, input_path):
        pass

    @abstractmethod
    def _get_data_type_name(self):
        """'real' or 'derived'"""
        pass

    def _get_mappings(self, input):
        # Generate mapping dictionaries from rows using the 'Description' and other columns.
        part_mapping = self._get_or_create_part_id(input)
        type_mapping = self._get_or_create_type(input)
        process_mapping = self._get_or_create_process_id(input)
        resource_mapping = self._get_or_create_resource_id(input)

        return part_mapping, type_mapping, process_mapping, resource_mapping

    def _save_mappings(
        self, part_mapping, type_mapping, process_mapping, resource_mapping
    ):
        # Save mappings to JSON files.

        mapping_dir = self.output_dir / "mapping"
        self._save_mapping(part_mapping, mapping_dir / "part_mapping.json")
        self._save_mapping(type_mapping, mapping_dir / "type_mapping.json")
        self._save_mapping(process_mapping, mapping_dir / "process_mapping.json")
        self._save_mapping(resource_mapping, mapping_dir / "resource_mapping.json")

    def _save_mapping(self, mapping: Dict, path: Path) -> None:
        """Saves a mapping dictionary to a JSON file with pretty formatting."""
        with open(path, "w") as f:
            json.dump(mapping, f, indent=4)

    @abstractmethod
    def _get_type_id(self, process_name, type_mapping):
        pass

    @abstractmethod
    def _get_or_create_part_id(self, input):
        pass

    @abstractmethod
    def _get_or_create_type(self, input):
        pass

    @abstractmethod
    def _get_or_create_process_id(self, input):
        pass

    @abstractmethod
    def _get_or_create_resource_id(self, input):
        pass


class ValidationRealDatasetCreation(ValidationDatasetCreation):
    def _get_input(self, input_path):
        return deserialize_state_model(
            source_file_path=input_path,
            persistence_format="pkl",
            dynamics=True,
            deserialization_required=True,
        )

    def _get_data_type_name(self):
        """'real' or 'derived'"""
        return "real"

    def connect(self) -> pd.DataFrame:
        """
        Processes the dynamic state model and returns a DataFrame
        with appended process execution attributes.
        Also saves all categorical mapping dictionaries and the DataFrame
        (as CSV and XLSX files) in the output directory.
        """
        # Retrieve process executions and remove those not marked as actual
        process_executions = self.input.get_process_executions_list()
        process_executions = self._remove_non_actual_processes(process_executions)

        # Generate mapping dictionaries from the process executions
        part_mapping, type_mapping, process_mapping, resource_mapping = (
            self._get_mappings(process_executions)
        )

        # Save mapping dictionaries to JSON files in the output folder
        self._save_mappings(
            part_mapping, type_mapping, process_mapping, resource_mapping
        )

        order_ids_list = self._get_order_id(process_executions)
        unique_ids = self._assign_unique_process_execution_id(process_executions)
        start_times, end_times = self._get_times(process_executions)

        # Helper function to get a part ID for an individual process
        def get_part_id(process_name: str) -> int:
            proc_name_norm = process_name.lower().replace(" ", "")
            for key, pid in part_mapping.items():
                if key in proc_name_norm:
                    return pid
            return -1  # Indicates no match

        # Construct rows for DataFrame
        rows = []
        for i, proc in enumerate(process_executions):
            row = {}
            row["process_execution_id"] = unique_ids[i]
            row["order_id"] = order_ids_list[i]
            row["start_time"] = start_times[i]
            row["end_time"] = end_times[i]
            row["part_id"] = get_part_id(proc.process.name)
            row["process_type"] = self._get_type_id(proc.process.name, type_mapping)
            row["process_id"] = process_mapping.get(proc.process.name, -1)

            # Resolve resource id using resource name or its string representation if name is absent
            resource = proc.main_resource
            resource_key = resource.name if hasattr(resource, "name") else str(resource)
            row["resource_id"] = resource_mapping.get(resource_key, -1)
            row["is_valid"] = 1  # set is_valid to 1 (True)
            rows.append(row)

        # Create DataFrame with the derived information
        df = pd.DataFrame(rows)
        self.output_structure = df

        # Add column for duration in seconds
        df["duration"] = (
            pd.to_datetime(df["end_time"], utc=True)
            - pd.to_datetime(df["start_time"], utc=True)
        ).dt.total_seconds()

        # Save the resulting DataFrame to CSV and XLSX files in the output folder
        df.to_csv(self.output_dir / "train_no_invalid_entries.csv", index=False)
        # df.to_excel(self.output_dir / "output.xlsx", index=False)

        return df

    def _remove_non_actual_processes(self, process_executions) -> List:
        """Removes all processes that are not actual.

        Only process executions whose event type contains 'ACTUAL' (case insensitive)
        are kept; those with 'PLANNED' are skipped.
        """
        return [
            process_info
            for process_info in process_executions
            if "ACTUAL" in str(process_info.event_type).upper()
        ]

    def _get_or_create_part_id(self, process_executions) -> Dict[str, int]:
        """Extracts the part ID from the process executions based on domain expertise.
        Compares normalized process names (lowercase with no whitespace) to a set of possible parts.
        If a match is found, assign a unique integer ID to that part.
        Returns a mapping dictionary with part names as keys and unique integers as values.
        """
        pass

    def _get_type_id(self, process_name: str, type_mapping) -> int:
        pass

    def _get_or_create_type(self, process_executions) -> Dict[str, int]:
        """Assign a type to each process step using expert-defined categories."""
        pass

    def _get_order_id(self, process_executions) -> List[str]:
        """Extracts the order ID from the process executions."""
        order_ids = []
        for process_info in process_executions:
            try:
                order_ids.append(str(process_info.order.identification))
            except AttributeError:
                order_ids.append("")
        return order_ids

    def _assign_unique_process_execution_id(self, process_executions) -> List[int]:
        """Assigns a unique integer ID to each process execution."""
        return list(range(len(process_executions)))

    def _get_times(self, process_executions) -> Tuple[List[str], List[str]]:
        """Extracts the executed start and end times from the process executions."""
        start_times = [
            process_info.executed_start_time for process_info in process_executions
        ]
        end_times = [
            process_info.executed_end_time for process_info in process_executions
        ]
        return start_times, end_times

    def _get_or_create_process_id(self, process_executions) -> Dict[str, int]:
        """Encodes a categorical process ID with an integer for each unique process description."""
        mapping_dict = {}
        for process_info in process_executions:
            process_name = process_info.process.name
            if process_name not in mapping_dict:
                mapping_dict[process_name] = len(mapping_dict)
        return mapping_dict

    def _get_or_create_resource_id(self, process_executions) -> Dict[str, int]:
        """
        Scans all process executions and assigns a unique integer ID for each unique main resource.
        The uniqueness is determined by the resource name; if not available, the string representation is used.
        """
        mapping = {}
        counter = 0
        for process_info in process_executions:
            resource = process_info.main_resource
            resource_key = resource.name if hasattr(resource, "name") else str(resource)
            if resource_key not in mapping:
                mapping[resource_key] = counter
                counter += 1
        return mapping


class ValidationDerivedDatasetCreation(ValidationDatasetCreation):
    def _get_input(self, input_path):
        return pd.read_csv(input_path)

    def _get_data_type_name(self):
        """'real' or 'derived'"""
        return "derived"

    def connect(self) -> pd.DataFrame:
        """
        Reads the test CSV file, maps its data to the output structure,
        saves mapping dictionaries and the resulting DataFrame to CSV and XLSX files,
        and returns the DataFrame.
        """

        # Generate mapping dictionaries from rows using the 'Description' and other columns.
        part_mapping, type_mapping, process_mapping, resource_mapping = (
            self._get_mappings(self.input)
        )

        # Save mappings to JSON files.
        self._save_mappings(
            part_mapping, type_mapping, process_mapping, resource_mapping
        )

        # Helper functions to derive part and type ids.
        def get_part_id(desc: str) -> int:
            desc_norm = desc.lower().replace(" ", "")
            for key, pid in part_mapping.items():
                if key in desc_norm:
                    return pid
            return -1

        # Build rows for the new DataFrame.
        rows = []
        for idx, row_in in self.input.iterrows():
            new_row = {}
            new_row["process_execution_id"] = idx
            new_row["order_id"] = str(row_in.get("ONo", ""))
            new_row["start_time"] = pd.to_datetime(row_in.get("Start"))
            new_row["end_time"] = pd.to_datetime(row_in.get("End"))
            new_row["duration"] = (
                new_row["end_time"] - new_row["start_time"]
            ).total_seconds()
            desc = row_in.get("Description", "")

            new_row["part_id"] = get_part_id(desc)
            new_row["process_type"] = self._get_type_id(desc, type_mapping)
            new_row["process_id"] = process_mapping.get(desc, -1)

            resource = row_in.get("ResourceName", "")
            new_row["resource_id"] = resource_mapping.get(resource, -1)
            new_row["is_valid"] = True

            rows.append(new_row)

        df_out = pd.DataFrame(rows)
        self.output_structure = df_out

        # Save the resulting DataFrame to CSV and XLSX files.
        df_out.to_csv(self.output_dir / "test_no_invalid_entries.csv", index=False)

        return df_out

    def _save_mapping(self, mapping: Dict, path: Path) -> None:
        """Saves a mapping dictionary to a JSON file with pretty formatting."""
        with open(path, "w") as f:
            json.dump(mapping, f, indent=4)

    def _get_or_create_process_id(self, df: pd.DataFrame) -> Dict[str, int]:
        """Assigns an integer ID to each unique process as found in the 'Description'."""
        mapping = {}
        for desc in df["Description"].dropna():
            if desc not in mapping:
                mapping[desc] = len(mapping)
        return mapping

    def _get_or_create_resource_id(self, df: pd.DataFrame) -> Dict[str, int]:
        """Assigns a unique integer to each distinct ResourceName."""
        mapping = {}
        for resource in df["ResourceName"].dropna():
            if resource not in mapping:
                mapping[resource] = len(mapping)
        return mapping


class ProcessedDatasetProvision:
    def __init__(self, real_data_path, derived_data_path):
        """

        Parameters
        ----------
        real_data_path : DataFrame
            Real data
        derived_data_path : DataFrame
            Derived data (from state model) generated by simulation
        """

        # Use path resolution functions instead of hardcoded paths

        logging.info(f"Loading real data from: {real_data_path}")
        self.real_data_df = self._get_df(real_data_path)
        logging.info(f"Loading simulated data from: {derived_data_path}")
        self.derived_data_df = self._get_df(derived_data_path)

        self.validation_dataset_processing = self._get_validation_dataset_processing()

    def _get_validation_dataset_processing(self):
        return ValidationDatasetPreprocessing()

    def _get_df(self, input_path):
        return pd.read_csv(
            input_path,
            parse_dates=["start_time", "end_time"],
            index_col="process_execution_id",
        )

    def get_data_with_features(self):
        try:
            preprocessed_data = self.preprocess()
            return self.add_features(preprocessed_data)
        except Exception as e:
            logging.error("An error occurred: %s", str(e), exc_info=True)
            sys.exit(1)

    def preprocess(self):
        try:
            preprocessed_data = self.validation_dataset_processing.preprocess(
                self.real_data_df, self.derived_data_df
            )
            return preprocessed_data
        except Exception as e:
            logging.error("An error occurred: %s", str(e), exc_info=True)
            sys.exit(1)

    def add_features(self, final_data):
        try:
            final_data = (
                add_kpi_features(final_data)
                .sort_values(
                    by=["end_time", "order_id", "sequence_number"],
                    key=lambda col: (
                        col.dt.normalize() if col.name == "end_time" else col
                    ),
                )
                .reset_index(drop=True)
            )
            logging.info(
                "is_valid counts: %s", final_data["is_valid"].value_counts().to_dict()
            )

            return final_data
        except Exception as e:
            logging.error("An error occurred: %s", str(e), exc_info=True)
            sys.exit(1)
