from __future__ import annotations

from pathlib import Path
from typing import Optional, Literal
import statistics

import numpy as np
import pandas as pd

from ofact.helpers import root_path_without_lib_name
from ofact.twin.model_learning.data_processing.helper import PreprocessingParametersFrom
from ofact.twin.model_learning.data_processing.preparation.outliers import (
    get_outlier_detection_parameters,
)
from ofact.twin.state_model.helpers.helpers import get_pd_file_reader

from ofact.settings import ROOT_PATH


def get_imputation_value_series(series: pd.Series):
    """determine the imputation_value for a series (feature)"""
    # ToDo: pre_processing_parameters_from

    numeric_data_type = pd.api.types.is_numeric_dtype(series.dtype)

    if numeric_data_type:
        imputation_value = series.mean()
    else:
        imputation_value = statistics.mode(series)

    return imputation_value


def get_preprocessing_values_from_file(
    preprocessing_file_path: Path, sheet_name: str, model_name: str
):
    pre_processing_df = pd.read_excel(
        preprocessing_file_path, sheet_name=sheet_name, header=[0, 1], index_col=0
    )
    pre_processing_values = pre_processing_df[model_name]

    return pre_processing_values


def store_preprocess_values_to_file(
    preprocess_values_df: pd.DataFrame,
    preprocessing_file_path: Path,
    sheet_name: str,
    model_name: str,
):
    # update only the values for the model ...

    preprocess_values_df.columns = pd.MultiIndex.from_product(
        [[model_name], preprocess_values_df.columns]
    )

    if not preprocessing_file_path.exists():
        preprocess_values_df_xlsx = pd.DataFrame()
    elif sheet_name not in pd.ExcelFile(preprocessing_file_path).sheet_names:
        preprocess_values_df_xlsx = pd.DataFrame()
    else:
        preprocess_values_df_xlsx = pd.read_excel(
            preprocessing_file_path, header=[0, 1], index_col=0, sheet_name=sheet_name
        )

        if preprocess_values_df_xlsx.columns.nlevels > 1:  # entries already exist
            if model_name in list(
                preprocess_values_df_xlsx.columns.levels[0]
            ):  # model already exists
                preprocess_values_df_xlsx[model_name] = np.nan  # reset values
                preprocess_values_df_xlsx[model_name] = preprocess_values_df[model_name]
                with pd.ExcelWriter(
                    preprocessing_file_path,
                    engine="openpyxl",
                    if_sheet_exists="replace",
                    mode="a",
                ) as writer:
                    preprocess_values_df_xlsx.to_excel(
                        writer, index=True, sheet_name=sheet_name
                    )
                return

    preprocess_values_extended_df_xlsx = pd.concat(
        [preprocess_values_df_xlsx, preprocess_values_df], axis=1
    )

    if preprocessing_file_path.exists():
        with pd.ExcelWriter(
            preprocessing_file_path,
            engine="openpyxl",
            mode="a",
            if_sheet_exists="replace",
        ) as writer:
            preprocess_values_extended_df_xlsx.to_excel(
                writer, index=True, sheet_name=sheet_name
            )
    else:
        # File does not exist: create new file
        with pd.ExcelWriter(
            preprocessing_file_path, engine="openpyxl", mode="w"
        ) as writer:
            preprocess_values_extended_df_xlsx.to_excel(
                writer, index=True, sheet_name=sheet_name
            )


class DerivedParametersHandler:
    def __init__(
        self,
        pre_processing_parameters_from,
        model_name,
        feature_column_names,
        target_column_name,
        reference_dataset_file_path=None,
        preprocessing_file_path=None,
    ):
        """either reference_dataset_file_path (derivation from) or preprocessing_file_path"""

        self._pre_processing_parameters_from = pre_processing_parameters_from
        if preprocessing_file_path is not None:
            if isinstance(preprocessing_file_path, str):
                if Path(preprocessing_file_path).exists():
                    preprocessing_file_path = Path(preprocessing_file_path)
                else:
                    preprocessing_file_path = Path(
                        str(Path(ROOT_PATH).parent) + preprocessing_file_path
                    )

        self._preprocessing_file_path = preprocessing_file_path

        self._model_name = model_name

        self._feature_column_names = feature_column_names
        self._target_column_name = target_column_name

        if reference_dataset_file_path is not None:
            if isinstance(reference_dataset_file_path, str):
                if "DigitalTwin" not in reference_dataset_file_path:  # ToDo
                    reference_dataset_file_path = Path(
                        root_path_without_lib_name(ROOT_PATH)
                        + reference_dataset_file_path
                    )

            if reference_dataset_file_path.exists():
                file_reader = get_pd_file_reader(reference_dataset_file_path)

                reference_dataset_df = file_reader(reference_dataset_file_path)
                if "ID" in reference_dataset_df.columns:
                    reference_dataset_df = reference_dataset_df.drop("ID", axis=1)
                    reference_dataset_df = reference_dataset_df.drop("Date", axis=1)
            else:
                print(
                    f"Reset the reference_dataset_file_path '{reference_dataset_file_path}' "
                    f"since the path not exists"
                )
                reference_dataset_df = None
        else:
            reference_dataset_df = None

        self._reference_dataset_df: Optional[pd.DataFrame] = reference_dataset_df

    def get_parameters(self):

        imputation_values = self.get_imputation_values()
        normalization_parameters = self.get_normalization_parameters()

        feature_column_names, target_column_name = self.get_feature_and_targe_names()

        if normalization_parameters is not None:
            if self._feature_column_names:
                column_names = [
                    column_name
                    for column_name in self._feature_column_names
                    if column_name in normalization_parameters.index
                ]
            else:
                column_names = normalization_parameters.index
            feature_normalization_parameters = normalization_parameters.loc[
                column_names
            ]
            if (
                self._target_column_name is not None
                and self._target_column_name in normalization_parameters.index
            ):
                target_normalization_parameters = normalization_parameters.loc[
                    self._target_column_name
                ]
            else:
                target_normalization_parameters = None
        else:
            feature_normalization_parameters = None
            target_normalization_parameters = None

        return (
            imputation_values,
            normalization_parameters,
            feature_normalization_parameters,
            target_normalization_parameters,
            feature_column_names,
            target_column_name,
        )

    def save(
        self,
        imputation_values,
        normalization_parameters_df,
        feature_column_names,
        target_column_name,
    ):

        imputation_values_df = pd.DataFrame(
            list(imputation_values.items()), columns=["Feature Name", "Value"]
        )
        imputation_values_df = imputation_values_df.loc[
            imputation_values_df["Feature Name"] == imputation_values_df["Feature Name"]
        ]
        try:
            if not self._preprocessing_file_path.parent.exists():
                raise FileNotFoundError(
                    f"File {self._preprocessing_file_path} not found. "
                    f"Check if learning folder is available in the models folder of your project."
                )
        except FileNotFoundError:
            raise FileNotFoundError(f"File {self._preprocessing_file_path} not found. ")

        store_preprocess_values_to_file(
            imputation_values_df,
            self._preprocessing_file_path,
            sheet_name="Imputation",
            model_name=self._model_name,
        )

        print("Normalization df", self._model_name, normalization_parameters_df)

        normalization_parameters_df_to_store = normalization_parameters_df.copy()
        store_preprocess_values_to_file(
            normalization_parameters_df_to_store,
            self._preprocessing_file_path,
            sheet_name="Normalization",
            model_name=self._model_name,
        )

        feature_and_targe_names_df = pd.DataFrame(
            {
                "Feature Column Names": feature_column_names,
                "Target Column Name": target_column_name,
            }
        )
        store_preprocess_values_to_file(
            feature_and_targe_names_df,
            self._preprocessing_file_path,
            sheet_name="Features",
            model_name=self._model_name,
        )

    def save_outlier_parameters(self, outlier_detection_parameters_s):
        outlier_detection_parameters_df = outlier_detection_parameters_s.to_frame()
        store_preprocess_values_to_file(
            outlier_detection_parameters_df,
            self._preprocessing_file_path,
            sheet_name="OutlierDetection",
            model_name=self._model_name,
        )

    def get_imputation_values(self) -> Optional[pd.Series[Literal, object]]:
        """Determine imputation values for numerical and categorical data mixed"""

        if self._pre_processing_parameters_from == PreprocessingParametersFrom.FILE:
            imputation_values_df = get_preprocessing_values_from_file(
                self._preprocessing_file_path,
                sheet_name="Imputation",
                model_name=self._model_name,
            )
            imputation_values_df = imputation_values_df.dropna(subset=["Feature Name"])
            imputation_values_s = pd.Series(
                imputation_values_df["Value"].to_numpy(),
                index=imputation_values_df["Feature Name"].to_numpy(),
            )

        elif (
            self._pre_processing_parameters_from == PreprocessingParametersFrom.DATASET
        ):
            x_data: Optional[pd.DataFrame] = self._reference_dataset_df.iloc[:, :-1]
            y_data: Optional[pd.Series] = self._reference_dataset_df.iloc[:, -1]

            if x_data is None:
                print("Dataset required to derive imputation values")
                return None

            imputation_values = {
                col: get_imputation_value_series(x_data[col]) for col in x_data.columns
            }
            imputation_values[y_data.name] = get_imputation_value_series(y_data)
            imputation_values_s = pd.Series(imputation_values)

        else:
            raise NotImplementedError(
                "No pre_processing_parameters_from specified at the initialization"
            )

        return imputation_values_s

    def get_normalization_parameters(self) -> Optional[pd.DataFrame]:
        """Determine the normalization parameters for numerical data"""

        if self._pre_processing_parameters_from == PreprocessingParametersFrom.FILE:
            normalization_parameters_df = get_preprocessing_values_from_file(
                self._preprocessing_file_path,
                sheet_name="Normalization",
                model_name=self._model_name,
            )
            normalization_parameters_df = normalization_parameters_df.dropna(
                subset=["Feature Name"]
            )
            normalization_parameters_df.index = normalization_parameters_df[
                "Feature Name"
            ]
            normalization_parameters_df.dropna(
                axis=0, inplace=True
            )  # ToDo: required???

        elif (
            self._pre_processing_parameters_from == PreprocessingParametersFrom.DATASET
        ):
            if self._reference_dataset_df is None:
                print("Dataset required to derive normalization parameters")
                return None

            if self._reference_dataset_df is None:
                raise NotImplementedError(
                    "No reference_dataset_df specified at the initialization"
                )

            # normalization_parameters_df = get_normalization_parameters(x_data) - alternative
            normalization_parameters_df: pd.DataFrame = (
                self._reference_dataset_df.describe()
            )
            normalization_parameters_df.dropna(
                thresh=2, axis=1, inplace=True
            )  # count is 0
            normalization_parameters_df = normalization_parameters_df.T[["min", "max"]]
            normalization_parameters_df = normalization_parameters_df[
                normalization_parameters_df.index.isin(self._feature_column_names)
            ]
            normalization_parameters_df["Feature Name"] = (
                normalization_parameters_df.index
            )

        else:
            raise NotImplementedError(
                "No pre_processing_parameters_from specified at the initialization"
            )

        return normalization_parameters_df

    def get_outlier_detection_parameters(
        self, data_df: Optional[pd.DataFrame], target_column_name
    ):
        """Determine the outlier detection parameters"""

        if self._pre_processing_parameters_from == PreprocessingParametersFrom.FILE:
            outlier_detection_parameters_df = get_preprocessing_values_from_file(
                self._preprocessing_file_path,
                sheet_name="OutlierDetection",
                model_name=self._model_name,
            )
            outlier_detection_parameters_s = outlier_detection_parameters_df[
                outlier_detection_parameters_df.columns[0]
            ]
        elif (
            self._pre_processing_parameters_from == PreprocessingParametersFrom.DATASET
        ):
            if data_df is None:
                print("Dataset required to derive outlier detection parameters")
                return None

            outlier_detection_parameters_s = get_outlier_detection_parameters(
                data_df=data_df,
                target_column_name=target_column_name,
                approach="iqr",
                k=1.5,
            )

        else:
            raise NotImplementedError(
                "No pre_processing_parameters_from specified at the initialization"
            )

        return outlier_detection_parameters_s

    def get_feature_and_targe_names(self):

        if self._pre_processing_parameters_from == PreprocessingParametersFrom.FILE:
            feature_and_targe_names_df = get_preprocessing_values_from_file(
                self._preprocessing_file_path,
                sheet_name="Features",
                model_name=self._model_name,
            )

            feature_column_names = feature_and_targe_names_df[
                "Feature Column Names"
            ].to_list()
            target_column_name = feature_and_targe_names_df[
                "Target Column Name"
            ].to_list()[0]
            self._feature_column_names, self._target_column_name = (
                feature_column_names,
                target_column_name,
            )

        elif (
            self._pre_processing_parameters_from == PreprocessingParametersFrom.DATASET
        ):
            feature_column_names, target_column_name = (
                self._feature_column_names,
                self._target_column_name,
            )
        else:
            raise NotImplementedError(
                "No pre_processing_parameters_from specified at the initialization"
            )

        return feature_column_names, target_column_name
