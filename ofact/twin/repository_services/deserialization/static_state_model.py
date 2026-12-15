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
This file was developed with AI assistance.
#############################################################

Instantiation of the digital_twin based on an Excel file and creating of the digital_twin model.

@contact persons: Adrian Freiter
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import json
import os
import sys
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

# Imports Part 2: PIP Imports
import dill as pickle
import numpy as np
import pandas as pd

# Imports Part 3: Project Imports
from ofact.settings import ROOT_PATH
from ofact.twin.repository_services.deserialization.basic_file_loader import (
    ObjectInstantiation,
    convert_tuple_keys_to_nested_dict,
    convert_str_to_python_objects,
    combine_all_objects,
)
from ofact.twin.repository_services.deserialization.order_types import OrderType
from ofact.twin.repository_services.deserialization.twin_mapping import (
    distributions,
    state_model_mapper,
    format_function_mapper,
)
from ofact.twin.state_model.basic_elements import (
    DigitalTwinObject,
    DynamicAttributeChangeTracking,
    DynamicDigitalTwinObject,
)
from ofact.twin.state_model.entities import StationaryResource
from ofact.twin.state_model.helpers.helpers import load_from_pickle
from ofact.twin.state_model.model import StateModel
from ofact.twin.state_model.probabilities import SingleValueDistribution
from ofact.twin.state_model.processes import Process, ValueAddedProcess
from ofact.twin.state_model.resource_models import (
    ResourceFailureController,
    ResourceFailureModel,
)

try:
    from ofact.twin.model_learning.process_models_advanced import (
        DTModelLearningExtension,
    )
except:
    DTModelLearningExtension = None

if TYPE_CHECKING:
    from ofact.twin.state_model.sales import Feature

# #### creating digital_twin  ##########################################################################################


def get_object_dicts(dict_, type_):
    return {
        object_name: object_
        for (object_type, object_name), object_ in dict_.items()
        if object_type == type_
    }


def update_feature_weights(features: list[Feature], generation_type: OrderType):
    """
    Update feature weights for each feature cluster by normalizing them if needed

    Parameters
    ----------
    features : list[Feature]
        list of features
    generation_type : OrderType
        type of order generation
    """
    if generation_type == OrderType.SHOPPING_BASKET:
        return

    feature_clusters_features = {}
    for feature in features:
        feature_clusters_features.setdefault(feature.feature_cluster, []).append(
            feature
        )

    # normalise once per cluster, after all Features are grouped
    for feature_cluster, features1 in feature_clusters_features.items():
        features_selection_probabilities = {
            feature: feature.get_expected_selection_probability()
            for feature in features1
        }

        probabilities_sum = sum(list(features_selection_probabilities.values()))
        if probabilities_sum != 1:
            # normalize to one
            for feature_, probability in features_selection_probabilities.items():
                if not isinstance(
                    feature_.selection_probability_distribution,
                    SingleValueDistribution,
                ):
                    raise Exception(
                        "selection_probability_distribution is not a SingleValueDistribution, "
                        "but the generation type is PRODUCT_CONFIGURATOR"
                    )

                new_single_value = probability / probabilities_sum
                feature_.selection_probability_distribution.value = new_single_value


def get_order_generation_from_excel_df(path):
    """
    Return a dataframe of orders from an excel file

    Parameters
    ----------
    path : str
        path to the excel file
    """

    orders_df = _get_df(
        path, index_col=[0, 1], sheet_name="Orders", header=[0, 1], skiprows=None
    )

    features_requested_raw = orders_df.features_requested

    features_requested_lists = []
    for _, row in features_requested_raw.iterrows():
        try:
            features_selected = [
                feature
                for feature, amount in row.dropna().items()
                for i in range(int(amount))
            ]
        except ValueError:
            raise ValueError(row)

        features_requested_lists.append(features_selected)

    feature_columns_length = len(features_requested_raw.columns)
    order_df = _get_df(
        path, index_col=[0, 1], sheet_name="Orders", skiprows=1
    )  # skiprows=2)
    order_df = order_df.iloc[:, :-feature_columns_length]
    order_df["features_requested"] = features_requested_lists

    return order_df


def _set_static_model_attribute(
    dt_object: DigitalTwinObject, unique_attribute_label: str
):
    """
    Set the static model attribute to identify the object in the state model, latest used in the serialization.

    Parameters
    ----------
    dt_object : DigitalTwinObject
        digital_twin object
    unique_attribute_label : str
        label of the unique attribute
    """

    if hasattr(dt_object, "external_identifications"):
        if dt_object.external_identifications is None:
            dt_object.external_identifications = {
                "static_model": ["_" + unique_attribute_label]
            }
        elif "static_model" not in dt_object.external_identifications:
            dt_object.external_identifications["static_model"] = [
                "_" + unique_attribute_label
            ]


def _update_dynamic_attributes(dt_object: DynamicDigitalTwinObject):
    """
    Since the dynamic attributes are only set in the first call, we need to update them here

    Parameters
    ----------
    dt_object : DynamicDigitalTwinObject
        digital_twin object that is updated
    """

    dt_object_attributes = dt_object.dynamic_attributes.attributes
    for (
        dynamic_attribute_name,
        dynamic_attribute_tracker,
    ) in dt_object_attributes.items():
        dynamic_attribute_tracker: DynamicAttributeChangeTracking
        attribute_value = getattr(dt_object, dynamic_attribute_name)
        if dynamic_attribute_tracker.recent_changes.changes.shape[0]:
            current_time = dynamic_attribute_tracker.recent_changes.changes[
                "Timestamp"
            ][0]
            process_execution = dynamic_attribute_tracker.recent_changes.changes[
                "ProcessExecution"
            ][0]
        else:
            current_time = np.datetime64(datetime(1970, 1, 1), "ns")
            process_execution = None

        dynamic_attribute_tracker.recent_changes = (
            dynamic_attribute_tracker.attribute_change_tracker_class(
                current_time=current_time,
                attribute_value=attribute_value,
                process_execution=process_execution,
            )
        )


def _get_mappings(mapping_file, state_model_format_function_mapper) -> dict:
    """
    Get the mappings from the mapping file that are required to deserialize the state model.
    For example, the classes and in which excel sheet they are located.
    In addition, columns with the object (formats) expected for the attribute.

    Parameters
    ----------
    mapping_file : str
        path to the mapping file

    Returns
    -------
    dict
        dictionary of the mappings
    """

    sheet_mappings = {}
    mappings_dict = json.load(open(mapping_file, "r"))

    all_resources = [
        "StationaryResource",
        "ActiveMovingResource",
        "PassiveMovingResource",
        "NonStationaryResource",
        "Storage",
        "WorkStation",
        "ConveyorBelt",
        "Warehouse",
    ]
    sheet_mappings["MappingAllResources"] = {
        "classes": {},
        "columns": {},
        "distributions": distributions,
        "source": "StateModel",
    }

    for sheet in mappings_dict["sheets"]:
        classes_dict = {
            class_name: state_model_mapper[class_name]
            for class_name in sheet["classes"]
        }
        columns_dict = {
            column_dict["name"]: state_model_format_function_mapper[
                column_dict["format"]
            ]
            if column_dict["format"] in state_model_format_function_mapper
            else None
            for column_dict in sheet["columns"]
        }

        single_sheet_mappings = {
            "classes": classes_dict,
            "columns": columns_dict,
            "distributions": distributions,
            "source": "StateModel",
        }

        sheet_mappings["Mapping" + sheet["name"]] = single_sheet_mappings

        if sheet["name"] in all_resources:
            sheet_mappings["MappingAllResources"]["classes"] |= single_sheet_mappings[
                "classes"
            ]
            sheet_mappings["MappingAllResources"]["columns"] |= single_sheet_mappings[
                "columns"
            ]

    return sheet_mappings


def _get_df(path, index_col, sheet_name, skiprows, header=0):
    """
    Return a dataframe of digital twin state model objects from an excel file.

    Parameters
    ----------
    path : str
        path to the excel file
    index_col : int
        index column
    sheet_name : str
        sheet name
    skiprows : int
        number of rows to skip
    header : int
        header row

    Returns
    -------
    pandas.DataFrame
        digital twin state model objects dataframe
    """

    df = pd.read_excel(
        path,
        index_col=index_col,
        sheet_name=sheet_name,
        skiprows=skiprows,
        header=header,
    )
    description_columns = ["description", "notation", "example", "mandatory"]
    df = df.loc[~df.index.get_level_values(0).isin(description_columns)]
    df.dropna(how="all", inplace=True)
    return df


def _body_bounds(resource) -> Optional[tuple[float, float, float, float]]:
    """Return ``(x_min, x_max, y_min, y_max)`` of the body (width along x), or None."""
    body = getattr(resource, "physical_body", None)
    position = getattr(body, "position", None)
    if body is None or position is None or not body.width or not body.length:
        return None
    x, y = position[0], position[1]
    return (
        x - body.width / 2,
        x + body.width / 2,
        y - body.length / 2,
        y + body.length / 2,
    )


def _number(value: float):
    return int(value) if float(value).is_integer() else value


def _edge_on_rim(edge: list, bounds: tuple) -> tuple[list, Optional[str]]:
    """Return the edge on the rim of ``bounds`` and a note, or the edge and None.

    The note says what was changed or why the edge cannot be used; None means the edge
    lies on the rim already.
    """
    (x1, y1), (x2, y2) = edge[0], edge[-1]
    x_min, x_max, y_min, y_max = bounds
    if (x1, y1) == (x2, y2):
        on_side = (x1 in (x_min, x_max) and y_min <= y1 <= y_max) or (
            y1 in (y_min, y_max) and x_min <= x1 <= x_max
        )
        if on_side:
            return edge, "point edge (one cell), not changed"
        x = min(max(x1, x_min), x_max)
        y = min(max(y1, y_min), y_max)
        # nearest side of the clipped point
        distances = {
            (x_min, y): abs(x - x_min),
            (x_max, y): abs(x - x_max),
            (x, y_min): abs(y - y_min),
            (x, y_max): abs(y - y_max),
        }
        nearest = min(distances, key=distances.get)
        point = (_number(nearest[0]), _number(nearest[1]))
        moved = [point, point]
        return moved, f"moved point edge {edge} -> {moved}"
    if y1 == y2:  # horizontal: lies on the bottom or top side
        if y1 in (y_min, y_max) and x_min <= min(x1, x2) and max(x1, x2) <= x_max:
            return edge, None
        y = y_min if abs(y1 - y_min) <= abs(y1 - y_max) else y_max
        moved = [
            (_number(min(max(x, x_min), x_max)), _number(y))
            for x, _ in (edge[0], edge[-1])
        ]
        return moved, f"moved {edge} -> {moved}"
    if x1 == x2:  # vertical: lies on the left or right side
        if x1 in (x_min, x_max) and y_min <= min(y1, y2) and max(y1, y2) <= y_max:
            return edge, None
        x = x_min if abs(x1 - x_min) <= abs(x1 - x_max) else x_max
        moved = [
            (_number(x), _number(min(max(y, y_min), y_max)))
            for _, y in (edge[0], edge[-1])
        ]
        return moved, f"moved {edge} -> {moved}"
    return edge, "diagonal edge, not changed"


class StaticStateModelDeserialization:
    state_model_format_function_mapper = format_function_mapper

    def __init__(
        self,
        path: Path,
        start_datetime=None,
        ORDER_TYPE=OrderType.PRODUCT_CONFIGURATOR,
        mapping_file: str = "./static_model_excel_mapping.json",
    ):
        """
        Used to deserialize the digital twin state model from the Excel file.

        Parameters
        ----------
        path: a reference path to the Excel file
        ORDER_TYPE: determine how the order should be imported
        mapping_file: path to the mapping file
        """
        print(f"[{datetime.now()}] Start deserialization from excel file {path}")
        self.path = path
        self.xlsx_content = pd.ExcelFile(self.path, engine="openpyxl")

        mapping_file = Path(str(ROOT_PATH) + "/twin/repository_services", mapping_file)
        if not os.path.isfile(mapping_file):
            raise IOError(f"Mapping file {mapping_file} does not exist.")
        self.mappings = _get_mappings(
            mapping_file, type(self).state_model_format_function_mapper
        )

        self.ORDER_TYPE = ORDER_TYPE

        # instantiation of the Excel files
        self.object_instantiation = ObjectInstantiation()
        self.object_instantiation.reset()

        sys.setrecursionlimit(10000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
            self.create_time_from_excel()  # self.time_objects
            self.create_entity_type_from_excel()  # self.entity_type_objects
            self.create_plant_from_excel()  # self.plant_objects
            (
                stationary_resource_df,
                stationary_resource_objects,
                corrected_stationary_resource_dict,
            ) = self.create_stationary_resource_from_excel()
            storage_df, storage_objects, corrected_storage_dict = (
                self.create_storage_from_excel()
            )
            work_station_df, work_station_objects, corrected_work_station_dict = (
                self.create_work_station_resource_from_excel()
            )
            conveyor_belt_df, conveyer_belt_objects, corrected_conveyor_belt_dict = (
                self.create_conveyor_belt_resource_from_excel()
            )
            warehouse_df, warehouse_objects, corrected_warehouse_dict = (
                self.create_warehouse_resource_from_excel()
            )
            (
                active_moving_resource_df,
                active_moving_resource_objects,
                corrected_active_moving_resource_dict,
            ) = self.create_active_moving_resource_from_excel()
            (
                passive_moving_resource_df,
                passive_moving_resource_objects,
                corrected_passive_moving_resource_dict,
            ) = self.create_passive_moving_resource_from_excel()
            self.create_all_resources(
                stationary_resource_df,
                stationary_resource_objects,
                corrected_stationary_resource_dict,
                storage_df,
                storage_objects,
                corrected_storage_dict,
                work_station_df,
                work_station_objects,
                corrected_work_station_dict,
                conveyor_belt_df,
                conveyer_belt_objects,
                corrected_conveyor_belt_dict,
                warehouse_df,
                warehouse_objects,
                corrected_warehouse_dict,
                active_moving_resource_df,
                active_moving_resource_objects,
                corrected_active_moving_resource_dict,
                passive_moving_resource_df,
                passive_moving_resource_objects,
                corrected_passive_moving_resource_dict,
            )  # self.resource_objects
            self.create_resource_failure_models_from_excel()

            self.create_parts_from_excel()  # self.part_objects
            self.create_customer_from_excel()  # self.customer_objects
            self.create_sales_from_excel()  # self.sales_objects
            self.create_process_models_from_excel()  # self.process_model_objects
            self.create_process_controllers_from_excel()  # self.process_controller_objects
            self.create_processes_from_excel()  # self.process_objects
            self.create_orders_from_excel(start_datetime)  # self.order_objects

            self.handle_duplications()
            self.resolve_resource_failure_controllers()
        self.make_static_model_ids_unique()
        self.align_access_edges()

        # digital_twin_objects
        # sales_objects
        self.customers: dict = get_object_dicts(self.customer_objects, "Customer")
        self.orders: dict = get_object_dicts(self.order_objects, "Order")
        self.feature_clusters: dict = get_object_dicts(
            self.sales_objects, "FeatureCluster"
        )
        self.features: dict = get_object_dicts(self.sales_objects, "Feature")

        # part objects
        self.parts: dict = get_object_dicts(self.part_objects, "Part")

        individualize_parts = True
        if individualize_parts:
            for part_name, part in self.parts.items():
                if "static_model" in part.external_identifications:
                    part.external_identifications["static_model"][0] += " " + str(
                        part.identification
                    )
                else:
                    part.external_identifications["static_model"] = [
                        part.name + " " + str(part.identification)
                    ]

        # resource_objects
        self.entity_types: dict = get_object_dicts(
            self.entity_type_objects, "EntityType"
        ) | get_object_dicts(self.entity_type_objects, "PartType")
        self.plant: dict = get_object_dicts(self.plant_objects, "Plant")
        self.storages: dict = get_object_dicts(self.resource_objects, "Storage")
        self.work_stations: dict = get_object_dicts(
            self.resource_objects, "WorkStation"
        )
        self.warehouses: dict = get_object_dicts(self.resource_objects, "Warehouse")
        self.conveyor_belts: dict = get_object_dicts(
            self.resource_objects, "ConveyorBelt"
        )
        self.stationary_resources: dict = get_object_dicts(
            self.resource_objects, "StationaryResource"
        )
        self.active_moving_resources: dict = get_object_dicts(
            self.resource_objects, "ActiveMovingResource"
        )
        self.passive_moving_resources: dict = get_object_dicts(
            self.resource_objects, "PassiveMovingResource"
        )
        availability_plans = get_object_dicts(
            self.time_objects, "AvailabilityPlan"
        ) | get_object_dicts(self.time_objects, "AvailabilityPlanConveyorBelt")
        # process_objects
        self.resources_groups: dict = get_object_dicts(
            self.process_objects, "ResourceGroup"
        )
        self._check_quality_of_resources_groups_import()
        self.entity_transformation_nodes: dict = get_object_dicts(
            self.process_objects, "EntityTransformationNode"
        )
        self._check_quality_of_entity_transformation_node_import()
        self.processes: dict = get_object_dicts(self.process_objects, "Process")
        self.value_added_processes: dict = get_object_dicts(
            self.process_objects, "ValueAddedProcess"
        )
        self.all_processes: dict = self.processes | self.value_added_processes

        self.process_controllers = get_object_dicts(
            self.process_controller_objects, "ResourceController"
        )
        self.process_controllers = self.process_controllers | get_object_dicts(
            self.process_controller_objects, "ProcessTimeController"
        )
        self.process_controllers = self.process_controllers | get_object_dicts(
            self.process_controller_objects, "TransitionController"
        )
        self.process_controllers = self.process_controllers | get_object_dicts(
            self.process_controller_objects, "TransformationController"
        )
        self.process_controllers = self.process_controllers | get_object_dicts(
            self.process_controller_objects, "QualityController"
        )

        self.transition_models = get_object_dicts(
            self.process_model_objects, "TransitionModel"
        )
        self.quality_models = get_object_dicts(
            self.process_model_objects, "SimpleBernoulliDistributedQualityModel"
        )
        self.transformation_models = get_object_dicts(
            self.process_model_objects, "TransformationModel"
        )
        self.resource_models = get_object_dicts(
            self.process_model_objects, "ResourceModel"
        )
        self.process_time_models = get_object_dicts(
            self.process_model_objects, "SimpleSingleValueDistributedProcessTimeModel"
        ) | get_object_dicts(
            self.process_model_objects, "SimpleNormalDistributedProcessTimeModel"
        )

        # digital_twin
        self.create_digital_twin()  # self.digital_twin

        # deposit the digital twin model in the process_models for learning tasks ...
        self._deposit_digital_twin_in_process_models()

        all_digital_twin_objects: dict = combine_all_objects(
            self.feature_clusters,
            self.features,
            self.orders,
            self.customers,
            self.parts,
            self.entity_types,
            self.plant,
            self.storages,
            self.work_stations,
            self.warehouses,
            self.conveyor_belts,
            self.stationary_resources,
            self.active_moving_resources,
            self.passive_moving_resources,
            availability_plans,
            self.processes,
            self.value_added_processes,
            self.transition_models,
            self.quality_models,
            self.transformation_models,
            self.resource_models,
            self.process_time_models,
            self.resources_groups,
            self.entity_transformation_nodes,
            self.digital_twin,
        )

        self.update_dt_objects(all_digital_twin_objects)

        print(
            f"[{datetime.now()}] Static state model deserialization from excel file {self.path} finished."
        )

    def _check_quality_of_resources_groups_import(self):
        for resource_group in list(self.resources_groups.values()):
            completely_filled, not_completely_filled_attributes = (
                resource_group.completely_filled()
            )
            if not completely_filled:
                print(
                    f"{resource_group.__class__.__name__} not completely filled: {not_completely_filled_attributes}"
                )

    def _check_quality_of_entity_transformation_node_import(self):
        for entity_transformation_node in list(
            self.entity_transformation_nodes.values()
        ):
            completely_filled, not_completely_filled_attributes = (
                entity_transformation_node.completely_filled()
            )
            if not completely_filled:
                print(
                    f"{entity_transformation_node.__class__.__name__} not completely filled: "
                    f"{not_completely_filled_attributes}"
                )
                for not_completely_filled_attribute in not_completely_filled_attributes:
                    print(
                        f"The attribute {not_completely_filled_attribute} has the value "
                        f"'{getattr(entity_transformation_node, not_completely_filled_attribute)}'."
                    )

    def update_dt_objects(self, all_digital_twin_objects):

        for unique_attribute_label, dt_object in all_digital_twin_objects.items():
            _set_static_model_attribute(dt_object, unique_attribute_label)

            if hasattr(dt_object, "dynamic_attributes"):
                _update_dynamic_attributes(dt_object)

        for unique_attribute_label, dt_object in self.process_controllers.items():
            _set_static_model_attribute(dt_object, unique_attribute_label)

            if hasattr(dt_object, "dynamic_attributes"):
                _update_dynamic_attributes(dt_object)

    # ==== create_objects ==============================================================================================

    def _get_df(self, sheet_name, index_col=[0, 1], skiprows=1):
        df = _get_df(
            path=self.xlsx_content,
            index_col=index_col,
            sheet_name=sheet_name,
            skiprows=skiprows,
        )
        return df

    def create_time_from_excel(self):
        """
        self.time_objects: e.g. {(object_type, object_name), object_}
        """
        self.time_df = self._get_df(sheet_name="Time")

        mapping_class = self.mappings["MappingTime"]
        self.time_objects, _ = self.object_instantiation.load_dict(
            object_df=self.time_df, mapping_class=mapping_class
        )

    def create_entity_type_from_excel(self):
        self.entity_type_df = self._get_df(sheet_name="EntityType", skiprows=None)

        mapping_class = self.mappings["MappingEntityType"]
        self.entity_type_objects, _ = self.object_instantiation.load_dict(
            object_df=self.entity_type_df, mapping_class=mapping_class, input_objects=[]
        )

    def create_plant_from_excel(self):
        self.plant_df = self._get_df(sheet_name="Plant", skiprows=None)

        mapping_class = self.mappings["MappingPlant"]
        self.plant_objects, _ = self.object_instantiation.load_dict(
            object_df=self.plant_df,
            mapping_class=mapping_class,
            input_objects=[self.time_objects],
        )

    def _create_resource_objects_from_excel(
        self, mapping_class, sheet_name, convert=True
    ):
        """
        self.resource_objects: e.g. {(object_type, object_name), object_}
        """
        resource_df = self._get_df(sheet_name=sheet_name, skiprows=None)

        if convert:
            # .map(lambda x: convert_str_to_python_objects(x))
            resource_df = resource_df.map(lambda x: convert_str_to_python_objects(x))

        resource_df.dropna(how="all", inplace=True)

        if "amount" in resource_df.columns:
            correction_needed = True

        else:
            correction_needed = False

        resource_objects, corrected_factory_dict = self.object_instantiation.load_dict(
            object_df=resource_df,
            mapping_class=mapping_class,
            input_objects=[
                self.time_objects,
                self.entity_type_objects,
                self.plant_objects,
            ],
            correction_needed=correction_needed,
            repetitions=1,
        )

        if resource_objects is None:
            resource_objects = {}
        if corrected_factory_dict is None:
            corrected_factory_dict = {}
        if not correction_needed:
            return resource_df, resource_objects, corrected_factory_dict

        # update the resource_objects (stored_entities)
        resource_objects = self.object_instantiation.instantiate_dependent_objects(
            independent_objects=resource_objects,
            objects_df=resource_df,
            mapping_class=mapping_class,
            find_in=resource_objects,
            check_independent_objects=False,
        )
        if resource_objects is None:
            resource_objects = {}
        if corrected_factory_dict is None:
            corrected_factory_dict = {}
        return resource_df, resource_objects, corrected_factory_dict

    def create_stationary_resource_from_excel(self, convert=True):
        mapping_class = self.mappings["MappingStationaryResource"]
        (
            stationary_resource_df,
            stationary_resource_objects,
            corrected_stationary_resource_dict,
        ) = self._create_resource_objects_from_excel(
            mapping_class=mapping_class,
            sheet_name="StationaryResource",
            convert=convert,
        )
        return (
            stationary_resource_df,
            stationary_resource_objects,
            corrected_stationary_resource_dict,
        )

    def create_storage_from_excel(self, convert=True):
        mapping_class = self.mappings["MappingStorage"]
        storage_df, storage_objects, corrected_storage_dict = (
            self._create_resource_objects_from_excel(
                mapping_class=mapping_class, sheet_name="Storage", convert=convert
            )
        )
        return storage_df, storage_objects, corrected_storage_dict

    def create_work_station_resource_from_excel(self, convert=True):
        mapping_class = self.mappings["MappingWorkStation"]
        work_station_df, work_station_objects, corrected_work_station_dict = (
            self._create_resource_objects_from_excel(
                mapping_class=mapping_class, sheet_name="WorkStation", convert=convert
            )
        )
        return work_station_df, work_station_objects, corrected_work_station_dict

    def create_warehouse_resource_from_excel(self, convert=True):
        mapping_class = self.mappings["MappingWarehouse"]
        warehouse_df, warehouse_objects, corrected_warehouse_dict = (
            self._create_resource_objects_from_excel(
                mapping_class=mapping_class, sheet_name="Warehouse", convert=convert
            )
        )
        return warehouse_df, warehouse_objects, corrected_warehouse_dict

    def create_conveyor_belt_resource_from_excel(self, convert=True):
        mapping_class = self.mappings["MappingConveyorBelt"]
        conveyor_belt_df, conveyor_belt_objects, corrected_conveyor_belt_dict = (
            self._create_resource_objects_from_excel(
                mapping_class=mapping_class, sheet_name="ConveyorBelt", convert=convert
            )
        )
        return conveyor_belt_df, conveyor_belt_objects, corrected_conveyor_belt_dict

    def create_non_stationary_resource_from_excel(self, convert=True):
        mapping_class = self.mappings["MappingNonStationaryResource"]
        (
            non_stationary_resource_df,
            non_stationary_resource_objects,
            corrected_non_stationary_resource_dict,
        ) = self._create_resource_objects_from_excel(
            mapping_class=mapping_class,
            sheet_name="NonStationaryResource",
            convert=convert,
        )
        return (
            non_stationary_resource_df,
            non_stationary_resource_objects,
            corrected_non_stationary_resource_dict,
        )

    def create_active_moving_resource_from_excel(self, convert=True):
        mapping_class = self.mappings["MappingActiveMovingResource"]
        (
            active_moving_resource_df,
            active_moving_resource_objects,
            corrected_active_moving_resource_dict,
        ) = self._create_resource_objects_from_excel(
            mapping_class=mapping_class,
            sheet_name="ActiveMovingResource",
            convert=convert,
        )
        return (
            active_moving_resource_df,
            active_moving_resource_objects,
            corrected_active_moving_resource_dict,
        )

    def create_passive_moving_resource_from_excel(self, convert=True):
        mapping_class = self.mappings["MappingPassiveMovingResource"]
        (
            passive_moving_resource_df,
            passive_moving_resource_objects,
            corrected_passive_moving_resource_dict,
        ) = self._create_resource_objects_from_excel(
            mapping_class=mapping_class,
            sheet_name="PassiveMovingResource",
            convert=convert,
        )
        return (
            passive_moving_resource_df,
            passive_moving_resource_objects,
            corrected_passive_moving_resource_dict,
        )

    def create_all_resources(
        self,
        stationary_resource_df,
        stationary_resource_objects,
        corrected_stationary_resource_dict,
        storage_df,
        storage_objects,
        corrected_storage_dict,
        work_station_df,
        work_station_objects,
        corrected_work_station_dict,
        conveyor_belt_df,
        conveyer_belt_objects,
        corrected_conveyor_belt_dict,
        warehouse_df,
        warehouse_objects,
        corrected_warehouse_dict,
        active_moving_resource_df,
        active_moving_resource_objects,
        corrected_active_moving_resource_dict,
        passive_moving_resource_df,
        passive_moving_resource_objects,
        corrected_passive_moving_resource_dict,
    ):

        all_resources_dfs_unfiltered = [
            stationary_resource_df,
            storage_df,
            work_station_df,
            conveyor_belt_df,
            warehouse_df,
            active_moving_resource_df,
            passive_moving_resource_df,
        ]
        all_resources_dfs_filtered = [
            df for df in all_resources_dfs_unfiltered if not df.empty
        ]
        self.resource_df: pd.DataFrame = pd.concat(
            all_resources_dfs_filtered, sort=False
        )

        all_resource_objects = (
            stationary_resource_objects
            | storage_objects
            | work_station_objects
            | conveyer_belt_objects
            | warehouse_objects
            | active_moving_resource_objects
            | passive_moving_resource_objects
        )

        self.corrected_factory_dict = (
            corrected_stationary_resource_dict
            | corrected_storage_dict
            | corrected_work_station_dict
            | corrected_conveyor_belt_dict
            | corrected_warehouse_dict
            | corrected_active_moving_resource_dict
            | corrected_passive_moving_resource_dict
        )

        mapping_class = self.mappings["MappingAllResources"]
        self.resource_objects, _ = self.object_instantiation.load_dict(
            object_df=self.resource_df,
            mapping_class=mapping_class,
            input_objects=[all_resource_objects],
            repetitions=1,
        )

    def create_resource_failure_models_from_excel(self):
        """Load ResourceFailureModel and ResourceFailureController from Excel."""
        if "ResourceFailureModel" not in self.xlsx_content.sheet_names:
            self.resource_failure_model_objects = {}
            return

        df = self._get_df(sheet_name="ResourceFailureModel")
        mapping_class = self.mappings["MappingResourceFailureModel"]
        self.resource_failure_model_objects, _ = self.object_instantiation.load_dict(
            object_df=df, mapping_class=mapping_class, input_objects=[]
        )

    def resolve_resource_failure_controllers(self) -> None:
        """Replace the controller labels on the resources by the loaded controllers.

        Resources are created before the sheet ``ResourceFailureModel``, so their
        ``resource_failure_controller`` column is still a label. A
        ResourceFailureController is optional: a label that is not defined in the
        sheet is set to ``None`` with a warning.
        """
        objects = self.resource_failure_model_objects
        models = {
            label: obj
            for (_, label), obj in objects.items()
            if isinstance(obj, ResourceFailureModel)
        }
        controllers = {}
        for (_, label), obj in objects.items():
            if not isinstance(obj, ResourceFailureController):
                continue
            model = obj._resource_failure_model
            if not isinstance(model, ResourceFailureModel):
                model = models.get(model)
            if model is None:
                warnings.warn(
                    f"ResourceFailureController {label!r} references no defined "
                    "ResourceFailureModel; it is ignored."
                )
                continue
            obj._resource_failure_model = model
            controllers[label] = obj
        for resource in self.resource_objects.values():
            reference = getattr(resource, "_resource_failure_controller", None)
            if reference is None or isinstance(reference, ResourceFailureController):
                continue
            controller = controllers.get(reference)
            if controller is None:
                warnings.warn(
                    f"ResourceFailureController {reference!r} of resource "
                    f"{resource.name!r} is not defined in the sheet "
                    "'ResourceFailureModel'; the resource has no failure model."
                )
            resource._resource_failure_controller = controller

    def create_parts_from_excel(self):
        self.parts_df = self._get_df(sheet_name="Part", skiprows=None)

        if "amount" in self.parts_df.columns:
            correction_needed = True
            mapping_class = self.mappings["MappingPart"]
            self.part_objects, self.correction_parts_dict = (
                self.object_instantiation.load_dict(
                    object_df=self.parts_df,
                    mapping_class=mapping_class,
                    input_objects=[self.entity_type_objects, self.resource_objects],
                    correction_needed=correction_needed,
                )
            )
            mapping_class = self.mappings["MappingAllResources"]
            # update the resource_objects (stored_entities)
            self.resource_objects = (
                self.object_instantiation.instantiate_dependent_objects(
                    independent_objects=self.resource_objects,
                    objects_df=self.resource_df,
                    mapping_class=mapping_class,
                    find_in=self.resource_objects
                    | self.entity_type_objects
                    | self.part_objects,
                    check_independent_objects=False,
                )
            )
        else:
            raise NotImplementedError("Not implemented")

    def create_customer_from_excel(self):

        self.customer_df = self._get_df(sheet_name="Customer", skiprows=None)

        self.customer_df["name"] = (
            self.customer_df["pre_name"] + " " + self.customer_df["last_name"]
        )
        del self.customer_df["pre_name"]
        del self.customer_df["last_name"]
        mapping_class = self.mappings["MappingCustomer"]
        self.customer_objects, _ = self.object_instantiation.load_dict(
            object_df=self.customer_df, mapping_class=mapping_class
        )

    def create_orders_from_excel(self, start_datetime):
        feature_objects = get_object_dicts(self.sales_objects, "Feature")
        features = list(feature_objects.values())
        update_feature_weights(features, generation_type=self.ORDER_TYPE)

        self.order_df = get_order_generation_from_excel_df(path=self.xlsx_content)

        mapping_class = self.mappings["MappingOrders"]
        self.order_objects, _ = self.object_instantiation.load_dict(
            object_df=self.order_df,
            mapping_class=mapping_class,
            input_objects=[self.customer_objects, self.sales_objects],
        )

    def create_sales_from_excel(self):
        """
        self.sales_objects: e.g. {(object_type, object_name), object_}
        """
        self.sales_df = self._get_df(sheet_name="Sales")
        mapping_class = self.mappings["MappingSales"]
        self.sales_objects, _ = self.object_instantiation.load_dict(
            object_df=self.sales_df,
            mapping_class=mapping_class,
            input_objects=[self.entity_type_objects],
        )

    def create_process_models_from_excel(self):
        """
        self.process_model_objects: e.g.  {(object_type, object_name), object_}
        :return:
        """
        self.process_time_model_df = self._get_df(sheet_name="ProcessTimeModel")
        mapping_class = self.mappings["MappingProcessTimeModel"]
        process_time_models, _ = self.object_instantiation.load_dict(
            object_df=self.process_time_model_df,
            mapping_class=mapping_class,
            input_objects=[],
        )

        self.process_quality_model_df = self._get_df(sheet_name="QualityModel")
        mapping_class = self.mappings["MappingQualityModel"]
        quality_models, _ = self.object_instantiation.load_dict(
            object_df=self.process_quality_model_df,
            mapping_class=mapping_class,
            input_objects=[],
        )

        self.process_resource_model_df = self._get_df(sheet_name="ResourceModel")
        mapping_class = self.mappings["MappingResourceModel"]
        resource_models, _ = self.object_instantiation.load_dict(
            object_df=self.process_resource_model_df,
            mapping_class=mapping_class,
            input_objects=[self.entity_type_objects, self.resource_objects],
        )

        self.process_transition_model_df = self._get_df(sheet_name="TransitionModel")
        mapping_class = self.mappings["MappingTransitionModel"]
        transition_models, _ = self.object_instantiation.load_dict(
            object_df=self.process_transition_model_df,
            mapping_class=mapping_class,
            input_objects=[self.entity_type_objects, self.resource_objects],
        )

        self.process_transformation_model_df = self._get_df(
            sheet_name="TransformationModel"
        )
        mapping_class = self.mappings["MappingTransformationModel"]
        transformation_models, _ = self.object_instantiation.load_dict(
            object_df=self.process_transformation_model_df,
            mapping_class=mapping_class,
            input_objects=[self.entity_type_objects, self.resource_objects],
        )

        self.process_model_objects = (
            process_time_models
            | quality_models
            | resource_models
            | transition_models
            | transformation_models
        )

    def create_process_controllers_from_excel(self):
        self.process_controller_df = self._get_df(sheet_name="ProcessController")

        mapping_class = self.mappings["MappingProcessController"]
        self.process_controller_objects, _ = self.object_instantiation.load_dict(
            object_df=self.process_controller_df,
            mapping_class=mapping_class,
            input_objects=[self.process_model_objects],
        )

    def create_processes_from_excel(self):
        """
        self.process_objects: e.g.  {(object_type, object_name), object_}
        """
        self.process_df = self._get_df(sheet_name="Process")

        mapping_class = self.mappings["MappingProcess"]
        self.process_objects, _ = self.object_instantiation.load_dict(
            object_df=self.process_df,
            mapping_class=mapping_class,
            input_objects=[
                self.entity_type_objects,
                self.resource_objects,
                self.process_controller_objects,
                self.sales_objects,
            ],
        )

        # checking
        process_objects = {
            process_key: process_object
            for process_key, process_object in self.process_objects.items()
            if "Process" == process_key[0] or "ValueAddedProcess" in process_key[0]
        }
        for process_key, process_object in process_objects.items():
            completely_filled, not_completely_filled_attributes = (
                process_object.completely_filled()
            )
            if not completely_filled:
                print(
                    f"The process {process_key} is not completely filled. \n"
                    f"The following attributes are not completely filled: {not_completely_filled_attributes}"
                )

    # sheets whose rows stand for several objects (``amount``): equal ids are intended
    _SHEETS_WITH_AMOUNT = frozenset(
        {
            "StationaryResource",
            "Storage",
            "Warehouse",
            "WorkStation",
            "ConveyorBelt",
            "ActiveMovingResource",
            "PassiveMovingResource",
            "Part",
        }
    )

    def make_static_model_ids_unique(self) -> list[tuple[str, str, str]]:
        """Give rows that share a ``static_model`` id with another row their label as id.

        The serializer writes the ``static_model`` id as label, so two objects with the
        same id would collapse into one row on saving (F17). A row keeps its id if the id
        matches its label or if it is the only row with that id. If the label is the id of
        another object already, a free variant ``_<label>__<n>`` is used. The old id stays
        as second entry, e.g. a duplicate keeps the id of its original.

        Returns:
            ``(class name, label, old id)`` of every changed object.
        """
        by_id = defaultdict(list)
        for (
            class_name,
            label,
        ), object_ in self.object_instantiation.already_existing_objects.items():
            if class_name in self._SHEETS_WITH_AMOUNT:
                continue
            ids = (getattr(object_, "external_identifications", None) or {}).get(
                "static_model"
            )
            if ids:
                by_id[(class_name, ids[0])].append((str(label), object_))
        used = defaultdict(set)
        for class_name, static_model_id in by_id:
            used[class_name].add(static_model_id)
        changed = []
        for (class_name, old_id), rows in by_id.items():
            distinct = {id(object_): (label, object_) for label, object_ in rows}
            if len(distinct) < 2:
                continue
            for label, object_ in distinct.values():
                if old_id == f"_{label}":
                    continue
                new_id, number = f"_{label}", 2
                while new_id in used[class_name]:
                    new_id, number = f"_{label}__{number}", number + 1
                used[class_name].add(new_id)
                external = dict(object_.external_identifications)
                external["static_model"] = [new_id] + external["static_model"]
                object_.external_identifications = external
                changed.append((class_name, label, old_id))
        if changed:
            warnings.warn(
                f"{len(changed)} objects shared a static_model id with another object; "
                "their row label is the first id now, the old id is kept as second "
                "(class, label, old id): "
                + "; ".join(f"{c}, {lbl}, {old}" for c, lbl, old in changed[:20])
                + (" ..." if len(changed) > 20 else ""),
                UserWarning,
                stacklevel=2,
            )
        return changed

    def align_access_edges(self) -> list[tuple[str, str, str]]:
        """Move entry and exit edges of stationary resources onto the rim of their body.

        An axis-aligned edge off the rim moves to the nearest side of the same
        orientation, clipped to the body (T-0343). A resource situated in another
        resource has no own geometry and keeps its edges (T-0346). One
        ``UserWarning`` names every moved or unusable edge.

        Returns:
            ``(resource name, edge attribute, note)`` of every edge named in the warning.
        """
        notes = []
        for object_ in self.object_instantiation.already_existing_objects.values():
            if not isinstance(object_, StationaryResource):
                continue
            if object_.situated_in is not None:
                continue
            bounds = _body_bounds(object_)
            if bounds is None:
                continue
            for attribute in ("entry_edge", "exit_edge"):
                edge = getattr(object_, attribute, None)
                if not edge:
                    continue
                aligned, note = _edge_on_rim(edge, bounds)
                if note is None:
                    continue
                setattr(object_, attribute, aligned)
                notes.append((object_.name, attribute, note))
        if notes:
            warnings.warn(
                f"{len(notes)} entry / exit edges were not on the rim of their "
                "resource (resource, edge, note): "
                + "; ".join(f"{n}, {a}, {note}" for n, a, note in notes[:20])
                + (" ..." if len(notes) > 20 else ""),
                UserWarning,
                stacklevel=2,
            )
        return notes

    def handle_duplications(self):
        if (
            self.correction_parts_dict is not None
            and "stored_entities" in self.resource_df.columns
        ):
            # handle duplications - only for the existing objects possible - not for the function calls
            # preselection
            stored_entities_df = (
                self.resource_df["stored_entities"].dropna().astype("str").str
            )
            part_index_dict = {}
            storages_to_correct = []
            for part in list(self.correction_parts_dict.keys()):
                if "static_model" in part.external_identifications:
                    static_model_name = part.external_identifications["static_model"]
                else:
                    static_model_name = list(part.external_identifications.values())[0]
                test_series = stored_entities_df.findall(
                    static_model_name[0][1:]
                ).dropna()

                mask = test_series.astype("str").str.len() > 2
                mask_index = mask[mask].index.to_list()
                storages_to_correct.extend(mask_index)
                part_index_dict[part] = ("stored_entities", mask_index)

            objects_to_consider = {
                (class_name, name): object_
                for (class_name, name), object_ in self.resource_objects.items()
                if (class_name, name) in storages_to_correct
            }
            new_objects = self.object_instantiation.change_attributes(
                objects_to_consider,
                self.correction_parts_dict,
                attributes_to_change=part_index_dict,
            )
            self.resource_objects.update(new_objects)

        if self.corrected_factory_dict:
            # handle duplications - only for the existing objects possible - not for the function calls
            possibly_relevant_dfs = [
                self.resource_df,
                self.time_df,
                self.parts_df,
                self.process_df,
            ]
            new_objects = self.object_instantiation.change_attributes(
                self.resource_objects, self.corrected_factory_dict
            )
            self.resource_objects.update(new_objects)

    def create_digital_twin(self):
        """create the digital_twin model object"""

        plant = self.get_plant_digital_twin()
        parts = self.get_parts_digital_twin()

        allowed_key_names = [
            "StationaryResource",
            "Storage",
            "WorkStation",
            "Warehouse",
            "ConveyorBelt",
            "PassiveMovingResource",
            "ActiveMovingResource",
            "NonStationaryResource",
        ]
        objects_mapped_to_entity_type_resources = convert_tuple_keys_to_nested_dict(
            self.resource_objects, allowed_key_names=allowed_key_names
        )

        stationary_resources = self.get_stationary_resources_digital_twin(
            objects_mapped_to_entity_type_resources
        )
        passive_moving_resources = self.get_passive_moving_resources_digital_twin(
            objects_mapped_to_entity_type_resources
        )
        active_moving_resources = self.get_active_moving_resources_digital_twin(
            objects_mapped_to_entity_type_resources
        )

        processes = self.get_processes()
        order_pool = self.get_order_pool_digital_twin()
        process_executions = []
        entity_types = self.get_entity_types_digital_twin()

        allowed_key_names_etn = ["EntityTransformationNode"]
        objects_mapped_to_entity_type = convert_tuple_keys_to_nested_dict(
            self.process_objects, allowed_key_names=allowed_key_names_etn
        )
        entity_transformation_nodes = self.get_part_transformation_nodes(
            objects_mapped_to_entity_type
        )

        customer_base = self.get_customers_digital_twin()
        features = list(self.features.values())
        feature_clusters = self.get_feature_clusters_digital_twin()

        digital_twin_state_model = StateModel(
            plant=plant,
            parts=parts,
            obstacles=[],
            stationary_resources=stationary_resources,
            passive_moving_resources=passive_moving_resources,
            active_moving_resources=active_moving_resources,
            processes=processes,
            order_pool=order_pool,
            process_executions=process_executions,
            entity_types=entity_types,
            entity_transformation_nodes=entity_transformation_nodes,
            customer_base=customer_base,
            features=features,
            feature_clusters=feature_clusters,
        )
        self.digital_twin = {"digital_twin": digital_twin_state_model}

    def _deposit_digital_twin_in_process_models(self):
        state_model = self.get_state_model()
        for _, process_model in self.process_model_objects.items():
            if DTModelLearningExtension is not None:
                if isinstance(process_model, DTModelLearningExtension):
                    process_model.set_digital_twin_model(digital_twin_model=state_model)

    # ==== digital_twin_specific_methods ===============================================================================

    def get_plant_digital_twin(self):
        """return a plant object"""
        if self.plant:
            plant = list(self.plant.values())[0]
        else:
            plant = None
        return plant

    def get_stationary_resources_digital_twin(self, objects_mapped_to_entity_type):
        """return all stationary_resources"""
        # plant_sheet of the Excel file

        stationary_resources = self.finalize_input_params_factory(
            key_name="StationaryResource", factory_dict=objects_mapped_to_entity_type
        )
        storages = self.finalize_input_params_factory(
            key_name="Storage", factory_dict=objects_mapped_to_entity_type
        )
        work_stations = self.finalize_input_params_factory(
            key_name="WorkStation", factory_dict=objects_mapped_to_entity_type
        )
        warehouses = self.finalize_input_params_factory(
            key_name="Warehouse", factory_dict=objects_mapped_to_entity_type
        )
        conveyor_belts = self.finalize_input_params_factory(
            key_name="ConveyorBelt", factory_dict=objects_mapped_to_entity_type
        )
        stationary_resources_all = (
            stationary_resources
            | storages
            | work_stations
            | warehouses
            | conveyor_belts
        )

        return stationary_resources_all

    def get_passive_moving_resources_digital_twin(self, factory):
        """return all passive_moving_resources"""

        passive_moving_resources = self.finalize_input_params_factory(
            key_name="PassiveMovingResource", factory_dict=factory
        )

        return passive_moving_resources

    def get_active_moving_resources_digital_twin(self, factory):

        active_moving_resources = self.finalize_input_params_factory(
            key_name="ActiveMovingResource", factory_dict=factory
        )
        return active_moving_resources

    def get_parts_digital_twin(self):
        entity_type_part_match = {}
        for part in list(self.parts.values()):
            if part.entity_type in entity_type_part_match:
                entity_type_part_match[part.entity_type].append(part)
            else:
                entity_type_part_match[part.entity_type] = [part]

        return entity_type_part_match

    def get_part_transformation_nodes(self, objects_mapped_to_entity_type):
        if "EntityTransformationNode" in objects_mapped_to_entity_type:
            part_transformation_nodes = list(
                objects_mapped_to_entity_type["EntityTransformationNode"].values()
            )
        else:
            part_transformation_nodes = []
        return part_transformation_nodes

    def get_entity_types_digital_twin(self):
        return list(self.entity_types.values())

    def get_order_pool_digital_twin(self):
        # orders
        order_pool = list(self.orders.values())
        return order_pool

    def get_customers_digital_twin(self):
        return list(self.customer_objects.values())

    def get_feature_clusters_digital_twin(self):
        feature_cluster_dict = {}
        for feature_cluster in list(self.feature_clusters.values()):
            feature_cluster_dict.setdefault(feature_cluster.product_class, []).append(
                feature_cluster
            )
        return feature_cluster_dict

    def finalize_input_params_factory(self, key_name, factory_dict):
        """
        Convert the factory dict to a dict needed for the digital twin

        Parameters
        ----------
        key_name: Object name (e.g. "Stationary Resources")
        factory_dict: {key_name: list[object regarding key_name]}

        Returns
        -------
        a dict with the resource_objects and their respective elements in a list as key {entity_type: [resources]}
        """

        # early termination
        if key_name not in factory_dict.keys():
            return {}

        # create a dict {entity_type: [resources]}
        new_dict = defaultdict(list)
        for val in list(factory_dict[key_name].values()):
            new_dict[val.entity_type].append(val)
        return new_dict

    # ==== get_objects =================================================================================================

    def get_processes(self):
        all_processes = {}
        all_processes[ValueAddedProcess] = list(self.value_added_processes.values())
        all_processes[Process] = list(self.processes.values())
        return all_processes

    def get_state_model(self) -> StateModel:
        return self.digital_twin["digital_twin"]

    def to_pickle(self, path=None):
        self.next_id = DigitalTwinObject.next_id
        if path is None:
            path = self.path.__str__().split(".")[0] + ".pkl"

        with open(path, "wb") as outp:
            pickle.dump(self, outp, pickle.HIGHEST_PROTOCOL)

    @classmethod
    def from_pickle(cls, digital_twin_pickle_path):
        digital_twin_objects = load_from_pickle(digital_twin_pickle_path)

        # needed because the class attributes are not stored by the pickle object
        DigitalTwinObject.next_id = digital_twin_objects.next_id
        return digital_twin_objects
