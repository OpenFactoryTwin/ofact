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

The file is used to instantiate the state model objects from persistence.

@contact persons: Adrian Freiter
"""
# This file was developed with AI assistance.

# Imports Part 1: Standard Imports
from __future__ import annotations

import json
from typing import TYPE_CHECKING
import ast

# Imports Part 2: PIP Imports
import numpy as np

# Imports Part 3: Project Imports
from ofact.helpers import Singleton, timestamp_to_datetime
from ofact.twin.state_model.basic_elements import (
    DigitalTwinObject,
    DynamicAttributes,
    SingleObjectAttributeChangeTracker,
    ListAttributeChangeTracker,
    DynamicAttributeChangeTracking,
    DomainSpecificAttributes,
    ProcessExecutionTypes,
    list_attribute_change_tracker_data_type,
    single_object_attribute_change_tracker_data_type,
)
from ofact.twin.state_model.entities import (
    Plant,
    EntityType,
    PartType,
    Part,
    Resource,
    StationaryResource,
    Storage,
    WorkStation,
    Warehouse,
    ActiveMovingResource,
    PassiveMovingResource,
    ConveyorBelt,
    PhysicalBody,
    StoragePlaces,
)
from ofact.twin.state_model.resource_models import (
    ResourceFailureModel,
    ResourceFailureController,
)
from ofact.twin.state_model.model import StateModel
from ofact.twin.state_model.probabilities import (
    NormalDistribution,
    SingleValueDistribution,
    BernoulliDistribution,
)
from ofact.twin.state_model.process_models import (
    EntityTransformationNode,
    TransformationModel,
    ResourceGroup,
    ResourceModel,
    ProcessTimeModel,
    QualityModel,
    TransitionModel,
    SimpleSingleValueDistributedProcessTimeModel,
    SimpleNormalDistributedProcessTimeModel,
    SimpleBernoulliDistributedQualityModel,
)

try:
    from ofact.twin.model_learning.process_models_advanced import (
        AdvancedProcessTimeModel,
    )
except ModuleNotFoundError:
    AdvancedProcessTimeModel = None
try:
    from projects.dbs.env.auto_model_generation import (
        ProcessLeadTimeSampleExtraction,
        ProcessLeadTimeLearningDataset,
        RandomForestRegression,
    )
    # ToDo: Random Forest
except ModuleNotFoundError:
    ProcessLeadTimeSampleExtraction = None
    ProcessLeadTimeLearningDataset = None
    RandomForestRegression = None

from ofact.twin.state_model.processes import (
    Process,
    ValueAddedProcess,
    ProcessExecution,
    ProcessTimeController,
    TransitionController,
    QualityController,
    ResourceController,
    TransformationController,
)
from ofact.twin.state_model.sales import Customer, FeatureCluster, Feature, Order
from ofact.twin.state_model.seralized_model import SerializedStateModel
from ofact.twin.state_model.time import AvailabilityPlan, AvailabilityPlanConveyorBelt
from ofact.twin.repository_services.deserialization.twin_mapping import resolve_class

if TYPE_CHECKING:
    pass

# must be imported
change_trackers = [SingleObjectAttributeChangeTracker, ListAttributeChangeTracker]
controller = [
    ProcessTimeController,
    TransitionController,
    QualityController,
    ResourceController,
    TransformationController,
    ResourceFailureController,
]
storage_places_ = StoragePlaces
models = [
    TransformationModel,
    ResourceGroup,
    ResourceModel,
    ProcessTimeModel,
    QualityModel,
    TransitionModel,
    SimpleSingleValueDistributedProcessTimeModel,
    SimpleNormalDistributedProcessTimeModel,
    SimpleBernoulliDistributedQualityModel,
    ResourceFailureModel,
]


def ref_id(reference: str) -> int:
    """'id.42' → 42. Replace eval(x) everywhere."""
    return int(reference.split("id.")[1])  # ToDo


def _parse_sm_value(value) -> list | dict:
    """
    Save usage for eval(eval(x)).
    Covers: already parsed objects, simple- und doubled-coded Strings.
    """
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
        if isinstance(parsed, str):
            return ast.literal_eval(parsed)
        return parsed
    raise TypeError(f"Unexpected type: {type(value)}")


def _get_object_instantiated(object_dict):
    if object_dict is None:
        object_ = None
        return object_
    elif not isinstance(object_dict, dict):
        object_ = object_dict
        return object_

    object_type = resolve_class(object_dict.pop("object_type"))
    instantiated_object = object_type.from_dict(object_dict)

    if hasattr(instantiated_object, "dynamic_attributes"):
        if isinstance(instantiated_object.dynamic_attributes, dict):
            dynamic_attributes: DynamicAttributes = DynamicAttributes.from_dict(
                instantiated_object.dynamic_attributes
            )
            instantiated_object.dynamic_attributes = dynamic_attributes

    if hasattr(instantiated_object, "_domain_specific_attributes"):
        if (
            isinstance(instantiated_object._domain_specific_attributes, dict)
            and instantiated_object._domain_specific_attributes
        ):
            domain_specific_attributes: dict = (
                instantiated_object._domain_specific_attributes
            )
            del domain_specific_attributes["object_type"]
            if "version" in domain_specific_attributes:
                del domain_specific_attributes["version"]

            domain_specific_attributes: DomainSpecificAttributes = (
                DomainSpecificAttributes.from_dict(domain_specific_attributes)
            )
            instantiated_object._domain_specific_attributes = domain_specific_attributes

    return instantiated_object


def _get_feature_instantiated(feature_light):
    object_type = resolve_class(
        feature_light["selection_probability_distribution"].pop("object_type")
    )
    feature_light["selection_probability_distribution"] = object_type.from_dict(
        feature_light["selection_probability_distribution"]
    )
    feature_object = _get_object_instantiated(feature_light)
    return feature_object


def _get_availability_plan_instantiated(availability_plan_dict):
    availability_plan_dict["_time_schedule"]["Start"] = [
        np.datetime64(int(t), "ns")
        for t in availability_plan_dict["_time_schedule"]["Start"]
    ]
    availability_plan_dict["_time_schedule"]["End"] = [
        np.datetime64(int(t), "ns")
        for t in availability_plan_dict["_time_schedule"]["End"]
    ]

    time_schedule_entries = list(availability_plan_dict["_time_schedule"].values())
    availability_plan_dict["_time_schedule"] = np.array(
        [tuple(e) for e in np.array(time_schedule_entries).T],
        dtype=AvailabilityPlan.time_schedule_data_type,
    )
    availability_plan = _get_object_instantiated(availability_plan_dict)
    return availability_plan


def _get_process_execution_instantiated(
    process_execution_dict, processes, resources, parts, entity_transformation_nodes
):
    number = ref_id(process_execution_dict["process"])
    process_execution_dict["process"] = processes[number]

    entities = parts | resources
    process_execution_dict["_parts_involved"] = [
        _get_entities_used_tuple(part_tuple, entities, entity_transformation_nodes)
        for part_tuple in process_execution_dict["_parts_involved"]
    ]
    process_execution_dict["_resources_used"] = [
        _get_entities_used_tuple(
            resource_used_tuple, entities, entity_transformation_nodes
        )
        for resource_used_tuple in process_execution_dict["_resources_used"]
    ]
    process_execution_dict |= {"etn_specification": False}
    light_process_execution = _get_object_instantiated(process_execution_dict)

    return light_process_execution


def _get_entities_used_tuple(
    entities_used_tuple_light, available_entities, entity_transformation_nodes
):
    entity_used = available_entities[ref_id(entities_used_tuple_light[0])]

    if len(entities_used_tuple_light) > 1:
        entity_transformation_node = entity_transformation_nodes[
            ref_id(entities_used_tuple_light[1])
        ]
        entity_used_tuple = (entity_used, entity_transformation_node)

    else:
        entity_used_tuple = (entity_used,)

    return entity_used_tuple


# dynamic_state_model.py
_CONTROLLER_MODEL_KEY_MAP = {
    "_process_time_model": "process_time_model",
    "_quality_model": "quality_model",
    "_transition_model": "transition_model",
    "_transformation_model": "transformation_model",
    "_resource_model": "resource_model",
}


def _get_process_controller_instantiated(process_controllers_list, process_models):
    process_controllers = {}
    for ctrl in process_controllers_list:
        model_attr = next((k for k in _CONTROLLER_MODEL_KEY_MAP if k in ctrl), None)
        if model_attr is None:
            raise ValueError(
                f"Controller {ctrl.get('identification')!r} hat kein bekanntes Modell-Attribut. "
                f"Bekannte Keys: {list(_CONTROLLER_MODEL_KEY_MAP)}"
            )
        kwarg_name = _CONTROLLER_MODEL_KEY_MAP[model_attr]
        ctrl_cls = resolve_class(ctrl["object_type"])

        process_controllers[ctrl["identification"]] = ctrl_cls(
            identification=ctrl["identification"],
            external_identifications=ctrl["external_identifications"],
            domain_specific_attributes=ctrl["_domain_specific_attributes"],
            **{kwarg_name: process_models[ref_id(ctrl[model_attr])]},
        )
    return process_controllers


def _instantiate_resource_failure_model(model_dict: dict) -> ResourceFailureModel:
    """Inline-Deserialisation of MTTF/MTTR-Distributions."""
    for attr_key, init_key in (
        ("_mean_time_to_failure", "mean_time_to_failure"),
        ("_mean_time_to_repair", "mean_time_to_repair"),
    ):
        dist = model_dict.pop(attr_key, None)
        if isinstance(dist, dict):
            dist_cls = resolve_class(dist.pop("object_type"))
            model_dict[init_key] = dist_cls.from_dict(dist)
    model = _get_object_instantiated(model_dict)
    # from_dict copies the dict entries into the instance __dict__;
    # the init keys above would mirror the live distributions next to the
    # private attributes, and a save would write them as object repr
    for init_key in ("mean_time_to_failure", "mean_time_to_repair"):
        model.__dict__.pop(init_key, None)
    return model


def _instantiate_resource_failure_controllers(
    ctrl_list: list[dict],
    resource_failure_models: dict[int, ResourceFailureModel],
) -> dict[int, ResourceFailureController]:
    controllers = {}
    for ctrl in ctrl_list:
        ctrl_cls = resolve_class(ctrl["object_type"])
        model_id = ref_id(ctrl["_resource_failure_model"])
        ctrl_id = ctrl["identification"]
        controllers[ctrl_id] = ctrl_cls(
            identification=ctrl_id,
            external_identifications=ctrl.get("external_identifications", {}),
            domain_specific_attributes=ctrl.get("_domain_specific_attributes"),
            resource_failure_model=resource_failure_models[model_id],
        )
    return controllers


_ORDER_TIMESTAMP_FIELDS = (
    "order_date",
    "release_date_planned",
    "release_date_actual",
    "start_time_planned",
    "start_time_actual",
    "end_time_planned",
    "end_time_actual",
    "delivery_date_requested",
    "delivery_date_actual",
    "delivery_date_planned",
)


def _convert_int_timestamps(obj, fields: tuple) -> None:
    """Convert all Int-Timestamps of an object to datetime."""
    for field in fields:
        if isinstance(getattr(obj, field, None), int):
            setattr(obj, field, timestamp_to_datetime(getattr(obj, field)))


def _get_times(time_stamp):
    return timestamp_to_datetime(time_stamp)


def _get_timestamps(time_stamp):
    if time_stamp == -1:
        return np.nan

    return np.datetime64(int(time_stamp * 1e9), "ns")


v_get_times = np.vectorize(_get_times, otypes=[np.datetime64])
v_get_timestamps = np.vectorize(_get_timestamps, otypes=[np.datetime64])


class DynamicStateModelDeserialization(metaclass=Singleton):
    __metaclass__ = Singleton

    def __init__(self, db=None):
        """
        Deserializes the dynamic state model

        Parameters
        ----------
        db: StateModelDB
            StateModelDB object
        """

        self.db = db

        self.state_model = None
        self.all_objects = {}

        self.v_get_object_by_id = np.vectorize(self.get_object_by_id, otypes=[object])

    def get_state_model(self, state_model_dict: dict) -> StateModel:
        """
        Main method of the class to deserialize the state model

        Parameters
        ----------
        state_model_dict: dict
            state model dictionary of the serialized state model

        Returns
        -------
        state_model: StateModel
            state model
        """
        self.all_objects = {}

        next_id = int(eval(state_model_dict["next_id"]))
        DigitalTwinObject.next_id = next_id

        (
            all_objects,
            entity_types,
            plant,
            parts,
            obstacles,
            storages,
            other_stationary_resources,
            passive_moving_resources,
            active_moving_resources,
            entity_transformation_nodes,
            processes,
            process_executions,
            order_pool,
            customer_base,
            features,
            feature_clusters,
            resource_group,
        ) = self._instantiate_objects_from_key_value(state_model_dict)

        (
            entity_types,
            plant,
            parts,
            obstacles,
            stationary_resources,
            passive_moving_resources,
            active_moving_resources,
            entity_transformation_nodes,
            processes,
            process_executions,
            order_pool,
            customer_base,
            features,
            feature_clusters,
        ) = self._fill_objects_from_key_value(
            all_objects,
            entity_types,
            plant,
            parts,
            obstacles,
            storages,
            other_stationary_resources,
            passive_moving_resources,
            active_moving_resources,
            entity_transformation_nodes,
            processes,
            process_executions,
            order_pool,
            customer_base,
            features,
            feature_clusters,
            resource_group,
        )

        self.state_model = self.create_state_model(
            entity_types,
            plant,
            parts,
            obstacles,
            stationary_resources,
            passive_moving_resources,
            active_moving_resources,
            entity_transformation_nodes,
            processes,
            process_executions,
            order_pool,
            customer_base,
            features,
            feature_clusters,
        )

        return self.state_model

    def _instantiate_objects_from_key_value(self, sorted_elements):

        entity_types = self._parse_object_list(sorted_elements, "entity_types")
        entity_types: dict[str, EntityType | PartType]

        if "plant" in sorted_elements:
            list_plant = _parse_sm_value(sorted_elements["plant"])
            plant = {list_plant["identification"]: _get_object_instantiated(list_plant)}
            plant: dict[str, Plant]
        else:
            plant = {}

        parts = self._parse_object_list(sorted_elements, "parts")

        availability_plans = self._parse_object_list(
            sorted_elements, "availability_plans", _get_availability_plan_instantiated
        )

        # ToDo: how to handle
        obstacles = self._parse_object_list(sorted_elements, "obstacles")

        storages = {}
        if "stationary_resources" in sorted_elements:
            stationary_resources_list = _parse_sm_value(
                sorted_elements["stationary_resources"]
            )
            # firstly all storages
            storages = {
                sr_light["identification"]: self._get_resource_instantiated(
                    sr_light, availability_plans
                )
                for sr_light in stationary_resources_list
                if sr_light["object_type"] == "Storage"
            }
            other_stationary_resources = {
                sr_light[
                    "identification"
                ]: self._get_resource_with_storage_instantiated(
                    sr_light, availability_plans, storages
                )
                for sr_light in stationary_resources_list
                if "object_type" in sr_light
            }
            stationary_resources = other_stationary_resources | storages
            stationary_resources: dict[
                str, ConveyorBelt | Storage | WorkStation | Warehouse
            ]
        else:
            other_stationary_resources = {}
            stationary_resources = {}

        if "passive_moving_resources" in sorted_elements:
            passive_moving_resources_list = _parse_sm_value(
                sorted_elements["passive_moving_resources"]
            )
            passive_moving_resources = {
                pmr_light[
                    "identification"
                ]: self._get_resource_with_storage_instantiated(
                    pmr_light, availability_plans, storages
                )
                for pmr_light in passive_moving_resources_list
            }

        else:
            passive_moving_resources = {}

        if "active_moving_resources" in sorted_elements:
            active_moving_resource_list = _parse_sm_value(
                sorted_elements["active_moving_resources"]
            )
            active_moving_resources = {
                amr_light[
                    "identification"
                ]: self._get_active_moving_resource_instantiated(
                    amr_light, availability_plans, storages
                )
                for amr_light in active_moving_resource_list
            }
        else:
            active_moving_resources = {}

        resources = (
            stationary_resources | passive_moving_resources | active_moving_resources
        )

        entity_transformation_nodes = self._parse_object_list(
            sorted_elements,
            "entity_transformation_nodes",
            self._get_entity_transformation_node_object_instantiated,
        )

        if "process_models" in sorted_elements:
            process_models_list = _parse_sm_value(sorted_elements["process_models"])
            process_models = self._get_process_model_instantiated(process_models_list)
        else:
            process_models = {}

        if "process_controllers" in sorted_elements:
            process_controllers_list = _parse_sm_value(
                sorted_elements["process_controllers"]
            )
            process_controllers = _get_process_controller_instantiated(
                process_controllers_list, process_models
            )
        else:
            process_controllers = {}

        # the serialization writes the StateModel attributes resource_models / -controllers
        resource_failure_models = self._parse_object_list(
            sorted_elements,
            "resource_models",
            _instantiate_resource_failure_model,
        )

        if "resource_controllers" in sorted_elements:
            rfc_list = _parse_sm_value(sorted_elements["resource_controllers"])
            resource_failure_controllers = _instantiate_resource_failure_controllers(
                rfc_list, resource_failure_models
            )
        else:
            resource_failure_controllers = {}

        if "processes" in sorted_elements:
            process_list = _parse_sm_value(sorted_elements["processes"])

            processes = self._create_processes(process_list, process_controllers)
        else:
            processes = {}

        if "process_executions" in sorted_elements:
            process_executions_list = _parse_sm_value(
                sorted_elements["process_executions"]
            )
            process_executions = {
                pe["identification"]: _get_process_execution_instantiated(
                    pe,
                    processes=processes,
                    parts=parts,
                    resources=resources,
                    entity_transformation_nodes=entity_transformation_nodes,
                )
                for pe in process_executions_list
            }
        else:
            process_executions = {}

        order_pool = self._parse_object_list(sorted_elements, "order_pool")

        customer_base = self._parse_object_list(sorted_elements, "customer_base")

        features = self._parse_object_list(
            sorted_elements, "features", _get_feature_instantiated
        )

        feature_clusters = self._parse_object_list(sorted_elements, "feature_clusters")

        resource_groups = self._parse_object_list(sorted_elements, "resource_groups")

        physical_bodies = self._parse_object_list(sorted_elements, "physical_bodies")

        all_objects = (
            entity_types
            | plant
            | parts
            | obstacles
            | stationary_resources
            | passive_moving_resources
            | active_moving_resources
            | entity_transformation_nodes
            | processes
            | process_executions
            | order_pool
            | customer_base
            | features
            | feature_clusters
            | resource_groups
            | availability_plans
            | physical_bodies
            | resource_failure_models
            | resource_failure_controllers
        )
        self.all_objects |= all_objects

        return (
            all_objects,
            entity_types,
            plant,
            parts,
            obstacles,
            storages,
            other_stationary_resources,
            passive_moving_resources,
            active_moving_resources,
            entity_transformation_nodes,
            processes,
            process_executions,
            order_pool,
            customer_base,
            features,
            feature_clusters,
            resource_groups,
        )

    def _parse_object_list(
        self, sorted_elements: dict, key: str, instantiator=None
    ) -> dict:
        """
        Parse sorted_elements[key] → {identification: object}.
        Returns {} back if key is missing.
        """
        if key not in sorted_elements:
            return {}
        items = _parse_sm_value(sorted_elements[key])
        if not isinstance(items, list):
            items = [items]
        fn = instantiator or _get_object_instantiated
        return {item["identification"]: fn(item) for item in items}

    def _get_process_model_instantiated(self, process_models_list):
        process_models = {}
        for model_list in process_models_list:
            for model in process_models_list[model_list]:
                model_object_type = resolve_class(model.pop("object_type"))
                if "prediction_model_class" in model:
                    model["prediction_model_class"] = resolve_class(
                        model["prediction_model_class"]
                    )
                if "dataset_class" in model:
                    model["dataset_class"] = eval(model["dataset_class"])
                if "sample_extraction_class" in model:
                    model["sample_extraction_class"] = eval(
                        model["sample_extraction_class"]
                    )
                process_models[model["identification"]] = model_object_type.from_dict(
                    model
                )
        return process_models

    def _get_resource_with_storage_instantiated(
        self, light_object, availability_plans, storages
    ):

        object_ = self._get_resource_instantiated(light_object, availability_plans)

        # only for a short time - set after all storages are available
        if "buffer_stations" in light_object:
            buffer_stations = {
                None: [
                    storages[int(bs.split("id.")[1])]
                    for bs in set(light_object["buffer_stations"])
                ]
            }
            object_._buffer_stations = StoragePlaces(
                buffer_stations,
                name=object_.name,
                capacity=light_object["capacity"],
                situated_in=object_,
            )
        elif "storage_places" in light_object:
            storage_places = {
                None: [
                    storages[int(bs.split("id.")[1])]
                    for bs in set(light_object["storage_places"])
                ]
            }  # Should be adapted later
            object_._storage_places = StoragePlaces(
                storage_places,
                name=object_.name,
                capacity=light_object["capacity"],
                situated_in=object_,
            )

        return object_

    def _get_active_moving_resource_instantiated(
        self, amr_light, availability_plans, storages
    ):
        """Instantiate an ActiveMovingResource and rebuild its speed.

        A speed is a float or a ProbabilityDistribution (ADR 0040); the
        stored dict form of a distribution is rebuilt into the object.
        """
        if isinstance(amr_light.get("speed"), dict):
            dist = dict(amr_light["speed"])
            dist_cls = resolve_class(dist.pop("object_type"))
            amr_light["speed"] = dist_cls.from_dict(dist)

        return self._get_resource_with_storage_instantiated(
            amr_light, availability_plans, storages
        )

    def _get_resource_instantiated(self, light_object, availability_plans):
        object_ = _get_object_instantiated(light_object)
        if object_ is None:
            return object_

        if hasattr(object_, "physical_body"):
            if not type(object_.physical_body) == str:
                object_.physical_body: PhysicalBody = _get_object_instantiated(
                    object_.physical_body
                )

        if hasattr(object_, "_availability_plan"):
            if not object_._availability_plan:
                return object_

            availability_plan = availability_plans[
                int(object_.availability_plan.split("id.")[1])
            ]
            object_._availability_plan: (
                AvailabilityPlan | AvailabilityPlanConveyorBelt
            ) = availability_plan

        return object_

    def _get_entity_transformation_node_object_instantiated(self, light_object):
        if light_object is not None:
            transformation_type = vars(EntityTransformationNode.TransformationTypes)[
                light_object["transformation_type"].split(".")[2]
            ]
            io_behaviour = vars(EntityTransformationNode.IoBehaviours)[
                light_object["io_behaviour"].split(".")[2]
            ]
            light_object["transformation_type"] = transformation_type
            light_object["io_behaviour"] = io_behaviour
            light_object = _get_object_instantiated(light_object)
        else:
            light_object = None

        return light_object

    def _create_processes(self, processes, controller):

        processes_dict = {}
        for pro in processes:
            process = self._get_process_instantiated(pro, controller)
            processes_dict[process.identification] = process

        return processes_dict

    def _get_process_instantiated(self, pro, controller):
        process = _get_object_instantiated(pro)
        process.lead_time_controller = controller[ref_id(process.lead_time_controller)]
        process.quality_controller = controller[ref_id(process.quality_controller)]
        process.transition_controller = controller[
            ref_id(process.transition_controller)
        ]
        process.transformation_controller = controller[
            ref_id(process.transformation_controller)
        ]
        process.resource_controller = controller[ref_id(process.resource_controller)]

        return process

    def _fill_objects_from_key_value(
        self,
        all_objects,
        entity_types,
        plants,
        parts,
        obstacles,
        storages,
        other_stationary_resources,
        passive_moving_resources,
        active_moving_resources,
        entity_transformation_nodes,
        processes,
        process_executions,
        order_pool,
        customer_base,
        features,
        feature_clusters,
        resource_groups,
    ):
        entity_types = {
            entity_type_id: self._update_entity_type(entity_type)
            for entity_type_id, entity_type in entity_types.items()
        }

        if plants:
            for id_, plant in plants.items():
                if not plant.work_calendar == None:
                    plant = self._update_plant(list(plant)[0])
        else:
            plant = None

        entity_type_parts: dict[EntityType, list[Part]] = {}
        for part in list(parts.values()):
            part_updated = self._update_part(part)
            entity_type_parts.setdefault(part_updated.entity_type, []).append(
                part_updated
            )
        parts = entity_type_parts

        obstacles: list[Resource] = [
            self._update_resource(obstacle) for obstacle in list(obstacles.values())
        ]

        entity_type_stationary_resources: dict[
            EntityType, list[StationaryResource]
        ] = {}
        for stationary_resource in list(storages.values()):
            updated_stationary_resource = self._update_stationary_resource(
                stationary_resource
            )
            entity_type_stationary_resources.setdefault(
                updated_stationary_resource.entity_type, []
            ).append(updated_stationary_resource)
        for stationary_resource in list(other_stationary_resources.values()):
            updated_stationary_resource = self._update_stationary_resource(
                stationary_resource
            )
            entity_type_stationary_resources.setdefault(
                updated_stationary_resource.entity_type, []
            ).append(updated_stationary_resource)
        stationary_resources = entity_type_stationary_resources

        entity_type_passive_moving_resources: dict[
            EntityType, list[PassiveMovingResource]
        ] = {}
        for pmr in list(passive_moving_resources.values()):
            pmr_updated = self._update_non_stationary_resource(pmr)
            entity_type_passive_moving_resources.setdefault(
                pmr_updated.entity_type, []
            ).append(pmr_updated)
        passive_moving_resources = entity_type_passive_moving_resources

        entity_type_active_moving_resources: dict[
            EntityType, list[ActiveMovingResource]
        ] = {}
        for amr in list(active_moving_resources.values()):
            amr_updated = self._update_non_stationary_resource(amr)
            entity_type_active_moving_resources.setdefault(
                amr_updated.entity_type, []
            ).append(amr_updated)
        active_moving_resources = entity_type_active_moving_resources

        entity_transformation_nodes_dict = {
            etn.identification: self._update_entity_transformation_node(etn)
            for etn in list(entity_transformation_nodes.values())
        }
        resource_groups = {
            rg.identification: self.update_resource_group(rg)
            for rg in list(resource_groups.values())
        }
        processes_lst = list(processes.values())
        self._update_process_models(
            processes_lst,
            resource_groups,
            entity_types,
            all_objects,
            entity_transformation_nodes_dict,
        )
        entity_transformation_nodes = list(entity_transformation_nodes_dict.values())
        processes_dict: dict[Process | ValueAddedProcess, list[Process]] = {}
        for process in processes_lst:
            processes_dict.setdefault(process.__class__, []).append(
                self._update_process(process)
            )

        process_executions: list[ProcessExecution] = [
            self._update_process_execution(pe)
            for pe in list(process_executions.values())
        ]
        order_pool: list[Order] = [
            self._update_order(order) for order in list(order_pool.values())
        ]
        customer_base: list[Customer] = [
            self._update_customer(customer) for customer in list(customer_base.values())
        ]
        features: list[Feature] = [
            self._update_feature(feature) for feature in list(features.values())
        ]
        feature_clusters_dict: dict[EntityType | PartType, list[FeatureCluster]] = {}
        for feature_cluster in list(feature_clusters.values()):
            feature_clusters_dict.setdefault(feature_cluster.product_class, []).append(
                feature_cluster
            )

        return (
            list(entity_types.values()),
            plant,
            parts,
            obstacles,
            stationary_resources,
            passive_moving_resources,
            active_moving_resources,
            entity_transformation_nodes,
            processes_dict,
            process_executions,
            order_pool,
            customer_base,
            features,
            feature_clusters_dict,
        )

    def _update_entity_type(self, entity_type):

        if entity_type.super_entity_type is not None:
            entity_type.super_entity_type = self.all_objects[
                ref_id(entity_type.super_entity_type)
            ]

        return entity_type

    def _update_plant(self, plant):

        if plant.work_calendar is not None:
            plant.work_calendar = self.all_objects[ref_id(plant.work_calendar)]

        return plant

    def _update_part(self, part):

        part = self._update_entity(part)

        if part.part_of is not None:
            part.part_of = self.all_objects[ref_id(part.part_of)]
        if len(part.parts) > 0:
            part.parts = [self.all_objects[ref_id(part_)] for part_ in part.parts]
        return part

    def _update_entity(self, entity):

        if entity.entity_type is not None:
            entity.entity_type = self.all_objects[ref_id(entity.entity_type)]
        if entity.situated_in is not None:
            try:
                entity.situated_in = self.all_objects[ref_id(entity.situated_in)]
            except:
                print("Entity Dict:", entity.situated_in)
                try:
                    print(entity)
                except:
                    pass
        entity.dynamic_attributes = self._update_dynamic_attributes(
            entity.dynamic_attributes
        )

        return entity

    def _update_dynamic_attributes(self, object_):
        # where are the dynamic attributes needed ...?
        if object_.attributes is not None:
            if not isinstance(
                list(object_.attributes.values())[0], DynamicAttributeChangeTracking
            ):
                object_.attributes = {
                    attr_name: self._get_dynamic_attribute_value(dynamic_array)
                    for attr_name, dynamic_array in object_.attributes.items()
                }

                object_.time_stamps = v_get_times(object_.time_stamps).tolist()
                object_.latest_requested_version = timestamp_to_datetime(
                    object_.latest_requested_version
                )

        return object_

    def _get_dynamic_attribute_value(self, dynamic_attribute_value):

        dynamic_attribute_value["recent_changes"] = self._get_changes(
            dynamic_attribute_value["recent_changes"]
        )
        dynamic_attribute_value["distant_past_changes"] = self._get_changes(
            dynamic_attribute_value["distant_past_changes"]
        )

        dynamic_change_tracking = DynamicAttributeChangeTracking.from_serialization(
            attribute_dict=dynamic_attribute_value
        )
        return dynamic_change_tracking

    def _get_changes(self, dynamic_attribute_change_tracker):
        if len(dynamic_attribute_change_tracker["Value"]) != 0:
            if (
                "id." in dynamic_attribute_change_tracker["Value"][0]
            ):  # ToDo: it is not always the right solution
                dynamic_attribute_change_tracker["Value"] = self.v_get_object_by_id(
                    dynamic_attribute_change_tracker["Value"]
                )

            dynamic_attribute_change_tracker["ProcessExecution"] = (
                self.v_get_object_by_id(
                    dynamic_attribute_change_tracker["ProcessExecution"]
                )
            )

            dynamic_attribute_change_tracker["Timestamp"] = v_get_timestamps(
                dynamic_attribute_change_tracker["Timestamp"]
            )

            dynamic_attribute_change_tracker[
                dynamic_attribute_change_tracker != dynamic_attribute_change_tracker
            ] = None

        if "ChangeType" in dynamic_attribute_change_tracker:
            dtype_ = list_attribute_change_tracker_data_type
        else:
            dtype_ = single_object_attribute_change_tracker_data_type

        if False in dynamic_attribute_change_tracker:
            del dynamic_attribute_change_tracker[False]  # ToDo: Why

        changes = np.array(
            list(zip(*list(dynamic_attribute_change_tracker.values()))), dtype=dtype_
        )

        return changes

    def _update_resource(self, resource):

        resource = self._update_entity(resource)

        resource.physical_body = self._update_physical_body(resource.physical_body)
        # resource.availability_plan = self._update_availability_plan(resource.availability_plan)

        if resource.plant is not None:
            resource.plant = self.all_objects[ref_id(resource.plant)]
        return resource

    def _update_physical_body(self, physical_body):

        physical_body = self.all_objects[ref_id(physical_body)]
        physical_body.dynamic_attributes = self._update_dynamic_attributes(
            physical_body.dynamic_attributes
        )

        return physical_body

    def _update_stationary_resource(self, stationary_resource):

        stationary_resource = self._update_resource(stationary_resource)
        model_object_type = resolve_class(
            stationary_resource.efficiency.pop("object_type")
        )
        stationary_resource.efficiency = model_object_type.from_dict(
            stationary_resource.efficiency
        )
        stationary_resource.efficiency: (
            SingleValueDistribution | NormalDistribution | BernoulliDistribution
        )

        # react on differences
        if isinstance(stationary_resource, Storage):
            stationary_resource.stored_entities = [
                self.all_objects[ref_id(stored_entity)]
                for stored_entity in stationary_resource.stored_entities
            ]
            if stationary_resource.allowed_entity_type is not None:
                stationary_resource.allowed_entity_type = self.all_objects[
                    ref_id(stationary_resource.allowed_entity_type)
                ]

        elif isinstance(stationary_resource, WorkStation):
            stationary_resource._buffer_stations = self._update_storage_places(
                stationary_resource._buffer_stations
            )
            stationary_resource.__dict__["buffer_stations"] = (
                stationary_resource._buffer_stations._storage_places
            )  # ToDo: ..

        elif isinstance(stationary_resource, Warehouse):
            stationary_resource._storage_places = self._update_storage_places(
                stationary_resource._storage_places
            )
            stationary_resource.__dict__["storage_places"] = (
                stationary_resource._storage_places._storage_places
            )  # ToDo: ..

        elif isinstance(stationary_resource, ConveyorBelt):
            stationary_resource.entities_on_transport = [
                self.all_objects[ref_id(stored_entity)]
                for stored_entity in stationary_resource.entities_on_transport
            ]
            stationary_resource.allowed_entity_types = [
                self.all_objects[ref_id(stored_entity)]
                for stored_entity in stationary_resource.allowed_entity_types
            ]

        resource_failure_controller = getattr(
            stationary_resource, "_resource_failure_controller", None
        )
        if resource_failure_controller is not None and isinstance(
            resource_failure_controller, str
        ):
            ctrl_id = ref_id(resource_failure_controller)
            stationary_resource._resource_failure_controller = self.all_objects.get(
                ctrl_id
            )

        return stationary_resource

    def _update_availability_plan(self, availability_plan):
        availability_plan = self.all_objects[ref_id(availability_plan)]
        return availability_plan

    def _update_non_stationary_resource(self, non_stationary_resource):

        non_stationary_resource = self._update_resource(non_stationary_resource)
        non_stationary_resource._storage_places = self._update_storage_places(
            non_stationary_resource._storage_places
        )
        non_stationary_resource.__dict__["storage_places"] = (
            non_stationary_resource._storage_places._storage_places
        )
        # ToDo: ..

        resource_failure_controller = getattr(
            non_stationary_resource, "_resource_failure_controller", None
        )
        if resource_failure_controller is not None and isinstance(
            resource_failure_controller, str
        ):
            ctrl_id = ref_id(resource_failure_controller)
            non_stationary_resource._resource_failure_controller = self.all_objects.get(
                ctrl_id
            )

        return non_stationary_resource

    def _update_storage_places(self, storage_places):
        storage_places_dict = {}
        for storage in storage_places._storage_places[None]:
            storage_places_dict.setdefault(storage.allowed_entity_type, []).append(
                storage
            )
            if storage.allowed_entity_type.super_entity_type is not None:
                storage_places_dict.setdefault(
                    storage.allowed_entity_type.super_entity_type, []
                ).append(storage)
        storage_places._storage_places = storage_places_dict
        return storage_places

    def _update_entity_transformation_node(self, entity_transformation_node):

        if entity_transformation_node.entity_type is not None:
            entity_transformation_node.entity_type = (self.all_objects)[
                ref_id(entity_transformation_node.entity_type)
            ]

        if len(entity_transformation_node.parents) > 0:
            entity_transformation_node.parents = [
                self.all_objects[ref_id(parent)]
                for parent in entity_transformation_node.parents
            ]
        if entity_transformation_node.children is not None:
            entity_transformation_node.children = [
                self.all_objects[ref_id(child)]
                for child in entity_transformation_node.children
            ]

        return entity_transformation_node

    def _update_process_models(
        self,
        processes,
        resource_groups_obj,
        entity_types,
        all_objects,
        entity_transformation_node,
    ):

        for process in processes:
            if process.lead_time_controller.process_time_model.is_re_trainable():
                process.lead_time_controller.process_time_model.set_prediction_model()
            group_list = []
            for group in process.resource_controller.resource_model.resource_groups:
                if type(group) == str:
                    group_list.append(resource_groups_obj[ref_id(group)])
            if len(process.resource_controller.resource_model.resource_groups) == len(
                group_list
            ):
                process.resource_controller.resource_model.resource_groups = group_list
            possible_destination_list = []
            possible_origins_list = []
            for (
                destination
            ) in process.transition_controller.transition_model.possible_destinations:
                if type(destination) == str:
                    possible_destination_list.append(all_objects[ref_id(destination)])
            for (
                origin
            ) in process.transition_controller.transition_model.possible_origins:
                if type(origin) == str:
                    possible_origins_list.append(all_objects[ref_id(origin)])
            if len(
                process.transition_controller.transition_model.possible_destinations
            ) == len(possible_destination_list):
                process.transition_controller.transition_model.possible_destinations = (
                    possible_destination_list
                )
            if len(
                process.transition_controller.transition_model.possible_origins
            ) == len(possible_origins_list):
                process.transition_controller.transition_model.possible_origins = (
                    possible_origins_list
                )
            nodes_list = []
            for (
                nodes
            ) in process.transformation_controller.transformation_model.root_nodes:
                if type(nodes) == str:
                    nodes_list.append(entity_transformation_node[ref_id(nodes)])
            if len(
                process.transformation_controller.transformation_model.root_nodes
            ) == len(nodes_list):
                process.transformation_controller.transformation_model.root_nodes = (
                    nodes_list
                )
            if type(process.group) == str:
                if "." in process.group:
                    process.group = entity_types[ref_id(process.group)]

    def update_resource_group(self, resource_group):
        resource_list = []
        main_list = []
        for resource in resource_group.resources:
            resource_list.append(self.all_objects[ref_id(resource)])
        for main in resource_group.main_resources:
            main_list.append(self.all_objects[ref_id(main)])
        resource_group.resources = resource_list
        resource_group.main_resources = main_list
        return resource_group

    def _update_process(self, process):

        # ToDo: light_object = _update_list_attr_light_object(light_object, "group")

        if isinstance(process, ValueAddedProcess):
            # a ValueAddedProcess may come without feature (e.g. a pipeline result)
            if process.feature is not None:
                process.feature = self.all_objects[ref_id(process.feature)]
            process.predecessors = [
                tuple(
                    [
                        self.all_objects[ref_id(predecessor_id)]
                        for predecessor_id in predecessor_lst
                    ]
                )
                for predecessor_lst in process.predecessors
            ]
            process.successors = [
                self.all_objects[ref_id(successor_id)]
                for successor_id in process.successors
            ]

        return process

    def _update_process_execution(self, process_execution):

        # the serialized event type is the str of the enum member, e.g. 'ProcessExecution.EventTypes.PLAN'
        if isinstance(process_execution.event_type, str):
            process_execution.event_type = ProcessExecutionTypes[
                process_execution.event_type.split(".")[-1]
            ]
        if process_execution.main_resource is not None:
            process_execution.main_resource = self.all_objects[
                ref_id(process_execution.main_resource)
            ]
        if process_execution.origin is not None:
            process_execution.origin = self.all_objects[
                ref_id(process_execution.origin)
            ]
        if process_execution.destination is not None:
            process_execution.destination = self.all_objects[
                ref_id(process_execution.destination)
            ]
        if process_execution.order is not None:
            process_execution.order = self.all_objects[ref_id(process_execution.order)]
        if (
            process_execution.connected_process_execution is not None
            and process_execution.connected_process_execution
            == process_execution.connected_process_execution
        ):
            try:
                process_execution.connected_process_execution = self.all_objects[
                    ref_id(process_execution.connected_process_execution)
                ]
            except:
                print("Problem:", process_execution._connected_process_execution)
        # else:
        #     process_execution.connected_process_execution = None

        if type(process_execution.executed_start_time) == int:
            process_execution.executed_start_time = timestamp_to_datetime(
                process_execution.executed_start_time
            )
        if type(process_execution.executed_end_time) == int:
            process_execution.executed_end_time = timestamp_to_datetime(
                process_execution.executed_end_time
            )

        return process_execution

    def _update_order(self, order: Order):
        """Update the order object"""

        order.dynamic_attributes = self._update_dynamic_attributes(
            order.dynamic_attributes
        )
        order.features_completed = [
            self.all_objects[ref_id(feature_completed)]
            for feature_completed in order.features_completed
        ]
        order.features_requested = [
            self.all_objects[ref_id(feature_requested)]
            for feature_requested in order.features_requested
        ]
        if order.product_classes:
            order.product_classes = [
                self.all_objects[ref_id(product_class)]
                for product_class in order.product_classes
            ]
        if order.customer:
            try:
                customer = self.all_objects[ref_id(order.customer)]
                if isinstance(customer, Customer):
                    order.customer = customer
            except:
                if not isinstance(order.customer, Customer):
                    order.customer = None
                print("Warning - Customer initialization fails:", order.customer)
        if order.products:
            order.products = [
                self.all_objects[ref_id(product)] for product in order.products
            ]
        order.feature_process_execution_match = {
            (self.all_objects[ref_id(dict_id)] if dict_id != "None" else None): [
                self.all_objects[ref_id(process_execution_id)]
                for process_execution_id in process_execution_ids
            ]
            for dict_id, process_execution_ids in order.feature_process_execution_match.items()
        }

        _convert_int_timestamps(order, _ORDER_TIMESTAMP_FIELDS)

        return order

    def _update_customer(self, customer):

        return customer

    def _update_feature(self, feature):
        if feature.feature_cluster is not None:
            feature.feature_cluster = self.all_objects[ref_id(feature.feature_cluster)]
            if type(feature.feature_cluster.product_class) == str:
                feature.feature_cluster.product_class = self.all_objects[
                    ref_id(feature.feature_cluster.product_class)
                ]
        return feature

    def get_object_by_id(self, object_id):

        if "id." not in object_id:
            return None

        object_id = int(object_id.split("id.")[1])
        if object_id in self.all_objects:
            return self.all_objects[object_id]

        else:
            return None

    def create_state_model(
        self,
        entity_types,
        plant,
        parts,
        obstacles,
        stationary_resources,
        passive_moving_resources,
        active_moving_resources,
        entity_transformation_nodes,
        processes,
        process_executions,
        order_pool,
        customer_base,
        features,
        feature_clusters,
    ):

        state_model = StateModel(
            entity_types=entity_types,
            plant=plant,
            parts=parts,
            obstacles=obstacles,
            stationary_resources=stationary_resources,
            passive_moving_resources=passive_moving_resources,
            active_moving_resources=active_moving_resources,
            entity_transformation_nodes=entity_transformation_nodes,
            processes=processes,
            process_executions=process_executions,
            order_pool=order_pool,
            customer_base=customer_base,
            features=features,
            feature_clusters=feature_clusters,
        )

        all_process_controllers = state_model.get_all_process_controllers()

        for process_controller in all_process_controllers:
            process_controller.set_digital_twin(digital_twin_model=state_model)

        return state_model

    @staticmethod
    def from_json(state_model_json):
        state_model_str = {}
        for key, value in state_model_json.items():
            state_model_str[key] = eval(json.loads(value))

        print(state_model_str)

    def from_db(self):
        file_id = ObjectId("66cd877a2db633db7efb6158")
        fs = gridfs.GridFS(self.db.db)
        json_data = fs.get(file_id).read().decode("UTF-8")
        digital_twin_state_model_dict = json.loads(json_data)
        return digital_twin_state_model_dict


if __name__ == "__main__":
    from pathlib import Path
    #from ofact.settings import ROOT_PATH
    from ofact.paths import OFACT_DIR

    try:
        import gridfs
        from bson import ObjectId
    except:
        pass

    # state_model_dict = SerializedStateModel.load_from_json(Path(ROOT_PATH.split("ofact")[0],
    #                                                     "ofact/twin/repository_services/serialization/test_result.json"))
    # state_model_dict = SerializedStateModel.load_from_pickle(
    #     Path(
    #         ROOT_PATH.split("ofact")[0],
    #         "ofact/twin/repository_services/serialization/test_result.pkl",
    #     )
    # )

    state_model_dict = SerializedStateModel.load_from_pickle(
        OFACT_DIR / "twin/repository_services/serialization/test_result.pkl"
    )
    # state_model_dict = SerializedStateModel.load_from_parquet_folder(Path(ROOT_PATH.split("ofact")[0],
    #                                                                  "ofact/twin/repository_services/serialization/test_result"))
    # db=StateModelMongoDB()
    importer = DynamicStateModelDeserialization()  # StateModelMongoDB())
    # state_model_dict=deserialization.from_db()
    state_model = importer.get_state_model(state_model_dict)

    print(state_model)
    # ToDo: speed
    # state_model_dict = serialization.from_db()
