# This file was developed with AI assistance.
"""
The mapper is used to extract the classes and attributes from the digital twin model dynamically.
This reduces the maintenance effort according to the changes in the model itself,
since changes in the data model are dynamically transferred to the graphical user interface of the factory planner.

In more detail, for each attribute of a class, an object is created that specifies the specifics of the attribute
regarding the representation on the GUI (e.g., representation type (entry_field, dropdown, ...), allowed_types, ...).

The mapper is accessed through the controller.
"""

from __future__ import annotations

import inspect
import types
from datetime import datetime
from enum import Enum
from typing import get_origin, Union, get_args, Optional

from ofact.planning_services.model_generation.sales_generator import OrderGenerator
from ofact.twin.state_model.basic_elements import DigitalTwinObject
from ofact.twin.state_model.model import StateModel


class EditorTypes(Enum):
    ENTRY_FIELD = "ENTRY_FIELD"
    ENTRY_FIELD_TUPLE = "ENTRY_FIELD_TUPLE"
    ENTRY_FIELD_DATETIME = "ENTRY_FIELD_DATETIME"
    DROPDOWN = "DROPDOWN"
    DICT = "DICT"
    LIST = "LIST"
    COMPLEMENTARY_LIST = "COMPLEMENTARY_LIST"
    TOGGLE_SWITCH = "TOGGLE_SWITCH"


class DTObjectParameterSettings:
    def __init__(
        self,
        name: str,
        editor_type: EditorTypes,
        allowed_types: list,
        required: bool,
        default_value: object,
        info_description: Optional[str] = None,
        is_mandatory: bool = False,
    ):
        """
        Defines the frontend settings for the parameter.
        :param name: parameter name
        :param editor_type: type of the editor needed for the parameter, depending on the parameter itself
        :param allowed_types: allowed type of the entry
        :param required: if True, the parameter must be set
        :param default_value: a value that can be used as default value
        :param info_description: a description of the attribute to be shown as tooltip information
        :param is_mandatory: if True, the parameter is mandatory and will be marked with '*'
        Note: if the default value contains the value "empty", no default is available.
        This allows the setting of "None" values as default.
        """

        self.name = name
        self.editor_type: EditorTypes = editor_type

        self.allowed_types = allowed_types

        self.required: bool = required

        self.default_value = default_value

        # Information and mandatory fields for UI display
        self.info_description: str = (
            info_description if info_description else f"Information about {name}"
        )
        self.is_mandatory: bool = is_mandatory

    def validate(self, actual_setting):
        if self.required and actual_setting is None:
            raise ValueError(f"Parameter '{self.name}' is required but is None")
        if actual_setting is not None and not any(
            isinstance(actual_setting, t) for t in self.allowed_types
        ):
            raise TypeError(
                f"Parameter '{self.name}' must be one of {self.allowed_types}, got {type(actual_setting)}"
            )
        return True


class DTObjectListParameterSettings(DTObjectParameterSettings):
    def __init__(
        self,
        name: str,
        editor_type: EditorTypes,
        allowed_types: list,
        required: bool,
        default_value: object,
        allowed_types_list_items: list,
        info_description: Optional[str] = None,
        is_mandatory: bool = False,
    ):
        super().__init__(
            name=name,
            editor_type=editor_type,
            allowed_types=allowed_types,
            required=required,
            default_value=default_value,
            info_description=info_description,
            is_mandatory=is_mandatory,
        )
        self.allowed_types_list_items = allowed_types_list_items


class DTObjectComplementaryListParameterSettings(DTObjectListParameterSettings):
    def __init__(
        self,
        name: str,
        editor_type: EditorTypes,
        allowed_types: list,
        required: bool,
        default_value: object,
        allowed_types_list_items: list,
        reference_parameter: str,
        info_description: Optional[str] = None,
        is_mandatory: bool = False,
    ):
        super().__init__(
            name=name,
            editor_type=editor_type,
            allowed_types=allowed_types,
            required=required,
            default_value=default_value,
            allowed_types_list_items=allowed_types_list_items,
            info_description=info_description,
            is_mandatory=is_mandatory,
        )

        self.reference_parameter: str = reference_parameter


class DTObjectDictParameterSettings(DTObjectParameterSettings):
    def __init__(
        self,
        name: str,
        editor_type: EditorTypes,
        allowed_types: list,
        required: bool,
        default_value: object,
        key_value_pairs: dict[DTObjectParameterSettings, DTObjectParameterSettings],
        info_description: Optional[str] = None,
        is_mandatory: bool = False,
    ):
        super().__init__(
            name=name,
            editor_type=editor_type,
            allowed_types=allowed_types,
            required=required,
            default_value=default_value,
            info_description=info_description,
            is_mandatory=is_mandatory,
        )
        self.key_value_pairs: dict[
            DTObjectParameterSettings, DTObjectParameterSettings
        ] = key_value_pairs


dt_object_parameter_settings_class_mapper = {
    EditorTypes.ENTRY_FIELD: DTObjectParameterSettings,
    EditorTypes.ENTRY_FIELD_DATETIME: DTObjectParameterSettings,
    EditorTypes.ENTRY_FIELD_TUPLE: DTObjectParameterSettings,
    EditorTypes.DROPDOWN: DTObjectParameterSettings,
    EditorTypes.TOGGLE_SWITCH: DTObjectParameterSettings,
    EditorTypes.DICT: DTObjectDictParameterSettings,
    EditorTypes.LIST: DTObjectListParameterSettings,
    EditorTypes.COMPLEMENTARY_LIST: DTObjectComplementaryListParameterSettings,
}


def _generate_info_description(param_name: str, editor_type: EditorTypes) -> str:
    """
    Generates placeholder information description for an attribute based on its name and editor type.
    This is a placeholder function that should be extended with actual attribute descriptions.

    :param param_name: The parameter name
    :param editor_type: The editor type for the parameter
    :returns: A descriptive string explaining the attribute
    """
    # Comprehensive attribute descriptions based on digital twin model documentation
    descriptions = {
        # Basic identifiers
        "name": "Unique human-readable name identifier for this object. Used for display and reference purposes throughout the system.",
        "name_id": "A unique string identifier used for external references and lookups. Often used in static model mappings.",
        # Hierarchical relationships
        "part_of": "The parent Part object that this part belongs to. Used to build bill-of-materials hierarchies where parts can be assembled from sub-parts.",
        "parts": "List of child Part objects that are components of this part. Represents the first level of the bill-of-materials structure.",
        "part_removable": "Boolean list indicating whether each part in the 'parts' list can be disassembled/removed. Same length as 'parts' list.",
        # Spatial attributes
        "position": "2D spatial coordinates (x, y) representing the center point location in the plant layout. Used for distance calculations and visual representation.",
        "length": "Extension/dimension in the Y-axis direction, measured in plant layout units (typically meters).",
        "width": "Extension/dimension in the X-axis direction, measured in plant layout units (typically meters).",
        "size": "Overall dimensions of the physical body. May refer to length × width for 2D layout objects.",
        "corners": "List of (x, y) coordinate tuples defining the boundary vertices of the plant layout.",
        # Capacity and performance
        "capacity": "Maximum storage capacity measured in number of entities or volume units. For resources: max entities they can hold. For conveyor belts: max entities in transit.",
        "speed": "Movement or operation speed for active moving resources (employees, vehicles). Value of 1.0 = standard speed. Affects process execution time calculations.",
        # Process-related models
        "process_execution_plan": "Schedule/plan defining when and in what sequence the resource executes processes. Contains time periods and assignments. Essential for resource scheduling.",
        "process": "The Process object (ValueAddedProcess) being executed. Defines what transformation/operation is performed on parts.",
        "transformation_model": "TransformationModel defining input/output transformations through an EntityTransformationNode graph. Specifies which parts are consumed/produced and in what quantities.",
        "resource_model": "ResourceModel specifying ResourceGroups - the combinations of resources required to execute this process (e.g., machine + operator).",
        "quality_model": "QualityModel (e.g., SimpleBernoulliDistributedQualityModel) defining how process execution affects product quality. Quality values range from 0 (bad) to 1 (good).",
        "process_time_model": "ProcessTimeModel (e.g., SimpleSingleValueDistributedProcessTimeModel) determining process duration. Can use probability distributions or fixed values. Considers resource speed and distance.",
        "transition_model": "TransitionModel controlling possible position changes and resource transitions during process execution (e.g., transport between stations).",
        # Sales and order management
        "feature": "A Feature object representing a product characteristic selected by the customer (e.g., 'sport drive', 'mountain bike frame'). Part of product configuration.",
        "features": "List of Feature objects that together define the complete product specification for an order. Used in product configurator and shopping basket order types.",
        "feature_cluster": "FeatureCluster grouping related features where exactly one must be selected (e.g., 'Drive Type' cluster contains 'sport', 'comfort', 'electric' features).",
        "order_type": "OrderType enum specifying how the order was created: PRODUCT_CONFIGURATOR (one feature per cluster) or SHOPPING_BASKET (any feature combination).",
        "customer": "Customer object who placed the order. Contains contact information (name, email, address) and order history.",
        # Contact information
        "e_mail": "Email address for contact purposes. Used for customer communications and notifications. Format: standard email (e.g., user@domain.com).",
        "address": "Physical mailing/shipping address. Can be customer address or resource location. Format: string with street, city, postal code.",
        # Entity classification
        "entity_type": "EntityType or PartType defining the class/category of this entity. Provides type information and characteristics (e.g., 'cutting_machine', 'bicycle_frame').",
        "super_entity_type": "Parent EntityType in the type hierarchy. Enables type aggregation (e.g., 'bicycle' is super type of 'sport_bicycle', 'mountain_bicycle').",
        # Location and organization
        "plant": "Plant object representing the production facility where this object is located. Defines layout boundaries, work calendar, and operational area.",
        "situated_in": "Resource where this entity is currently located (e.g., Storage, WorkStation). Used for tracking entity positions in the facility.",
        # Resource properties
        "stationary": "Boolean indicating if resource is fixed in position (True for machines, workstations) or mobile (False for vehicles, employees).",
        "active": "Boolean indicating if resource actively moves itself (True for employees, AGVs) or needs transport (False for passive moving resources like pallets).",
        "orientation": "Angular orientation in degrees for moving resources. Affects rotation and direction of movement in plant layout.",
        # Quality attributes
        "quality": "Quality value between 0.0 (completely defective) and 1.0 (perfect). Hidden simulation value representing true quality state of the entity.",
        "inspected_quality": "Measured/inspected quality snapshot. Represents what quality control would detect. Used for realistic decision-making (true quality is typically unknown on shop floor).",
        # Storage and buffer management
        "storage_places": "Dictionary mapping EntityTypes to lists of Storage objects. Defines which storage locations can hold which entity types. Used for buffer management.",
        "buffer_stations": "Dictionary of storage locations at workstations for temporarily holding parts and products during assembly operations.",
        "allowed_entity_types": "List of EntityTypes that are permitted in this storage or can be transported by this resource. Acts as a filter for storage assignments.",
        # Physical properties (for PartType)
        "weight": "Mass of the part measured in specified weight_unit (e.g., kilograms, grams). Used for transport planning and capacity calculations.",
        "weight_unit": "Unit of measurement for weight (e.g., 'kg', 'g', 'lbs').",
        "height": "Vertical dimension of the part in specified dimension_unit. Used for volume calculations and space planning.",
        "depth": "Depth dimension of the part in specified dimension_unit.",
        "dimension_unit": "Unit of measurement for dimensions (e.g., 'mm', 'cm', 'm').",
        "volume": "3D space occupied by the part, measured in volume_unit. Can be calculated from height × width × depth.",
        "volume_unit": "Unit of measurement for volume (e.g., 'm³', 'cm³', 'l').",
        # Time-related attributes
        "current_time": "Current simulation time for this object. Synchronized across the digital twin for time-based calculations and event sequencing.",
        "start_time": "Planned or actual start time for process execution, order processing, or resource operation.",
        "end_time": "Planned or actual completion time for process execution, order processing, or resource operation.",
        "executed_start_time": "Actual time when process execution began. Used for tracking deviations from plan.",
        "executed_end_time": "Actual time when process execution completed. Used for performance analysis and schedule updates.",
        # Conveyor belt specific
        "origin": "Source Storage/StationaryResource where entities begin transport. Starting point for transitions and movements.",
        "destination": "Target Storage/StationaryResource where entities end transport. Endpoint for transitions and movements.",
        "conveyor_length": "Physical length of the conveyor belt in layout units. Used for calculating transport duration and capacity.",
        "pitch": "Spacing between entities on the conveyor belt. Determines maximum entities that can fit simultaneously.",
        # Energy management (for ActiveMovingResource)
        "energy_consumption": "Energy units consumed per second during operation. Used for battery life and charging calculations.",
        "energy_capacity": "Maximum energy storage capacity in energy units. Battery capacity for electric vehicles or equipment.",
        "energy_level": "Current energy level in energy units. Tracked during operation to ensure resource doesn't run out of power.",
        # Cost accounting
        "costs_per_second": "Operating cost rate for using this resource, measured per second. Used for cost calculations and optimization.",
        # Work calendar
        "work_calendar": "WorkCalendar defining operating hours, shifts, breaks, and non-working periods for the plant or resource.",
        # Advanced attributes
        "efficiency": "Performance efficiency factor (0.0 to 1.0+) affecting process time. Values <1.0 = slower, >1.0 = faster than standard performance.",
        "physical_body": "PhysicalBody object defining spatial extent and position. Encapsulates position, length, width for collision detection and layout visualization.",
        "unit": "Unit of measurement for counting parts (e.g., 'piece', 'kg', 'liter', 'meter'). Determines how quantities are interpreted.",
        # Model lifecycle
        "identification": "Unique internal integer ID automatically assigned by the system. Used for object tracking and database relationships.",
        "external_identifications": "Dictionary mapping external systems/namespaces to their IDs for this object. Enables integration with ERP, MES, etc.",
        "domain_specific_attributes": "Dictionary of additional custom attributes not in the core model. Allows extension without modifying base classes.",
        # Graph and network structures
        "entry_edge": "List of incoming edges/connections to this resource node in the plant graph. Defines where entities can enter from.",
        "exit_edge": "List of outgoing edges/connections from this resource node in the plant graph. Defines where entities can exit to.",
        "transitions": "TransitionModel defining valid state transitions and movements between resources during process execution.",
        # Process execution tracking
        "process_execution": "ProcessExecution object representing the operation being performed. Links to process, resources, parts, and timing information.",
        "main_resource": "Primary Resource executing the process (e.g., the main machine in a machining operation). Distinguishes from supporting resources.",
        "resources_used": "List of all Resource objects involved in process execution, including main and supporting resources.",
        "parts_involved": "List of Part objects being transformed, consumed, or produced in the process execution.",
        "resulting_quality": "Quality value (0.0-1.0) of the output after process execution completes. Calculated by quality_model.",
        # Order lifecycle tracking
        "order_date": "Date when customer placed the order. Start of order lifecycle.",
        "release_date_planned": "Planned date to release order to production floor.",
        "release_date_actual": "Actual date when order was released to production.",
        "delivery_date_requested": "Date requested by customer for delivery.",
        "delivery_date_planned": "Date promised to customer for delivery.",
        "delivery_date_actual": "Actual date when order was delivered to customer.",
        # Probability distributions
        "selection_probability_distribution": "ProbabilityDistribution determining likelihood of selecting this feature/option. Used in order generation for realistic product mix.",
    }

    # Return specific description if available, otherwise generate a generic one
    if param_name in descriptions:
        return descriptions[param_name]
    else:
        # Generate generic description based on parameter name
        formatted_name = param_name.replace("_", " ").title()
        return f"The {formatted_name} attribute for this object"


def _get_input_parameters_editor_settings(
    init_parameter_type_hints: dict, init_parameter_default_values
) -> dict:
    """
    Generates editor settings for input parameters based on type hints.
    :param init_parameter_type_hints: A dictionary containing the type hints for each input parameter.
    :returns: A dictionary containing the editor settings for each input parameter.
    """
    input_parameter_editor_settings = {}
    for param_name, param_type_hints in init_parameter_type_hints.items():
        if param_name in init_parameter_default_values:
            init_parameter_default_value = init_parameter_default_values[param_name]
        else:
            init_parameter_default_value = "empty"
        input_parameter_editor_setting = _get_input_parameter_editor_settings(
            param_name, param_type_hints, init_parameter_default_value
        )
        input_parameter_editor_settings[param_name] = input_parameter_editor_setting

    return input_parameter_editor_settings


def _get_input_parameter_editor_settings(
    param_name: str,
    init_parameter_type_hints_part: dict,
    init_parameter_default_value: object,
):
    try:
        arguments = init_parameter_type_hints_part.__args__
    except AttributeError:
        arguments = [init_parameter_type_hints_part]

    required = True
    adapted_arguments = []
    nested_arguments = []
    editor_type = EditorTypes.ENTRY_FIELD
    for argument in arguments:
        if argument is None or argument is type(None):
            required = False
            continue

        if hasattr(argument, "__origin__"):
            if argument.__origin__ is list:
                if param_name != "part_removable":
                    editor_type = EditorTypes.LIST
                else:
                    editor_type = EditorTypes.COMPLEMENTARY_LIST

                nested_arguments.append(argument.__args__)
                adapted_arguments.append(list)
                continue

            elif argument.__origin__ is dict:
                # recursively call
                editor_type = EditorTypes.DICT
                nested_arguments.append(argument.__args__)
                adapted_arguments.append(dict)
                continue

            elif argument.__origin__ is tuple:
                editor_type = EditorTypes.ENTRY_FIELD_TUPLE
                nested_arguments.append(argument.__args__)
                adapted_arguments.append(tuple)
                continue

        adapted_arguments.append(argument)

    if editor_type == EditorTypes.ENTRY_FIELD:
        if adapted_arguments:
            origin = get_origin(adapted_arguments[0])
            if origin in (Union, types.UnionType):
                adapted_arguments = get_args(adapted_arguments[0])

            if hasattr(adapted_arguments[0], "__origin__"):  # example given tuple
                if adapted_arguments[0].__origin__ is tuple:
                    pass  # ToDo: tuple needed
                else:
                    raise Exception(param_name, adapted_arguments[0])

            elif adapted_arguments[0] is bool:
                editor_type = EditorTypes.TOGGLE_SWITCH
            elif any([argument is datetime for argument in adapted_arguments]):
                editor_type = EditorTypes.ENTRY_FIELD_DATETIME
            elif isinstance(adapted_arguments[0], inspect.Parameter):
                # print(param_name, adapted_arguments[0])
                pass
            elif isinstance(adapted_arguments[0], Enum):
                editor_type = EditorTypes.DROPDOWN
            elif issubclass(adapted_arguments[0], DigitalTwinObject):
                editor_type = EditorTypes.DROPDOWN

    dt_object_parameter_settings_class = dt_object_parameter_settings_class_mapper[
        editor_type
    ]
    display_name = param_name.replace("_", " ").title().replace("E Mail", "Email")

    # Generate placeholder info_description based on parameter name
    info_description = _generate_info_description(param_name, editor_type)

    # Determine if parameter is mandatory (placeholder logic: required fields are mandatory)
    is_mandatory = required

    settings_input = {
        "name": display_name,
        "editor_type": editor_type,
        "allowed_types": adapted_arguments,
        "required": required,
        "default_value": init_parameter_default_value,
        "info_description": info_description,
        "is_mandatory": is_mandatory,
    }

    if editor_type == EditorTypes.LIST or editor_type == EditorTypes.COMPLEMENTARY_LIST:
        settings_input["allowed_types_list_items"] = nested_arguments
    if editor_type == EditorTypes.COMPLEMENTARY_LIST:
        settings_input["reference_parameter"] = "parts"
    dt_object_parameter_settings = dt_object_parameter_settings_class(**settings_input)

    return dt_object_parameter_settings


class DTObjectInputAttributesMapper:
    parameter_to_neglect = [
        "identification",
        "process_execution",
        "current_time",
        "external_identifications",
        "domain_specific_attributes",
    ]

    @classmethod
    def get_init_parameter_editor_settings(cls, digital_twin_class):
        init_parameter_type_hints = StateModel.get_init_parameter_type_hints(
            digital_twin_class
        )
        if init_parameter_type_hints is None:
            if digital_twin_class not in OrderGenerator.type_hints:
                return

            init_parameter_type_hints = OrderGenerator.get_init_parameter_type_hints(
                digital_twin_class
            )

        init_parameter_type_hints_filtered = cls._filter_parameter_to_neglect(
            init_parameter_type_hints
        )

        init_parameter_default_values = StateModel.get_init_parameter_default_values(
            digital_twin_class
        )
        if init_parameter_default_values is None:
            init_parameter_default_values = (
                OrderGenerator.get_init_parameter_default_values(digital_twin_class)
            )

        init_parameter_default_values_filtered = cls._filter_parameter_to_neglect(
            init_parameter_default_values
        )

        input_parameters_editor_settings = _get_input_parameters_editor_settings(
            init_parameter_type_hints_filtered, init_parameter_default_values_filtered
        )

        return input_parameters_editor_settings

    @classmethod
    def _filter_parameter_to_neglect(cls, init_parameter_type_hints):
        init_parameter_type_hints_filtered = {
            param_name: param_type_hints
            for param_name, param_type_hints in init_parameter_type_hints.items()
            if param_name not in cls.parameter_to_neglect
        }
        return init_parameter_type_hints_filtered


if __name__ == "__main__":
    digital_twin_classes: list[str] = [
        "Plant",
        "PhysicalBody",
        "EntityType",
        "PartType",
        "Entity",
        "Part",
        "Resource",
        "StationaryResource",
        "Storage",
        "WorkStation",
        "Warehouse",
        "ConveyorBelt",
        "NonStationaryResource",
        "ActiveMovingResource",
        "PassiveMovingResource",
        "ResourceGroup",
        "EntityTransformationNode",
        "ResourceModel",
        "ProcessTimeModel",
        "TransitionModel",
        "QualityModel",
        "TransformationModel",
        "Process",
        "ValueAddedProcess",
        "AvailabilityPlan",
        "AvailabilityPlanConveyorBelt",
        "Customer",
        "FeatureCluster",
        "Feature",
        "Order",
        "SingleValueDistribution",
        "BernoulliDistribution",
        "NormalDistribution",
        "SimpleSingleValueDistributedProcessTimeModel",
        "SimpleNormalDistributedProcessTimeModel",
        "SimpleBernoulliDistributedQualityModel",
    ]

    for digital_twin_class in digital_twin_classes:
        init_parameter_editor_settings = (
            DTObjectInputAttributesMapper.get_init_parameter_editor_settings(
                digital_twin_class
            )
        )
        print("Class Name:", digital_twin_class)
        if init_parameter_editor_settings is None:
            print("no editor settings (class not editable)\n")
            continue
        for param_name, editor_settings in init_parameter_editor_settings.items():
            print(param_name, editor_settings.__dict__)
        print("\n")
