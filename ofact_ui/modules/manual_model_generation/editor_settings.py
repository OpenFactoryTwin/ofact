# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Editor settings central source of truth for all UI components.

This module provides a centralized configuration for editor parameter settings
based on DigitalTwinObject type hints. It replaces the scattered mapper logic
from factory_planner/controller/mapper.py and provides Single Source of Truth
for all editor components in ofact_ui/modules/manual_model_generation.

Usage example:
    from ofact_ui.modules.manual_model_generation.editor_settings import get_editor_settings

    settings = get_editor_settings("Part")
    for param_name, settings_obj in settings.items():
        print(f"{param_name}: {settings_obj.editor_type}")

Classes:
    EditorTypes: Enum for UI editor component types
    DTObjectParameterSettings: Base class for parameter configuration
    DTObjectListParameterSettings: List-type parameter settings
    DTObjectComplementaryListParameterSettings: List with reference dependency
    DTObjectDictParameterSettings: Dictionary-type parameter settings

@contact persons: Christian Schwede & Adrian Freiter
@last update: 2026-09-07
"""

from __future__ import annotations

import types
from datetime import datetime
from enum import Enum
from typing import get_origin, Union, get_args, Optional

from ofact.planning_services.model_generation.sales_generator import OrderGenerator
from ofact.twin.state_model.basic_elements import DigitalTwinObject
from ofact.twin.state_model.model import StateModel


class EditorTypes(Enum):
    """UI editor component types for parameter display."""

    ENTRY_FIELD = "ENTRY_FIELD"
    ENTRY_FIELD_TUPLE = "ENTRY_FIELD_TUPLE"
    ENTRY_FIELD_DATETIME = "ENTRY_FIELD_DATETIME"
    DROPDOWN = "DROPDOWN"
    DICT = "DICT"
    LIST = "LIST"
    COMPLEMENTARY_LIST = "COMPLEMENTARY_LIST"
    TOGGLE_SWITCH = "TOGGLE_SWITCH"


class DTObjectParameterSettings:
    """
    Defines the frontend settings for a parameter.

    This class encapsulates all UI-related configuration for a single parameter,
    including type hints, validation rules, and display information.

    Args:
        name: Human-readable parameter name (displayed in UI)
        editor_type: Type of editor component to use (ENTRY_FIELD, DROPDOWN, etc.)
        allowed_types: List of allowed Python types for validation
        required: If True, parameter must have a value
        default_value: Default value when creating new object
        info_description: Tooltip/help text explaining the parameter
        is_mandatory: If True, marked with '*' in UI

    Example:
        >>> settings = DTObjectParameterSettings(
        ...     name="Name",
        ...     editor_type=EditorTypes.ENTRY_FIELD,
        ...     allowed_types=[str],
        ...     required=True,
        ...     default_value="",
        ...     info_description="Unique identifier for this object"
        ... )
    """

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
        self.name = name
        self.editor_type = editor_type
        self.allowed_types = allowed_types
        self.required = required
        self.default_value = default_value
        self.info_description = info_description or f"Information about {name}"
        self.is_mandatory = is_mandatory

    def validate(self, actual_value) -> bool:
        """Validate the actual setting against configured rules."""
        if self.required and actual_value is None:
            raise ValueError(f"Parameter '{self.name}' is required but is None")
        if actual_value is not None and not any(
            isinstance(actual_value, t) for t in self.allowed_types
        ):
            raise TypeError(
                f"Parameter '{self.name}' must be one of {self.allowed_types}, got {type(actual_value)}"
            )
        return True


class DTObjectListParameterSettings(DTObjectParameterSettings):
    """
    Parameter settings for list-type parameters.

    Extends base settings with list-item type validation.
    """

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
            name,
            editor_type,
            allowed_types,
            required,
            default_value,
            info_description,
            is_mandatory,
        )
        self.allowed_types_list_items = allowed_types_list_items


class DTObjectComplementaryListParameterSettings(DTObjectListParameterSettings):
    """
    List parameter with dependency on another parameter.

    Used for complementary lists where one list's contents depend on another parameter.
    Example: parts vs part_removable (both lists, same length).
    """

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
            name,
            editor_type,
            allowed_types,
            required,
            default_value,
            allowed_types_list_items,
            info_description,
            is_mandatory,
        )
        self.reference_parameter = reference_parameter


class DTObjectDictParameterSettings(DTObjectParameterSettings):
    """
    Parameter settings for dictionary-type parameters.

    Defines key-value pair configurations for dict parameters.
    """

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
            name,
            editor_type,
            allowed_types,
            required,
            default_value,
            info_description,
            is_mandatory,
        )
        self.key_value_pairs = key_value_pairs


# Mapping from EditorTypes to their settings classes
DT_OBJECT_PARAMETER_SETTINGS_CLASS_MAPPER = {
    EditorTypes.ENTRY_FIELD: DTObjectParameterSettings,
    EditorTypes.ENTRY_FIELD_DATETIME: DTObjectParameterSettings,
    EditorTypes.ENTRY_FIELD_TUPLE: DTObjectParameterSettings,
    EditorTypes.DROPDOWN: DTObjectParameterSettings,
    EditorTypes.TOGGLE_SWITCH: DTObjectParameterSettings,
    EditorTypes.DICT: DTObjectDictParameterSettings,
    EditorTypes.LIST: DTObjectListParameterSettings,
    EditorTypes.COMPLEMENTARY_LIST: DTObjectComplementaryListParameterSettings,
}


# =============================================================================
# Helper Functions
# =============================================================================


def _generate_info_description(param_name: str, editor_type: EditorTypes) -> str:
    """
    Generate placeholder information description for a parameter.

    This function creates human-readable descriptions for UI tooltips.
    It uses a predefined mapping for known parameters and generates
    generic descriptions for unknown ones.

    Args:
        param_name: The parameter name (snake_case)
        editor_type: The editor type for context

    Returns:
        A descriptive string for use as tooltip information
    """
    descriptions = {
        "name": "Unique human-readable name identifier for this object.",
        "name_id": "Unique string identifier for external references.",
        "part_of": "Parent Part object that this part belongs to.",
        "parts": "List of child Part objects that are components.",
        "position": "2D spatial coordinates (x, y) in plant layout.",
        "capacity": "Maximum storage capacity for this resource.",
        "process": "The Process object being executed.",
        "quality": "Quality value between 0.0 (bad) and 1.0 (good).",
        "speed": "Movement or operation speed for moving resources.",
        "work_calendar": "WorkCalendar defining operating hours and shifts.",
    }

    if param_name in descriptions:
        return descriptions[param_name]

    formatted_name = param_name.replace("_", " ").title()
    return f"The {formatted_name} attribute for this object"


def _get_input_parameter_editor_settings(
    param_name: str,
    init_parameter_type_hints_part: type,
    init_parameter_default_value: object,
) -> DTObjectParameterSettings:
    """
    Generate editor settings for a single parameter.

    Args:
        param_name: Name of the parameter
        init_parameter_type_hints_part: Type hint for the parameter
        init_parameter_default_value: Default value

    Returns:
        Configured DTObjectParameterSettings instance
    """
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
                editor_type = EditorTypes.LIST
                nested_arguments.append(argument.__args__)
                adapted_arguments.append(list)
                continue

            elif argument.__origin__ is dict:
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

            if hasattr(adapted_arguments[0], "__origin__"):
                if adapted_arguments[0].__origin__ is tuple:
                    pass
                else:
                    raise Exception(param_name, adapted_arguments[0])

            elif adapted_arguments[0] is bool:
                editor_type = EditorTypes.TOGGLE_SWITCH
            elif any(arg == datetime for arg in adapted_arguments):
                editor_type = EditorTypes.ENTRY_FIELD_DATETIME
            elif isinstance(adapted_arguments[0], Enum):
                editor_type = EditorTypes.DROPDOWN
            elif issubclass(adapted_arguments[0], DigitalTwinObject):
                editor_type = EditorTypes.DROPDOWN

    dt_object_parameter_settings_class = DT_OBJECT_PARAMETER_SETTINGS_CLASS_MAPPER[
        editor_type
    ]
    display_name = param_name.replace("_", " ").title().replace("E Mail", "Email")

    info_description = _generate_info_description(param_name, editor_type)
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

    if editor_type in (EditorTypes.LIST, EditorTypes.COMPLEMENTARY_LIST):
        settings_input["allowed_types_list_items"] = nested_arguments

    if editor_type == EditorTypes.COMPLEMENTARY_LIST:
        settings_input["reference_parameter"] = "parts"

    return dt_object_parameter_settings_class(**settings_input)


def _get_input_parameters_editor_settings(
    init_parameter_type_hints: dict, init_parameter_default_values: dict
) -> dict[str, DTObjectParameterSettings]:
    """
    Generate editor settings for all input parameters.

    Args:
        init_parameter_type_hints: Type hints dict from StateModel
        init_parameter_default_values: Default values dict from StateModel

    Returns:
        Dict mapping parameter names to their editor settings
    """
    input_parameter_editor_settings = {}

    for param_name, param_type_hints in init_parameter_type_hints.items():
        init_parameter_default_value = init_parameter_default_values.get(
            param_name, "empty"
        )
        input_parameter_editor_setting = _get_input_parameter_editor_settings(
            param_name, param_type_hints, init_parameter_default_value
        )
        input_parameter_editor_settings[param_name] = input_parameter_editor_setting

    return input_parameter_editor_settings


# =============================================================================
# Main API
# =============================================================================


def get_editor_settings(
    digital_twin_class: str | type,
) -> dict[str, DTObjectParameterSettings] | None:
    """
    Get editor settings for a DigitalTwinObject class.

    This is the main entry point for retrieving parameter editor settings.
    It combines type hints and default values from StateModel (or OrderGenerator
    for special cases) to configure UI components.

    Args:
        digital_twin_class: Class name string or class object

    Returns:
        Dict mapping parameter names to DTObjectParameterSettings, or None
        if the class has no editable parameters

    Example:
        >>> settings = get_editor_settings("Part")
        >>> for name, settings_obj in settings.items():
        ...     print(f"{name}: {settings_obj.editor_type}")
    """
    digital_twin_class = StateModel._get_digital_twin_class(digital_twin_class)

    if digital_twin_class is None:
        return None

    # Get type hints from StateModel or OrderGenerator
    init_parameter_type_hints = StateModel.get_init_parameter_type_hints(
        digital_twin_class
    )
    if init_parameter_type_hints is None:
        if digital_twin_class not in OrderGenerator.type_hints:
            return None
        init_parameter_type_hints = OrderGenerator.get_init_parameter_type_hints(
            digital_twin_class
        )

    # Filter out neglected parameters
    neglected_params = [
        "identification",
        "process_execution",
        "current_time",
        "external_identifications",
        "domain_specific_attributes",
    ]
    init_parameter_type_hints_filtered = {
        param_name: param_type_hints
        for param_name, param_type_hints in init_parameter_type_hints.items()
        if param_name not in neglected_params
    }

    # Get default values
    init_parameter_default_values = StateModel.get_init_parameter_default_values(
        digital_twin_class
    )
    if init_parameter_default_values is None:
        if digital_twin_class in OrderGenerator.type_hints:
            init_parameter_default_values = (
                OrderGenerator.get_init_parameter_default_values(digital_twin_class)
            )
        else:
            init_parameter_default_values = {}

    init_parameter_default_values_filtered = {
        param_name: default_value
        for param_name, default_value in init_parameter_default_values.items()
        if param_name not in neglected_params
    }

    # Generate and return editor settings
    return _get_input_parameters_editor_settings(
        init_parameter_type_hints_filtered, init_parameter_default_values_filtered
    )
