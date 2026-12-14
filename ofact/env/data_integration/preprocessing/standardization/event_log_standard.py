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

Event Log Standard defined by an enum class.
For most columns, it could be the case that the content required for the twin attribute
is distributed in more than one column in the input dataset.
The ID should be individual for each entity (part, resource).
The ID classification should be done manually.
"""

# This file was developed with AI assistance.

from enum import Enum
from abc import abstractmethod
from typing import Optional

from ofact.twin.state_model.basic_elements import ProcessExecutionTypes


def get_event_type_options() -> list[str]:
    """Allowed values of the EVENT_TYPE column.

    Single point of truth is the state model itself (ProcessExecution.EventTypes),
    so the event log standard never defines its own PLAN/ACTUAL literals.
    """
    return [member.name for member in ProcessExecutionTypes]


def resolve_event_type(value) -> Optional[ProcessExecutionTypes]:
    """Tolerant lookup of a raw EVENT_TYPE cell value.

    Returns None for empty (NaN) or unknown values; callers then fall back to PLAN,
    which keeps the legacy behaviour of event logs without an EVENT_TYPE column (dsm1).
    Example: resolve_event_type(" actual ") -> ProcessExecutionTypes.ACTUAL
    """
    if value is None or value != value:  # NaN is the only value not equal to itself
        return None
    normalized = str(value).strip().upper()
    return next(
        (
            member
            for member in ProcessExecutionTypes
            if member.name == normalized
            or str(member.value).strip().upper() == normalized
        ),
        None,
    )


class EventLogStandard(Enum):
    def __init__(self, string: str, description: str):
        self.string = string
        self.description = description

    @classmethod
    @abstractmethod
    def from_string(cls, string: str):
        pass


class EventLogStandardClasses(EventLogStandard):
    """
    Note: For references mostly the first entry is used.
    """

    ORDER = ("Order'", "Unique identifier for an order.")
    CUSTOMER = ("Customer'", "Unique identifier for an customer.")
    FEATURE = ("Feature'", "Unique identifier for a feature.")

    PROCESS_EXECUTION = (
        "ProcessExecution'",
        "Unique identifier for an execution event.",
    )
    PROCESS = (
        "Process'",
        "Unique identifier for a process"
        "(may be mapped directly OR derived via CLASSIFY_SUBTYPE).",
    )
    VALUE_ADDED_PROCESS = (
        "ValueAddedProcess'",
        "Unique identifier for a Value-adding process (subtype of Process; "
        "may be mapped directly OR derived via CLASSIFY_SUBTYPE).",
    )

    ENTITY_TYPE = ("EntityType'", "Type identifier for a entity.")

    RESOURCE = (
        "Resource'",
        "Identifier for a resource. Never a State Model class: a column mapped to "
        "it is always classified into Stationary or NonStationaryResource "
        "(CLASSIFY_SUBTYPE implied; default StationaryResource).",
    )
    STATIONARY_RESOURCE = (
        "StationaryResource'",
        "Identifier for a resource. "
        "There can be more than one resource participating in the process execution",
    )
    NON_STATIONARY_RESOURCE = (
        "NonStationaryResource'",
        "Identifier for a resource. "
        "There can be more than one resource participating in the process execution",
    )

    RESOURCE_TYPE = ("EntityType'", "Type identifier for a resource.")

    PART = (
        "Part'",
        "Identifier for a part. "
        "There can be more than one part used in the process execution",
    )
    PART_TYPE = ("PartType'", "Type identifier for a part.")

    @classmethod
    def from_string(cls, string: str):
        return EventLogStandardClasses[string]


class EventLogProcessExecutionAttributes(EventLogStandard):
    """Attributes of a ProcessExecution: Process, event type, times and Resources."""

    PROCESS = ("process", "Process of a execution.")

    # different times types are available
    EVENT_TIME_SINGLE = (
        "event_time_single",
        "Timestamp for the event. Only one event time is expected for the execution.",
    )
    EVENT_TIME_TRACE = (
        "event_time_trace",
        "Timestamp for the event. Is used OR to EVENT_START_TIME and EVENT_END_TIME.",
    )
    EXECUTION_START_TIME = (
        "executed_start_time",
        "Start timestamp for the execution. Is used XOR to EVENT_TIME.",
    )
    EXECUTION_END_TIME = (
        "executed_end_time",
        "End timestamp for the execution. Is used XOR to EVENT_TIME.",
    )

    EVENT_TYPE = ("event_type", "Type of an process execution event.")
    CONNECTED_PROCESS_EXECUTION = (
        "connected_process_execution",
        "Execution id of the counterpart process execution (ACTUAL -> PLAN).",
    )

    ORIGIN = ("origin", "Unique identifier for the origin resource.")
    DESTINATION = ("destination", "Unique identifier for the destination resource.")
    MAIN_RESOURCE = (
        "main_resource",
        "Unique identifier for the main resource of the execution (ADR 0033).",
    )

    RESULTING_QUALITY = ("resulting_quality", "Quality of the result.")

    @classmethod
    def from_string(cls, string: str):
        return EventLogProcessExecutionAttributes[string]


class EventLogEntityAttributes(EventLogStandard):
    """Attributes of an Entity: its Entity Type and the Resource it is situated in."""

    ENTITY_TYPE = ("entity_type", "Type of a entity.")

    SITUATED_IN = ("situated_in", "situated in the the reference resource")

    @classmethod
    def from_string(cls, string: str):
        return EventLogEntityAttributes[string]


class EventLogGeneralAttributes(EventLogStandard):
    """Attributes usable for every domain object."""

    INDIVIDUAL_ATTRIBUTE = ("Individual Attribute", "individual attribute of an object")

    @classmethod
    def from_string(cls, string: str):
        return EventLogGeneralAttributes[string]


class EventLogOrderAttributes(EventLogStandard):
    ORDER_DATE = ("order_date", "")
    RELEASE_DATE_PLANNED = ("release_date_planned", "")
    RELEASE_DATE_ACTUAL = ("release_date_actual", "")
    DELIVERY_DATE_PLANNED = ("delivery_date_planned", "")
    DELIVERY_DATE_ACTUAL = ("delivery_date_actual", "")

    PRODUCT_CLASSES = (
        "product_classes",  # ToDo: Can I replace them with a data driven approach?
        "",
    )

    @classmethod
    def from_string(cls, string: str):
        return EventLogOrderAttributes[string]


class EventLogResourceAttributes(EventLogStandard):
    POSITION = ("position", "")
    WIDTH = ("width", "")
    LENGTH = ("length", "")

    @classmethod
    def from_string(cls, string: str):
        return EventLogResourceAttributes[string]


class EventLogStandardHandling(EventLogStandard):
    NUMBER = ("Number of Referenced Objects", "Number of Referenced Objects associated")

    TOGGLE = ("Toggle", "Toggle field that should be combined with other elements")

    INDIVIDUAL_VALUE = (
        "INDIVIDUAL_VALUE",
        "e.g. a part type is specified, but it should be a part (more than one) - "
        "therefore it should be individualized",
    )

    @classmethod
    def from_string(cls, string: str):
        return EventLogStandardHandling[string]


def get_standard_classes() -> list[str]:
    return [member.name for member in EventLogStandardClasses]


# every attribute class of the event log standard, in dropdown order (ADR 0060)
EVENT_LOG_ATTRIBUTE_CLASSES: tuple[type[EventLogStandard], ...] = (
    EventLogProcessExecutionAttributes,
    EventLogEntityAttributes,
    EventLogGeneralAttributes,
    EventLogOrderAttributes,
    EventLogResourceAttributes,
)


def attribute_from_string(
    string: str,
    attribute_classes: tuple[type[EventLogStandard], ...] = EVENT_LOG_ATTRIBUTE_CLASSES,
) -> EventLogStandard:
    """Resolve an attribute member name across the attribute classes.

    Args:
        string: Member name, e.g. ``"EXECUTION_START_TIME"``.
        attribute_classes: Attribute classes to search, in order.

    Returns:
        The attribute member of the first class that defines the name.

    Raises:
        KeyError: If no class defines the name.
    """
    for attribute_class in attribute_classes:
        if string in attribute_class.__members__:
            return attribute_class[string]
    raise KeyError(string)


def get_all_standard_attributes() -> list[str]:
    """Member names of every attribute class, in dropdown order.

    Returns:
        The member names.
    """
    return [member.name for cls in EVENT_LOG_ATTRIBUTE_CLASSES for member in cls]


def get_handling_options():
    return [member.name for member in EventLogStandardHandling]


class EventLogSpecialHandling(EventLogStandard):
    """Tokens for the `special_handling` column (list-valued).

    Central definition of all recognized special-handling operations, so that
    preprocessing steps match against enum values instead of magic strings.
    """

    FFILL = (
        "ffill",
        "Forward-fill NaN cells in the source column (raw preprocessing).",
    )
    TIMEDELTA = (
        "timedelta",
        "Shift a datetime column by a +/- timedelta offset (raw preprocessing).",
    )
    CLASSIFY_SUBTYPE = (
        "CLASSIFY_SUBTYPE",
        "Subtype column: value is refined row-wise after aggregation "
        "(SubtypeClassification). Otherwise the mapped default is kept.",
    )
    GROUP_VALUES = (
        "GROUP_VALUES",
        "Group lexically similar values in this column to a canonical "
        "representative (ValueGrouper, stdlib difflib) during preprocessing. "
        "No model and no [embeddings] extra required.",
    )
    GROUP_VALUES_EMBEDDING = (
        "GROUP_VALUES_EMBEDDING",
        "Group semantically similar values in this column to a canonical "
        "representative (EmbeddingValueGrouper) during preprocessing. Requires "
        "the [embeddings] extra at runtime.",
    )
    EXTRACT_VALUE = (
        "EXTRACT_VALUE",
        "Extract one typed feature (e.g. a diameter or thread size) from the "
        "free text of this column with a regular expression (ValueExtractor) "
        "during preprocessing. Parameterized form only: "
        "{EXTRACT_VALUE: {pattern: ..., type: ..., ...}}.",
    )

    @classmethod
    def from_string(cls, string: str):
        return EventLogSpecialHandling[string]


def get_special_handling_options() -> list[str]:
    return [member.name for member in EventLogSpecialHandling]


if __name__ == "__main__":
    print(EventLogStandardClasses.ORDER.value)
    print(EventLogStandardClasses.ORDER.string)
    print(EventLogStandardClasses.ORDER.description)

    print(get_standard_classes())
    print(get_all_standard_attributes())
