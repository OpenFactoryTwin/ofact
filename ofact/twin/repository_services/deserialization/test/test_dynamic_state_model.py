# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is a test for the event type handling during the process execution update
of the dynamic state model deserialization.

Usage example:
    pytest ofact/twin/repository_services/deserialization/test/test_dynamic_state_model.py -q
"""

from ofact.twin.repository_services.deserialization.dynamic_state_model import (
    DynamicStateModelDeserialization,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact.twin.state_model.processes import ProcessExecution


def _get_process_execution_from_dict(
    event_type: str | ProcessExecutionTypes,
) -> ProcessExecution:
    """Create a process execution from an object dict as stored by the serialization."""
    object_dict = {
        "version": "1.0.0",
        "object_type": "ProcessExecution",
        "identification": 835,
        "external_identifications": {},
        "_domain_specific_attributes": None,
        "required_parts": None,
        "_event_type": event_type,
        "process": "id.768",
        "_executed_start_time": 1751612400000000000,
        "_executed_end_time": 1751612402000000000,
        "_parts_involved": None,
        "_resources_used": None,
        "_main_resource": None,
        "_origin": None,
        "_destination": None,
        "_order": None,
        "_connected_process_execution": None,
        "etn_specification": False,
    }
    return ProcessExecution.from_dict(object_dict)


def test_process_execution_event_type_restored_from_enum_str():
    """The event type stored as the str of the enum member is mapped back to the member."""
    deserializer = DynamicStateModelDeserialization()

    plan_execution = deserializer._update_process_execution(
        _get_process_execution_from_dict("ProcessExecution.EventTypes.PLAN")
    )
    actual_execution = deserializer._update_process_execution(
        _get_process_execution_from_dict("ProcessExecution.EventTypes.ACTUAL")
    )

    assert plan_execution.event_type is ProcessExecutionTypes.PLAN
    assert actual_execution.event_type is ProcessExecutionTypes.ACTUAL


def test_process_execution_event_type_restored_from_member_name():
    """The event type stored as the member name only (legacy format) is mapped back, too."""
    deserializer = DynamicStateModelDeserialization()

    process_execution = deserializer._update_process_execution(
        _get_process_execution_from_dict("PLAN")
    )

    assert process_execution.event_type is ProcessExecutionTypes.PLAN


def test_process_execution_event_type_untouched_if_already_deserialized():
    """An already deserialized event type (enum member) is mapped back to the member."""
    deserializer = DynamicStateModelDeserialization()

    process_execution = deserializer._update_process_execution(
        _get_process_execution_from_dict(ProcessExecutionTypes.ACTUAL)
    )

    assert process_execution.event_type is ProcessExecutionTypes.ACTUAL
