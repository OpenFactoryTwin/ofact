# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is a characterisation test of the event log attribute lookups.

It pins the member names and their ``.string`` values (stored in pipeline specs
and mapper files) and what each lookup place accepts, before the attribute
classes are split by domain object (ADR 0060).

Usage example:
    pytest -q ofact/env/data_integration/tests/test_event_log_attribute_lookup.py
"""

import pandas as pd
import pytest

from ofact.env.data_integration import mapper_initialization
from ofact.env.data_integration.integration_assistant.agent import session
from ofact.env.data_integration.integration_assistant.capabilities import agent_tools
from ofact.env.data_integration.integration_assistant.core import column_mapping
from ofact.env.data_integration.integration_assistant.proposal import proposal
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    get_all_standard_attributes,
)

_EVENT_ATTRIBUTES = {
    "PROCESS": "process",
    "ENTITY_TYPE": "entity_type",
    "SITUATED_IN": "situated_in",
    "EVENT_TIME_SINGLE": "event_time_single",
    "EVENT_TIME_TRACE": "event_time_trace",
    "EXECUTION_START_TIME": "executed_start_time",
    "EXECUTION_END_TIME": "executed_end_time",
    "EVENT_TYPE": "event_type",
    "CONNECTED_PROCESS_EXECUTION": "connected_process_execution",
    "ORIGIN": "origin",
    "DESTINATION": "destination",
    "MAIN_RESOURCE": "main_resource",
    "RESULTING_QUALITY": "resulting_quality",
    "INDIVIDUAL_ATTRIBUTE": "Individual Attribute",
}
_ORDER_ATTRIBUTES = {
    "ORDER_DATE": "order_date",
    "RELEASE_DATE_PLANNED": "release_date_planned",
    "RELEASE_DATE_ACTUAL": "release_date_actual",
    "DELIVERY_DATE_PLANNED": "delivery_date_planned",
    "DELIVERY_DATE_ACTUAL": "delivery_date_actual",
    "PRODUCT_CLASSES": "product_classes",
}
_RESOURCE_ATTRIBUTES = {"POSITION": "position", "WIDTH": "width", "LENGTH": "length"}
_ALL_ATTRIBUTES = {**_EVENT_ATTRIBUTES, **_ORDER_ATTRIBUTES, **_RESOURCE_ATTRIBUTES}
_WITHOUT_RESOURCE = {**_EVENT_ATTRIBUTES, **_ORDER_ATTRIBUTES}


def _attribute_column(name: str) -> pd.Series:
    return pd.Series({"attribute": name})


def test_all_standard_attributes_lists_every_member_once():
    names = get_all_standard_attributes()

    assert sorted(names) == sorted(_ALL_ATTRIBUTES)


@pytest.mark.parametrize("name, string", sorted(_ALL_ATTRIBUTES.items()))
def test_mapper_resolves_every_attribute_name_to_its_string(name, string):
    column = _attribute_column(name)

    assert mapper_initialization._parse_state_model_attribute(column) == string


def test_mapper_rejects_an_unknown_attribute_name():
    with pytest.raises(KeyError):
        mapper_initialization._parse_state_model_attribute(_attribute_column("NOPE"))


def test_proposal_accepts_the_strings_without_resource_attributes():
    assert proposal._VALID_ATTRIBUTES == frozenset(_WITHOUT_RESOURCE.values())


def test_session_maps_strings_to_names_without_resource_attributes():
    assert session._ATTR_STR_TO_NAME == {
        string: name for name, string in _WITHOUT_RESOURCE.items()
    }


@pytest.mark.parametrize("name", sorted(_WITHOUT_RESOURCE))
def test_session_keeps_a_known_attribute_name(name):
    assert session._to_excel_attr(name) == name


def test_session_drops_a_resource_attribute_name():
    assert session._to_excel_attr("POSITION") is None


def test_agent_vocabulary_lists_attributes_without_resource_attributes():
    attributes = agent_tools.get_vocabulary()["attributes"]

    assert {a["name"]: a["string"] for a in attributes} == _WITHOUT_RESOURCE


def test_column_mapping_maps_strings_to_names_of_every_attribute():
    assert column_mapping._ATTR_NAMES == {
        string: name for name, string in _ALL_ATTRIBUTES.items()
    }
