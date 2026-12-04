# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the NaN-safe pkl segment dump.

``SerializedStateModel.to_json`` renders every segment with ``str``; a
non-finite float would appear as the bare name ``nan`` / ``inf``, which
the deserializer cannot parse back with ``ast.literal_eval`` (the Replay
of such a saved Dynamic State Model fails with "malformed node or
string").

Usage example:
    pytest -q ofact/twin/repository_services/serialization/test/test_to_json_non_finite_floats.py
"""

from ofact.twin.repository_services.deserialization.dynamic_state_model import (
    _parse_sm_value,
)
from ofact.twin.state_model.seralized_model import (
    SerializedStateModel,
    _replace_non_finite_floats,
)


def test_replace_non_finite_floats_handles_nested_segments():
    segment = {
        "attributes": {"Individual Attribute_9": float("nan")},
        "prices": [float("inf"), 2, ("a", float("-inf"))],
        "name": "order_pool",
    }

    cleaned = _replace_non_finite_floats(segment)

    assert cleaned == {
        "attributes": {"Individual Attribute_9": None},
        "prices": [None, 2, ("a", None)],
        "name": "order_pool",
    }


def test_replace_non_finite_floats_keeps_finite_values():
    cleaned = _replace_non_finite_floats({"price": 1.5, "urgent": True})
    assert cleaned == {"price": 1.5, "urgent": True}


def test_to_json_segment_parses_back_with_literal_eval():
    object_dict = {
        "order_pool": [
            {
                "identification": 56,
                "attributes": {"Individual Attribute_9": float("nan")},
            }
        ]
    }

    encoded = SerializedStateModel.to_json(object_dict)

    assert _parse_sm_value(encoded["order_pool"]) == [
        {"identification": 56, "attributes": {"Individual Attribute_9": None}}
    ]
