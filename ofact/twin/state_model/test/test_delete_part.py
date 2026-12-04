# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests ``StateModel.delete_part`` (T-0226, F18).

A part whose entity type has a super entity type without own list in ``parts`` (t_shirt
"White Color") must be deleted without error.

Usage example:
    pytest -q ofact/twin/state_model/test/test_delete_part.py
"""

from pathlib import Path

import pytest

from ofact.twin.repository_services.persistence import deserialize_state_model

_FACTORY = (
    Path(__file__).resolve().parents[4]
    / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
)


@pytest.fixture(scope="module")
def state_model():
    return deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )


def _white_color(state_model):
    return [p for p in state_model.get_parts() if p.entity_type.name == "White Color"]


def test_the_case_exists(state_model):
    part = _white_color(state_model)[0]
    super_type = part.entity_type.super_entity_type
    assert super_type is not None and super_type not in state_model.parts


def test_part_with_a_super_type_without_list_is_deleted(state_model):
    part = _white_color(state_model)[0]
    state_model.delete_part(part)
    assert part not in state_model.get_parts()


def test_part_is_removed_from_the_super_type_list_too(state_model):
    part = _white_color(state_model)[1]
    super_type = part.entity_type.super_entity_type
    state_model.parts[super_type] = [part]
    state_model.delete_part(part)
    assert state_model.parts[super_type] == []
    assert part not in state_model.parts[part.entity_type]
