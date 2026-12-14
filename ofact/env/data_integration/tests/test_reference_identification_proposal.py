# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the reference identification proposal of the column mapping.

The proposal must reproduce the reference identifications of the existing
pipeline specs from their class / attribute mapping and source data, and stay
silent where the rule is not clear.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_reference_identification_proposal.py
"""

from pathlib import Path

import pytest
import yaml

from ofact.env.data_integration.integration_assistant.core.column_mapping import (
    _records,
    propose_reference_identifications,
)

_PROJECTS = Path(__file__).parents[4] / "projects"
_SPECS = [
    "t_shirt/models/generation/pipeline_spec.yaml",
    "t_shirt/models/generation/initial/pipeline_spec.yaml",
    "t_shirt/models/generation/one_month_later/pipeline_spec.yaml",
    "t_shirt/models/generation/simple/pipeline_spec.yaml",
    "tutorial/models/generation/pipeline_spec.yaml",
]


def _ident(value):
    if value is None or (isinstance(value, float) and value != value):
        return None
    return int(float(value))


def _project_root(spec_path: Path) -> Path:
    return next(p.parent for p in spec_path.parents if p.name == "models")


def _source_cases():
    for spec in _SPECS:
        spec_path = _PROJECTS / spec
        content = yaml.safe_load(spec_path.read_text())
        for source in content["data_sources"]:
            rows = [c for c in content["columns"] if c["source"] == source["source"]]
            yield pytest.param(spec_path, source, rows, id=f"{spec}:{source['source']}")


@pytest.mark.parametrize("spec_path, source, rows", list(_source_cases()))
def test_proposal_reproduces_the_references_of_the_spec(spec_path, source, rows):
    expected = {
        _ident(row["identification"]): _ident(row.get("reference identification"))
        for row in rows
        if _ident(row.get("reference identification")) is not None
    }
    unreferenced = [{**row, "reference identification": None} for row in rows]
    records = _records(_project_root(spec_path) / source["path"], None)

    assert propose_reference_identifications(unreferenced, records) == expected


def _row(ident, cls=None, attribute=None, external=None, reference=None):
    return {
        "identification": ident,
        "class": cls,
        "attribute": attribute,
        "external": external or f"column {ident}",
        "reference identification": reference,
    }


def test_a_reference_set_by_the_user_is_kept():
    rows = [
        _row(1, "PROCESS_EXECUTION"),
        _row(2, attribute="EXECUTION_START_TIME", reference=7),
    ]

    assert propose_reference_identifications(rows) == {}


def test_two_main_object_columns_give_no_proposal():
    rows = [
        _row(1, "PROCESS_EXECUTION"),
        _row(2, "PROCESS_EXECUTION"),
        _row(3, attribute="EXECUTION_START_TIME"),
    ]

    assert propose_reference_identifications(rows) == {}


def test_an_attribute_of_another_object_references_that_object():
    rows = [
        _row(1, "PROCESS_EXECUTION"),
        _row(2, "ORDER"),
        _row(3, attribute="ORDER_DATE"),
    ]

    assert propose_reference_identifications(rows) == {2: 1, 3: 2}


def test_a_type_column_follows_the_resource_with_the_same_empty_cells():
    rows = [
        _row(1, "PROCESS_EXECUTION", external="id"),
        _row(2, "STATIONARY_RESOURCE", external="machine a"),
        _row(3, "STATIONARY_RESOURCE", external="machine b"),
        _row(4, "RESOURCE_TYPE", "ENTITY_TYPE", external="type b"),
    ]
    records = [
        {"id": "1", "machine a": "m1", "machine b": "", "type b": ""},
        {"id": "2", "machine a": "m1", "machine b": "m2", "type b": "t2"},
    ]

    assert propose_reference_identifications(rows, records)[4] == 3


def test_a_type_column_without_source_rows_gets_no_proposal():
    rows = [
        _row(1, "PROCESS_EXECUTION"),
        _row(2, "STATIONARY_RESOURCE"),
        _row(3, "STATIONARY_RESOURCE"),
        _row(4, "RESOURCE_TYPE", "ENTITY_TYPE"),
    ]

    assert 4 not in propose_reference_identifications(rows)


def test_execution_attributes_without_an_execution_column_give_no_anchor():
    rows = [
        _row(1, "ORDER"),
        _row(2, "PROCESS_EXECUTION", "EXECUTION_START_TIME"),
        _row(3, "STATIONARY_RESOURCE"),
    ]

    assert propose_reference_identifications(rows) == {}


def test_a_type_column_without_attribute_follows_its_resource():
    rows = [
        _row(1, "PROCESS_EXECUTION", external="id"),
        _row(2, "STATIONARY_RESOURCE", external="machine a"),
        _row(3, "STATIONARY_RESOURCE", external="machine b"),
        _row(4, "RESOURCE_TYPE", external="type b"),
    ]
    records = [
        {"id": "1", "machine a": "m1", "machine b": "", "type b": ""},
        {"id": "2", "machine a": "m1", "machine b": "m2", "type b": "t2"},
    ]

    assert propose_reference_identifications(rows, records)[4] == 3
