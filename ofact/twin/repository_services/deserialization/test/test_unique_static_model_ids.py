# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that duplicated ``static_model`` ids do not lose objects (T-0225, F17).

Two TransformationModel rows of a copy of the t_shirt factory get the same external id,
as in the bicycle factory. Loading warns and gives each row its label as id; saving and
loading again keeps every EntityTransformationNode.

Usage example:
    pytest -q ofact/twin/repository_services/deserialization/test/test_unique_static_model_ids.py
"""

import shutil
from pathlib import Path

import pytest
from openpyxl import load_workbook

from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)
from ofact.twin.state_model.basic_elements import DigitalTwinObject
from ofact.twin.state_model.processes import EntityTransformationNode

_ROOT = Path(__file__).resolve().parents[5]
_FACTORY = _ROOT / "projects/t_shirt/models/state/t_shirt_factory.xlsx"

_DUPLICATE_LABEL_XLSX = (
    Path(__file__).resolve().parent / "data" / "t_shirt_factory_duplicate_label.xlsx"
)


def _duplicate_an_id(path: Path) -> tuple[str, str]:
    """Give the second node row the external id of the first; return both labels."""
    workbook = load_workbook(path)
    sheet = workbook["TransformationModel"]
    rows = list(sheet.iter_rows())
    header = next(
        r for r in rows if any(c.value == "external_identifications" for c in r)
    )
    column = next(c.column - 1 for c in header if c.value == "external_identifications")
    body = [r for r in rows[header[0].row :] if r[1].value and r[column].value]
    first, second = body[0], body[1]
    second[column].value = first[column].value
    workbook.save(path)
    return str(first[1].value), str(second[1].value)


def _nodes(state_model) -> list:
    seen, todo, nodes = set(), list(vars(state_model).values()), []
    while todo:
        value = todo.pop()
        if isinstance(value, (list, tuple, set)):
            todo.extend(value)
        elif isinstance(value, dict):
            todo.extend(value.keys())
            todo.extend(value.values())
        elif isinstance(value, DigitalTwinObject) and id(value) not in seen:
            seen.add(id(value))
            if isinstance(value, EntityTransformationNode):
                nodes.append(value)
            todo.extend(vars(value).values())
    return nodes


def _ids(nodes) -> list:
    return sorted(n.external_identifications["static_model"][0] for n in nodes)


@pytest.fixture
def duplicated(tmp_path):
    path = tmp_path / "t_shirt_factory.xlsx"
    shutil.copy(_FACTORY, path)
    return path, _duplicate_an_id(path)


def test_loading_warns_and_gives_each_row_its_label(duplicated):
    path, (first, second) = duplicated
    with pytest.warns(UserWarning, match="static_model"):
        state_model = deserialize_state_model(
            source_file_path=path, deserialization_required=True
        )
    ids = _ids(_nodes(state_model))
    assert f"_{first}" in ids and f"_{second}" in ids
    assert len(ids) == len(set(ids))


def test_saving_and_loading_keeps_every_node(duplicated, tmp_path):
    path, _ = duplicated
    with pytest.warns(UserWarning):
        loaded = deserialize_state_model(
            source_file_path=path, deserialization_required=True
        )
    target = tmp_path / "saved.xlsx"
    serialize_state_model(loaded, target)
    reloaded = deserialize_state_model(
        source_file_path=target, deserialization_required=True
    )
    assert _ids(_nodes(reloaded)) == _ids(_nodes(loaded))


def test_serializer_warns_instead_of_dropping_silently(duplicated, tmp_path):
    path, _ = duplicated
    with pytest.warns(UserWarning):
        loaded = deserialize_state_model(
            source_file_path=path, deserialization_required=True
        )
    nodes = _nodes(loaded)
    nodes[1].external_identifications = dict(nodes[0].external_identifications)
    with pytest.warns(UserWarning, match="several different objects"):
        serialize_state_model(loaded, tmp_path / "saved.xlsx")


def test_a_label_used_as_id_elsewhere_gets_a_free_variant():
    with pytest.warns(UserWarning, match="static_model id"):
        # the project file was cleaned in E-025; this copy keeps the duplicate label
        state_model = deserialize_state_model(
            source_file_path=_DUPLICATE_LABEL_XLSX,
            deserialization_required=True,
        )
    ids = [
        process.external_identifications["static_model"][0]
        for process in state_model.get_all_processes()
    ]
    assert len(ids) == len(set(ids))
    assert "_double_screen_printing_vap__2" in ids


def test_the_old_id_is_kept_as_second_entry(duplicated):
    path, (first, second) = duplicated
    with pytest.warns(UserWarning):
        state_model = deserialize_state_model(
            source_file_path=path, deserialization_required=True
        )
    ids = {
        tuple(n.external_identifications["static_model"]) for n in _nodes(state_model)
    }
    assert (f"_{second}", f"_{first}") in ids


def test_a_saved_model_loads_without_warning(duplicated, tmp_path, recwarn):
    path, _ = duplicated
    with pytest.warns(UserWarning):
        loaded = deserialize_state_model(
            source_file_path=path, deserialization_required=True
        )
    serialize_state_model(loaded, tmp_path / "saved.xlsx")
    recwarn.clear()
    deserialize_state_model(
        source_file_path=tmp_path / "saved.xlsx", deserialization_required=True
    )
    assert not [w for w in recwarn if "static_model id" in str(w.message)]
