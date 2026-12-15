# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that entry and exit edges lie on the rim of their resource (T-0343).

The body ``(x_min, x_max, y_min, y_max) = (15, 35, 10, 40)`` is the Main Warehouse of
the t_shirt factory (position (25, 25), width 20, length 30).

Usage example:
    pytest -q ofact/twin/repository_services/deserialization/test/test_access_edges.py
"""

from pathlib import Path

import pytest

from ofact.twin.repository_services.deserialization.static_state_model import (
    _edge_on_rim,
)
from ofact.twin.repository_services.persistence import deserialize_state_model

_ROOT = Path(__file__).resolve().parents[5]
_FACTORY = _ROOT / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
_BODY = (15, 35, 10, 40)


def test_edge_on_the_rim_stays_unchanged():
    assert _edge_on_rim([(15, 12), (15, 20)], _BODY) == ([(15, 12), (15, 20)], None)


def test_horizontal_edge_inside_moves_to_the_nearest_horizontal_side():
    edge, note = _edge_on_rim([(15, 35), (20, 35)], _BODY)

    assert edge == [(15, 40), (20, 40)]
    assert note.startswith("moved")


def test_vertical_edge_outside_moves_to_the_nearest_vertical_side():
    assert _edge_on_rim([(10, 20), (10, 25)], _BODY)[0] == [(15, 20), (15, 25)]


def test_moved_edge_is_clipped_to_the_body():
    assert _edge_on_rim([(10, 38), (40, 38)], _BODY)[0] == [(15, 40), (35, 40)]


def test_point_edge_on_the_rim_is_not_changed_but_named():
    edge, note = _edge_on_rim([(15, 30), (15, 30)], _BODY)

    assert edge == [(15, 30), (15, 30)]
    assert note == "point edge (one cell), not changed"


def test_point_edge_inside_moves_to_the_nearest_rim_point():
    edge, note = _edge_on_rim([(17, 30), (17, 30)], _BODY)

    assert edge == [(15, 30), (15, 30)]
    assert note.startswith("moved point edge")


def test_diagonal_edge_is_not_changed_but_named():
    edge, note = _edge_on_rim([(15, 10), (20, 15)], _BODY)

    assert edge == [(15, 10), (20, 15)]
    assert note == "diagonal edge, not changed"


def test_loading_moves_the_warehouse_edges_onto_its_rim():
    with pytest.warns(UserWarning, match="not on the rim"):
        state_model = deserialize_state_model(_FACTORY, persistence_format="xlsx")

    warehouse = next(
        r for r in state_model.get_stationary_resources() if r.name == "Main Warehouse"
    )
    assert warehouse.entry_edge == [(15, 40), (20, 40)]
    assert warehouse.exit_edge == [(25, 40), (30, 40)]


def test_loading_keeps_the_edges_of_a_storage_in_the_warehouse():
    with pytest.warns(UserWarning, match="not on the rim"):
        state_model = deserialize_state_model(_FACTORY, persistence_format="xlsx")

    storage = next(
        r for r in state_model.get_stationary_resources() if r.name == "Black T Shirt"
    )
    assert storage.situated_in.name == "Main Warehouse"
    assert storage.entry_edge == [(15, 35), (20, 35)]
