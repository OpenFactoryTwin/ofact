# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the Part labels of the static export (user, 2026-12-02).

Equal parts get one label again and become one row with ``amount``; only the
suffix the import added (`` <identification>``) is taken away, a label that was
individual before (e.g. a part number) stays; equally named parts with
different parameters get ``_2``, ``_3`` … .

Usage example:
    pytest -q ofact/twin/repository_services/serialization/test/test_part_labels.py
"""

import pandas as pd

from ofact.twin.repository_services.serialization.static_state_model import (
    aggregate_part_rows,
    relabel_part_references,
)


def _parts(rows):
    return pd.DataFrame(
        rows,
        columns=["label", "external_identifications", "entity_type", "situated_in"],
    )


def test_equal_parts_share_the_label_from_before_the_import():
    parts = _parts(
        [
            ("shirt_pa 11", "{'static_model': ['_shirt_pa 11']}", "shirt_et", "s1"),
            ("shirt_pa 12", "{'static_model': ['_shirt_pa 12']}", "shirt_et", "s1"),
        ]
    )

    rows, mapping = aggregate_part_rows(
        parts, {"shirt_pa 11": "shirt_pa", "shirt_pa 12": "shirt_pa"}
    )

    assert list(rows["label"]) == ["shirt_pa", "shirt_pa"]
    assert set(rows["external_identifications"]) == {"{'static_model': ['_shirt_pa']}"}
    assert mapping == {"shirt_pa 11": "shirt_pa", "shirt_pa 12": "shirt_pa"}


def test_a_label_that_was_individual_before_stays():
    parts = _parts(
        [("PN-4711 5", None, "shirt_et", "s1"), ("x 168 7", None, "shirt_et", "s1")]
    )

    rows, _ = aggregate_part_rows(parts, {"PN-4711 5": "PN-4711", "x 168 7": "x 168"})

    assert sorted(rows["label"]) == ["PN-4711", "x 168"]


def test_equally_named_parts_with_other_parameters_are_numbered():
    parts = _parts(
        [
            ("shirt_pa 1", None, "shirt_et", "storage"),
            ("shirt_pa 2", None, "shirt_et", "storage"),
            ("shirt_pa 3", None, "shirt_et", "printer"),
        ]
    )
    import_labels = {f"shirt_pa {i}": "shirt_pa" for i in (1, 2, 3)}

    _, mapping = aggregate_part_rows(parts, import_labels)

    assert mapping["shirt_pa 1"] == mapping["shirt_pa 2"] == "shirt_pa"
    assert mapping["shirt_pa 3"] == "shirt_pa_2"


def test_the_label_does_not_grow_on_a_second_export():
    first, _ = aggregate_part_rows(
        _parts([("shirt_pa 1", None, "shirt_et", "s1")]), {"shirt_pa 1": "shirt_pa"}
    )
    second, _ = aggregate_part_rows(
        _parts([("shirt_pa 9", None, "shirt_et", "s1")]), {"shirt_pa 9": "shirt_pa"}
    )

    assert list(first["label"]) == list(second["label"]) == ["shirt_pa"]


def test_references_name_each_new_label_once():
    storages = pd.DataFrame(
        {"stored_entities": [["shirt_pa 1", "shirt_pa 2", "ink_pa 3"]]}
    )

    relabeled = relabel_part_references(
        storages,
        {"shirt_pa 1": "shirt_pa", "shirt_pa 2": "shirt_pa", "ink_pa 3": "ink_pa"},
    )

    assert relabeled["stored_entities"][0] == ["shirt_pa", "ink_pa"]
