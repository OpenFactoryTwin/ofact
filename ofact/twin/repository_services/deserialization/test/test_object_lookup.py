# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the characterisation test of the object lookup in the Excel loader (T-0224).

The references between all objects of the deserialized t_shirt StateModel are compared
with a golden master written before the lookup was changed (F16).

Usage example:
    pytest -q ofact/twin/repository_services/deserialization/test/test_object_lookup.py
    OFACT_WRITE_GOLDEN=1 pytest -q ...  # rewrites the golden master
"""

import json
import os
import re
from collections import Counter
from enum import Enum
from pathlib import Path

from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact.twin.state_model.basic_elements import DigitalTwinObject

_ROOT = Path(__file__).resolve().parents[5]
_FACTORY = _ROOT / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
_GOLDEN = Path(__file__).parent / "golden/t_shirt_factory_references.json"


def _label(obj) -> str:
    ids = (getattr(obj, "external_identifications", None) or {}).get("static_model")
    # generated Parts carry a running number that depends on earlier tests
    label = re.sub(r" \d+$", "", ids[0]) if ids else "?"
    return f"{type(obj).__name__}:{label}"


def _plain(value):
    if isinstance(value, DigitalTwinObject):
        return _label(value)
    if isinstance(value, Enum):
        return str(value)
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value if not isinstance(value, float) or value == value else "nan"
    if isinstance(value, (list, tuple, set)):
        items = [_plain(v) for v in value]
        return sorted(items, key=str) if isinstance(value, set) else items
    if isinstance(value, dict):
        return sorted(([_plain(k), _plain(v)] for k, v in value.items()), key=str)
    return type(value).__name__


def references(state_model) -> list:
    """Every reachable DigitalTwinObject with its attributes as labels (identifications dropped)."""
    seen, todo, entries = set(), list(vars(state_model).values()), Counter()

    def visit(value):
        if isinstance(value, DigitalTwinObject):
            if id(value) not in seen:
                seen.add(id(value))
                todo.append(value)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(key)
                visit(item)

    for value in list(todo):
        todo.remove(value)
        visit(value)
    while todo:
        obj = todo.pop()
        attributes = {
            name: _plain(value)
            for name, value in sorted(vars(obj).items())
            if "identification" not in name
        }
        entries[json.dumps([_label(obj), attributes], sort_keys=True, default=str)] += 1
        for value in vars(obj).values():
            visit(value)
    return sorted([entry, count] for entry, count in entries.items())


def test_references_match_the_golden_master():
    state_model = deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )
    current = references(state_model)
    if os.getenv("OFACT_WRITE_GOLDEN") == "1":
        _GOLDEN.write_text(json.dumps(current, indent=0, ensure_ascii=False))
    assert current == json.loads(_GOLDEN.read_text())
