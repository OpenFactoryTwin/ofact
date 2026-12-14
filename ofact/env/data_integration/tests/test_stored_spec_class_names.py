# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that every stored pipeline spec uses known class names.

Specs store the member names of ``EventLogStandardClasses``; a renamed member
(ADR 0061) must be migrated in every spec of ``projects/``.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_stored_spec_class_names.py
"""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardClasses,
)

_PROJECTS = Path(__file__).parents[4] / "projects"
_YAML_SPECS = sorted(
    p
    for pattern in ("**/generation/**/*.yaml", "**/generation/**/*.yml")
    for p in _PROJECTS.glob(pattern)
    if "review" not in p.parent.name
)
_EXCEL_SPECS = sorted(_PROJECTS.glob("**/generation/dsm.xlsx"))


def _class_values(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "class" and isinstance(value, str):
                yield value
            else:
                yield from _class_values(value)
    elif isinstance(node, list):
        for item in node:
            yield from _class_values(item)


def _unknown(names):
    return sorted({n for n in names if n not in EventLogStandardClasses.__members__})


@pytest.mark.parametrize(
    "spec_path", _YAML_SPECS, ids=lambda p: str(p.relative_to(_PROJECTS))
)
def test_yaml_spec_uses_known_class_names(spec_path):
    spec = yaml.safe_load(spec_path.read_text())

    assert _unknown(_class_values(spec)) == []


@pytest.mark.parametrize(
    "spec_path", _EXCEL_SPECS, ids=lambda p: str(p.relative_to(_PROJECTS))
)
def test_excel_spec_uses_known_class_names(spec_path):
    columns = pd.read_excel(spec_path, sheet_name="columns", header=1)

    assert _unknown(columns["class"].dropna().astype(str)) == []


def test_the_process_execution_class_keeps_its_string():
    assert EventLogStandardClasses["PROCESS_EXECUTION"].string == "ProcessExecution'"
