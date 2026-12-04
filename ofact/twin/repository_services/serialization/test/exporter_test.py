# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2022-2026
# This file was developed with AI assistance.
"""This file tests that a Static State Model survives export and import unchanged.

Import → export → import → export: both exports must have the same sheets with
the same content. A single export would hide mistakes that only show on the
second round. The rewrite uses the t_shirt model and temporary files instead of
the former relative paths and ``files/mini.xlsx`` (old format).

Usage example:
    pytest -q ofact/twin/repository_services/serialization/test/exporter_test.py
"""

from pathlib import Path

import pandas as pd

from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)

_T_SHIRT_XLSX = (
    Path(__file__).resolve().parents[5]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "t_shirt_factory.xlsx"
)


def _export(source: Path, target: Path) -> None:
    state_model = deserialize_state_model(
        source_file_path=source, deserialization_required=True
    )
    serialize_state_model(state_model=state_model, target_file_path=target)


def _sheets(path: Path) -> dict[str, list[tuple]]:
    """The rows of every sheet as text, in sorted order.

    The row order of a sheet follows unordered sets of objects and is no
    content; the first column (class) is a merged cell over consecutive rows,
    so it is filled down before the rows are compared.
    """
    sheets = {}
    with pd.ExcelFile(path) as workbook:
        for name in workbook.sheet_names:
            sheet = workbook.parse(name, header=None)
            sheet[sheet.columns[0]] = sheet[sheet.columns[0]].ffill()
            sheets[name] = sorted(
                tuple(str(cell) for cell in row)
                for row in sheet.itertuples(index=False)
            )
    return sheets


def test_a_second_export_equals_the_first(tmp_path):
    first, second = tmp_path / "first.xlsx", tmp_path / "second.xlsx"
    _export(_T_SHIRT_XLSX, first)
    _export(first, second)

    first_sheets, second_sheets = _sheets(first), _sheets(second)

    assert list(first_sheets) == list(second_sheets)
    for name, rows in first_sheets.items():
        assert rows == second_sheets[name], name
