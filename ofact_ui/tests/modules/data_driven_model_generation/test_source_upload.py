# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the Data-Driven source upload callback.

It exercises ``upload_src_data`` and ``_scan_data_files`` as pure functions of
(contents, filename, adapter, project_path) against a temporary project
directory. Importing the module also registers all callbacks, so collection
doubles as an app-import smoke test (same pattern as ``test_view_callbacks.py``).

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_source_upload.py
"""

import base64

from ofact_ui.modules.data_driven_model_generation.callbacks.source_callbacks import (
    _scan_data_files,
    upload_src_data,
)


def _payload(b: bytes) -> str:
    return "data:application/octet-stream;base64," + base64.b64encode(b).decode()


def _values(options: list[dict]) -> set[str]:
    return {o["value"] for o in options}


def test_upload_writes_the_file_into_project_data(tmp_path):
    contents = _payload(b"id,city\n1,Bielefeld\n")
    result = upload_src_data(contents, "orders.csv", "csv", str(tmp_path))

    assert (tmp_path / "data" / "orders.csv").read_bytes() == b"id,city\n1,Bielefeld\n"
    assert "Uploaded & selected" in result[3].children
    assert result[2] == "data/orders.csv"


def test_upload_without_project_reports_a_hint(tmp_path):
    contents = _payload(b"x\n")
    result = upload_src_data(contents, "orders.csv", "csv", None)

    assert result[3].children.startswith("⚠️")
    assert not (tmp_path / "data").exists()


def test_upload_rejects_unsupported_suffixes(tmp_path):
    result = upload_src_data(_payload(b""), "movie.mkv", "Excel", str(tmp_path))

    assert "Unsupported file type" in result[3].children
    assert not (tmp_path / "data").exists()


def test_upload_without_adapter_selects_nothing(tmp_path):
    result = upload_src_data(
        _payload(b"a,b\n1,2\n"), "orders.xlsx", None, str(tmp_path)
    )

    assert (tmp_path / "data" / "orders.xlsx").is_file()
    assert result[2] is None
    assert "pick an adapter" in result[3].children


def test_upload_for_mssql_writes_but_does_not_select(tmp_path):
    result = upload_src_data(
        _payload(b"a,b\n1,2\n"), "orders.xlsx", "MSSQL", str(tmp_path)
    )

    assert (tmp_path / "data" / "orders.xlsx").is_file()
    assert result[2] is None


def test_scan_lists_only_matching_files(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.csv").write_text("x")
    (tmp_path / "data" / "b.xlsx").write_bytes(b"x")

    options, placeholder, reason = _scan_data_files("csv", str(tmp_path))
    assert _values(options) == {"data/a.csv"}
    assert placeholder == "Select file…"
    assert reason == "Select file…"

    options, _, _ = _scan_data_files("Excel", str(tmp_path))
    assert _values(options) == {"data/b.xlsx"}


def test_scan_reports_missing_folder_and_missing_project(tmp_path):
    assert _scan_data_files("csv", None)[2] == "Select a project first"
    assert _scan_data_files("csv", str(tmp_path))[2] == "No data/ folder in project"
    assert _scan_data_files(None, str(tmp_path))[2] == "Select file…"
    assert _scan_data_files("MSSQL", str(tmp_path))[2] == "Select file…"
