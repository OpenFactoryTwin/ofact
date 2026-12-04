# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the test suite for the ROOT_DIR token in gold-sample files.

It covers loading and saving gold-sample yml files whose ``source`` records
its path with the ``${ROOT_DIR}`` token: loading expands the token against the
repo root, saving re-serializes it, and plain (token-free) sources pass
through unchanged on both sides.
Usage: pytest ofact/env/data_integration/tests/test_gold_sample_root_dir_token.py
"""

from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
    GoldSample,
    GoldSampleEntry,
    load_gold_sample,
    save_gold_sample,
)
from ofact.paths import ROOT_DIR, ROOT_DIR_TOKEN

_ENTRY = {"value": "Drehen", "label_a": None, "label_b": None, "label": None}


def _document(source):
    """Build a minimal valid gold-sample document with the given source."""
    return {
        "source": source,
        "column": "Kurztext",
        "annotators": ["Anja"],
        "entries": [dict(_ENTRY)],
    }


def _write(path, document):
    """Dump a gold-sample document as yml like the project files."""
    import yaml

    path.write_text(
        yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_load_expands_root_dir_token_in_source(tmp_path):
    """A ${ROOT_DIR} source resolves to the absolute path on load."""
    path = _write(
        tmp_path / "gold.yml",
        _document(f"{ROOT_DIR_TOKEN}/projects/tk_uhde/initial.yml"),
    )
    sample = load_gold_sample(path)
    assert sample.source == str(ROOT_DIR / "projects/tk_uhde/initial.yml")


def test_load_keeps_token_free_source_unchanged(tmp_path):
    """A project-relative source string passes through without change."""
    path = _write(tmp_path / "gold.yml", _document("data/proxia.csv"))
    sample = load_gold_sample(path)
    assert sample.source == "data/proxia.csv"


def test_save_serializes_repo_root_source_with_token(tmp_path):
    """An absolute source under ROOT_DIR is written back in token form."""
    sample = GoldSample(
        source=str(ROOT_DIR / "projects/tk_uhde/initial.yml"),
        column="Kurztext",
        annotators=["Anja"],
        entries=[GoldSampleEntry(**_ENTRY)],
    )
    path = tmp_path / "gold.yml"
    save_gold_sample(sample, path)
    assert load_gold_sample(path).source == sample.source
    assert ROOT_DIR_TOKEN in path.read_text(encoding="utf-8")


def test_save_keeps_relative_source_plain(tmp_path):
    """A relative source stays a plain string in the written file."""
    sample = GoldSample(
        source="data/proxia.csv",
        column="Kurztext",
        annotators=["Anja"],
        entries=[GoldSampleEntry(**_ENTRY)],
    )
    path = tmp_path / "gold.yml"
    save_gold_sample(sample, path)
    assert "data/proxia.csv" in path.read_text(encoding="utf-8")
    assert ROOT_DIR_TOKEN not in path.read_text(encoding="utf-8")


def test_save_passes_existing_token_through(tmp_path):
    """A source that already carries the token stays token-carrying."""
    token_form = f"{ROOT_DIR_TOKEN}/projects/tk_uhde/initial.yml"
    sample = GoldSample(
        source=token_form,
        column="Kurztext",
        annotators=["Anja"],
        entries=[GoldSampleEntry(**_ENTRY)],
    )
    path = tmp_path / "gold.yml"
    save_gold_sample(sample, path)
    document = path.read_text(encoding="utf-8")
    assert token_form in document
    assert "Path(" not in document
