# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""Tests for ValueGrouper and ValueGroupingConfig.

This file is a unit test module for value similarity grouping: the stdlib
kernel and the bare GROUP_VALUES special_handling token wiring (T-0065)
through EventLogPreprocessing. The token path is hermetic by construction
(stdlib difflib only, no model, no network); the one side-by-side case with
GROUP_VALUES_EMBEDDING overrides _embed with deterministic stub vectors.
Usage: pytest ofact/env/data_integration/tests/test_value_grouping.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ofact.env.data_integration.mapper_initialization import _parse_special_handling
from ofact.env.data_integration.preprocessing.data_entry_mapping import DataEntryMapping
from ofact.env.data_integration.preprocessing.preprocessing.preprocessing import (
    EventLogPreprocessing,
)
from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
    EmbeddingValueGrouper,
    ValueGrouper,
    ValueGroupingConfig,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
)


# --- Config defaults ---


def test_config_defaults():
    """ValueGroupingConfig has the expected default values."""
    config = ValueGroupingConfig()
    assert config.similarity_threshold == 0.85
    assert config.normalize_case is True
    assert config.normalize_whitespace is True
    assert config.strip_parenthetical_suffix is False
    assert config.normalize_non_alphanumeric is True
    assert config.custom_overrides is None


def test_default_config_when_none_passed():
    """ValueGrouper(None) uses ValueGroupingConfig defaults."""
    grouper = ValueGrouper(None)
    assert grouper.config.similarity_threshold == 0.85
    assert grouper.config.normalize_case is True


# --- Empty and single-value input ---


def test_empty_input_returns_empty_dict():
    """Empty list returns an empty mapping."""
    assert ValueGrouper().group([]) == {}


def test_single_value_maps_to_itself():
    """A single value maps to itself."""
    assert ValueGrouper().group(["solo"]) == {"solo": "solo"}


# --- Normalization options ---


def test_normalize_case_on():
    """With case normalization, 'Foo' and 'foo' merge to the most frequent."""
    result = ValueGrouper().group(["foo", "Foo", "foo"])
    assert result == {"foo": "foo", "Foo": "foo"}


def test_normalize_case_off():
    """Without case normalization, 'Foo' and 'foo' stay separate."""
    config = ValueGroupingConfig(normalize_case=False)
    result = ValueGrouper(config).group(["Foo", "foo"])
    assert result == {"Foo": "Foo", "foo": "foo"}


def test_normalize_whitespace_on():
    """With whitespace normalization, 'a  b' and 'a b' merge."""
    result = ValueGrouper().group(["a  b", "a b", "a b"])
    assert result == {"a  b": "a b", "a b": "a b"}


def test_normalize_non_alphanumeric_on():
    """With non-alphanumeric normalization, 'a-b' and 'a b' merge."""
    result = ValueGrouper().group(["a-b", "a b"])
    assert result == {"a-b": "a b", "a b": "a b"}


def test_normalize_non_alphanumeric_off():
    """Without non-alphanumeric normalization, 'a-b' and 'a b' stay separate."""
    config = ValueGroupingConfig(normalize_non_alphanumeric=False)
    result = ValueGrouper(config).group(["a-b", "a b"])
    assert result == {"a-b": "a-b", "a b": "a b"}


def test_strip_parenthetical_suffix_on():
    """With suffix stripping, values differing only in (...) merge."""
    config = ValueGroupingConfig(strip_parenthetical_suffix=True)
    result = ValueGrouper(config).group(["X (aaaaaaa)", "X (bbbbbbb)"])
    assert result == {
        "X (aaaaaaa)": "X (aaaaaaa)",
        "X (bbbbbbb)": "X (aaaaaaa)",
    }


def test_strip_parenthetical_suffix_off():
    """Without suffix stripping, values with long different (...) stay separate."""
    result = ValueGrouper().group(["X (aaaaaaa)", "X (bbbbbbb)"])
    assert result == {
        "X (aaaaaaa)": "X (aaaaaaa)",
        "X (bbbbbbb)": "X (bbbbbbb)",
    }


# --- Similarity threshold ---


def test_high_threshold_prevents_merge():
    """Threshold 1.0 prevents merging near-typos."""
    config = ValueGroupingConfig(similarity_threshold=1.0)
    result = ValueGrouper(config).group(["Fertigdrehen", "Fertigdrehn"])
    assert result == {
        "Fertigdrehen": "Fertigdrehen",
        "Fertigdrehn": "Fertigdrehn",
    }


def test_low_threshold_merges_more():
    """Threshold 0.0 merges even dissimilar values into one cluster."""
    config = ValueGroupingConfig(similarity_threshold=0.0)
    result = ValueGrouper(config).group(["abc", "xyz"])
    assert result == {"abc": "abc", "xyz": "abc"}


def test_difflib_near_typos():
    """Minor typos merge at the default 0.85 threshold."""
    result = ValueGrouper().group(["Fertigdrehen", "Fertigdrehn"])
    assert result == {
        "Fertigdrehen": "Fertigdrehen",
        "Fertigdrehn": "Fertigdrehen",
    }


# --- Canonical-value selection ---


def test_canonical_is_most_frequent():
    """The canonical is the most frequent original form."""
    result = ValueGrouper().group(["test_aa", "test_aa", "test_ab"])
    assert result == {"test_aa": "test_aa", "test_ab": "test_aa"}


def test_canonical_tie_break_alphabetical():
    """Ties in frequency are broken alphabetically (ascending)."""
    result = ValueGrouper().group(["testing_a", "testing_b"])
    assert result == {"testing_a": "testing_a", "testing_b": "testing_a"}


def test_duplicates_in_frequency():
    """Duplicate originals do not produce duplicate keys in the result."""
    result = ValueGrouper().group(["a", "a", "b", "b"])
    assert len(result) == 2
    assert result["a"] == "a"
    assert result["b"] == "b"


# --- Custom overrides ---


def test_custom_overrides_applied_after_grouping():
    """Custom overrides remap a grouped value after similarity matching."""
    config = ValueGroupingConfig(custom_overrides={"foo": "CUSTOM"})
    result = ValueGrouper(config).group(["foo", "foo", "Foo", "bar"])
    assert result["foo"] == "CUSTOM"
    assert result["Foo"] == "foo"
    assert result["bar"] == "bar"


def test_custom_override_solo_value():
    """Custom overrides apply even to values that were alone in a cluster."""
    config = ValueGroupingConfig(custom_overrides={"unique": "OVERRIDE"})
    result = ValueGrouper(config).group(["unique"])
    assert result == {"unique": "OVERRIDE"}


def test_custom_overrides_none():
    """custom_overrides=None does not raise and leaves the result unchanged."""
    config = ValueGroupingConfig(custom_overrides=None)
    result = ValueGrouper(config).group(["foo", "bar"])
    assert result == {"foo": "foo", "bar": "bar"}


# --- German umlauts ---


def test_german_umlauts_preserved():
    """German umlauts survive non-alphanumeric normalization unchanged."""
    result = ValueGrouper().group(["äöü", "aou"])
    assert result == {"äöü": "äöü", "aou": "aou"}


# --- T-0065: fixtures for the bare GROUP_VALUES token wiring ---


def _special_handling_column(raw) -> pd.Series:
    """Build a one-cell special_handling column like the mapping sheet."""
    return pd.Series({"special_handling": raw})


def _mapper(special_handling: list, identification: int) -> DataEntryMapping:
    """Build a Kurztext->Process.PROCESS mapper with the given special_handling."""
    return DataEntryMapping(
        external_name="Kurztext",
        identification=identification,
        state_model_class="Process",
        state_model_attribute="PROCESS",
        special_handling=special_handling,
        replacing=(None, None),
    )


# cos(aa, bb) = 0.8, cos(bb, cc) = 0.6, cos(aa, cc) = 0.0
_STUB_VECTORS = {"aa": [1.0, 0.0], "bb": [1.0, 0.75], "cc": [0.0, 1.0]}


def _stub_embeddings(monkeypatch) -> None:
    """Patch EmbeddingValueGrouper._embed with deterministic stub vectors."""

    def _stub_embed(self, values):
        return np.array([_STUB_VECTORS[v] for v in values], dtype=float)

    monkeypatch.setattr(EmbeddingValueGrouper, "_embed", _stub_embed)


# --- T-0065: GROUP_VALUES token registration ---


def test_group_values_token_registered_in_special_handling_enum():
    """GROUP_VALUES is a registered EventLogSpecialHandling token."""
    assert EventLogSpecialHandling.GROUP_VALUES.string == "GROUP_VALUES"


def test_group_values_token_listed_in_pipeline_building_blocks_yaml():
    """The token is an exact option under special_handling_options in the yaml."""
    yaml_path = Path(__file__).resolve().parents[1] / "pipeline_building_blocks.yaml"
    text = yaml_path.read_text(encoding="utf-8")
    assert "\n  - GROUP_VALUES\n" in text


def test_group_values_dict_form_rejected_at_parse_time():
    """A dict entry for a token without parameters (e.g. ffill) fails loudly.

    GROUP_VALUES itself takes lexical parameters (similarity_threshold, ...) since
    the lexical grouping feature, so its dict form is valid; the loud rejection
    applies to genuinely parameterless tokens.
    """
    raw = '[{"ffill": {}}]'
    with pytest.raises(ValueError, match="takes no parameters"):
        _parse_special_handling(_special_handling_column(raw))


# --- T-0065: is_value_grouping detection ---


def test_is_value_grouping_detects_bare_token():
    """is_value_grouping() flags mappers carrying the bare token."""
    assert _mapper(["GROUP_VALUES"], 60).is_value_grouping()
    assert _mapper(["ffill", "GROUP_VALUES"], 61).is_value_grouping()


def test_is_value_grouping_false_without_the_token():
    """Mappers without the bare difflib token are not flagged."""
    assert not _mapper(None, 62).is_value_grouping()
    assert not _mapper([], 63).is_value_grouping()
    assert not _mapper(["ffill"], 64).is_value_grouping()
    assert not _mapper(["GROUP_VALUES_EMBEDDING"], 65).is_value_grouping()
    embedding_dict = [{"GROUP_VALUES_EMBEDDING": {"similarity_threshold": 0.9}}]
    assert not _mapper(embedding_dict, 66).is_value_grouping()


# --- T-0065: preprocess grouping step ---


def test_preprocess_groups_difflib_flagged_column():
    """A GROUP_VALUES column collapses lexical near-duplicates to the canon."""
    mapper = _mapper(["GROUP_VALUES"], 67)
    column = mapper.get_new_column_name()
    frame = pd.DataFrame({column: ["Fertigdrehen", "Fertigdrehn", "Fertigdrehen"]})

    result = EventLogPreprocessing([mapper]).preprocess(frame, store=False)

    assert result[column].tolist() == ["Fertigdrehen"] * 3


def test_preprocess_difflib_grouping_preserves_nan():
    """NaN cells in a grouped column are preserved, not force-cast to strings."""
    mapper = _mapper(["GROUP_VALUES"], 68)
    column = mapper.get_new_column_name()
    frame = pd.DataFrame(
        {column: [np.nan, "Fertigdrehen", "Fertigdrehn"], "keep": ["a", "b", "c"]}
    )

    result = EventLogPreprocessing([mapper]).preprocess(frame, store=False)

    assert result[column].isna().tolist() == [True, False, False]
    assert result[column].dropna().tolist() == ["Fertigdrehen", "Fertigdrehen"]


def test_preprocess_difflib_grouping_skips_missing_and_empty_columns():
    """Absent or all-NaN flagged columns are skipped without an error."""
    empty = _mapper(["GROUP_VALUES"], 69)
    missing = _mapper(["GROUP_VALUES"], 70)
    frame = pd.DataFrame(
        {empty.get_new_column_name(): [np.nan, np.nan], "keep": ["a", "b"]}
    )

    result = EventLogPreprocessing([missing, empty]).preprocess(frame, store=False)

    assert result[empty.get_new_column_name()].isna().all()
    assert missing.get_new_column_name() not in result.columns


def test_preprocess_leaves_unflagged_columns_unchanged():
    """Grouping is opt-in: columns without a grouping token keep raw values."""
    mapper = _mapper(["ffill"], 71)
    column = mapper.get_new_column_name()
    frame = pd.DataFrame({column: ["Fertigdrehen", "Fertigdrehn"]})

    result = EventLogPreprocessing([mapper]).preprocess(frame, store=False)

    assert result[column].tolist() == ["Fertigdrehen", "Fertigdrehn"]


def test_preprocess_rejects_column_flagged_with_both_grouping_tokens():
    """GROUP_VALUES and GROUP_VALUES_EMBEDDING together fail before grouping."""
    valid = _mapper(["GROUP_VALUES"], 72)
    conflicting = _mapper(["GROUP_VALUES", "GROUP_VALUES_EMBEDDING"], 73)
    valid_column = valid.get_new_column_name()
    conflict_column = conflicting.get_new_column_name()
    frame = pd.DataFrame(
        {
            conflict_column: ["Montage", "Mntage"],
            valid_column: ["Fertigdrehen", "Fertigdrehn"],
        }
    )

    with pytest.raises(
        ValueError, match="carry both GROUP_VALUES and GROUP_VALUES_EMBEDDING"
    ):
        EventLogPreprocessing([valid, conflicting]).preprocess(frame, store=False)

    # preprocess mutates the frame in place, so unchanged near-duplicate
    # values prove the conflict check fired before any grouping ran
    assert frame[valid_column].tolist() == ["Fertigdrehen", "Fertigdrehn"]
    assert frame[conflict_column].tolist() == ["Montage", "Mntage"]


def test_preprocess_runs_difflib_and_embedding_groupers_side_by_side(monkeypatch):
    """Both grouping tokens work together on different columns in one run."""
    _stub_embeddings(monkeypatch)
    lexical = _mapper(["GROUP_VALUES"], 74)
    semantic = _mapper(["GROUP_VALUES_EMBEDDING"], 75)
    lexical_column = lexical.get_new_column_name()
    semantic_column = semantic.get_new_column_name()
    frame = pd.DataFrame(
        {
            lexical_column: ["Fertigdrehen", "Fertigdrehn", "Fertigdrehen"],
            semantic_column: ["aa", "bb", "cc"],
        }
    )

    result = EventLogPreprocessing([lexical, semantic]).preprocess(frame, store=False)

    assert result[lexical_column].tolist() == ["Fertigdrehen"] * 3
    assert result[semantic_column].tolist() == ["aa", "aa", "cc"]
