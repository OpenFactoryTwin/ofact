# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""Tests for EmbeddingValueGrouper and the GROUP_VALUES_EMBEDDING pipeline step.

This file is a test module for embedding-based value grouping.
The real model is never loaded: ``_embed`` (the only network touchpoint) is
overridden with deterministic vectors, so the suite runs without the
``[embeddings]`` extra and without any model download.
Usage: pytest ofact/env/data_integration/tests/test_embedding_value_grouping.py
"""

import json
import logging
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from ofact.env.data_integration.mapper_initialization import (
    _embedding_parameter_names,
)
from ofact.env.data_integration.preprocessing.data_entry_mapping import (
    DataEntryMapping,
)
from ofact.env.data_integration.preprocessing.preprocessing.preprocessing import (
    EventLogPreprocessing,
)
from ofact.env.data_integration.preprocessing.preprocessing import (
    value_grouping,
)
from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
    _EMPTY_SWEEP_REPORT,
    _EmbeddingStrategy,
    _LABELLER_CHUNK_SIZE,
    _LlmStrategy,
    _TaxonomyStrategy,
    EmbeddingValueGrouper,
    EmbeddingValueGroupingConfig,
    LlmValueGrouper,
    LlmValueGroupingConfig,
    TaxonomyGrouper,
    TaxonomyValueGroupingConfig,
    ValueGroupingStrategy,
    custom_overrides_snippet,
    frequency_report,
    load_frozen_grouping,
    run_matrix,
    save_frozen_grouping,
    sweep_thresholds,
    sweep_thresholds_groups,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
)


# ── Deterministic embedding stub ──────────────────────────────────────────────


def _stub_grouper(vectors, config=None):
    """Return an EmbeddingValueGrouper whose ``_embed`` returns fixed vectors.

    ``vectors`` maps each value to a list of floats. Values sharing the same
    vector land in one cluster; orthogonal vectors stay separate.
    """
    captured = []

    class _Stub(EmbeddingValueGrouper):
        def _embed(self, values):
            captured.append(list(values))
            return np.array([vectors[v] for v in values], dtype=float)

    grouper = _Stub(config)
    return grouper, captured


# Similar = identical vector (cosine 1.0 >= 0.75); separate = orthogonal (0.0).
_VEC_A = [1.0, 0.0]
_VEC_B = [0.0, 1.0]

# cos(aa, bb) = 0.8, cos(bb, cc) = 0.6, cos(aa, cc) = 0.0
_CHAIN_VECTORS = {"aa": [1.0, 0.0], "bb": [1.0, 0.75], "cc": [0.0, 1.0]}

# 45 degrees between the axes: equal cosine (~0.7071) to both axis vectors.
_DIAG_VECTOR = [2**0.5 / 2, 2**0.5 / 2]


# --- Config defaults ---


def test_embedding_config_defaults():
    """EmbeddingValueGroupingConfig has the expected default values."""
    config = EmbeddingValueGroupingConfig()
    assert config.model_name == "paraphrase-multilingual-MiniLM-L12-v2"
    assert config.similarity_threshold == 0.75
    assert config.linkage == "leader"
    assert config.fold_near_duplicates_first is True
    assert config.fold_similarity_threshold == 0.85
    assert config.embed_normalized is False
    assert config.min_share == 0.0
    assert config.other_label == "Other"
    assert config.custom_overrides is None


def test_config_rejects_invalid_linkage():
    """A linkage outside {"single", "leader"} fails eagerly."""
    with pytest.raises(ValueError):
        EmbeddingValueGroupingConfig(linkage="complete")


def test_embedding_default_config_when_none_passed():
    """EmbeddingValueGrouper(None) uses EmbeddingValueGroupingConfig defaults."""
    grouper = EmbeddingValueGrouper(None)
    assert grouper.config.similarity_threshold == 0.75
    assert grouper.config.fold_near_duplicates_first is True


# --- Empty and single-value input ---


def test_embedding_empty_input_returns_empty_dict():
    """Empty list returns an empty mapping."""
    assert EmbeddingValueGrouper().group([]) == {}


def test_embedding_single_value_maps_to_itself():
    """A single value maps to itself."""
    grouper, _ = _stub_grouper({"solo": _VEC_A})
    assert grouper.group(["solo"]) == {"solo": "solo"}


# --- Clustering by cosine similarity ---


def test_embedding_similar_values_grouped_to_most_frequent():
    """Values with identical embeddings merge; canonical is the most frequent."""
    vectors = {"Drehen": _VEC_A, "Drehen Rohr": _VEC_A}
    grouper, _ = _stub_grouper(
        vectors, EmbeddingValueGroupingConfig(fold_near_duplicates_first=False)
    )
    result = grouper.group(["Drehen Rohr", "Drehen", "Drehen"])
    assert result == {"Drehen": "Drehen", "Drehen Rohr": "Drehen"}


def test_embedding_dissimilar_values_stay_separate():
    """Values with orthogonal embeddings stay in separate clusters."""
    vectors = {"Drehen": _VEC_A, "Sägen": _VEC_B}
    grouper, _ = _stub_grouper(
        vectors, EmbeddingValueGroupingConfig(fold_near_duplicates_first=False)
    )
    result = grouper.group(["Drehen", "Sägen"])
    assert result == {"Drehen": "Drehen", "Sägen": "Sägen"}


# --- Canonical-value selection ---


def test_embedding_canonical_is_most_frequent():
    """Within a cluster the canonical is the most frequent original form."""
    vectors = {"a1": _VEC_A, "a2": _VEC_A, "a3": _VEC_A, "b1": _VEC_B}
    grouper, _ = _stub_grouper(
        vectors, EmbeddingValueGroupingConfig(fold_near_duplicates_first=False)
    )
    result = grouper.group(["a2", "a2", "a2", "a1", "a3", "b1"])
    assert result["a1"] == "a2"
    assert result["a2"] == "a2"
    assert result["a3"] == "a2"
    assert result["b1"] == "b1"


def test_embedding_canonical_tie_break_alphabetical():
    """Ties in frequency are broken alphabetically (ascending)."""
    vectors = {"zebra": _VEC_A, "apple": _VEC_A}
    grouper, _ = _stub_grouper(
        vectors, EmbeddingValueGroupingConfig(fold_near_duplicates_first=False)
    )
    result = grouper.group(["zebra", "apple"])
    assert result == {"zebra": "apple", "apple": "apple"}


# --- Linkage: single vs leader (ADR 0014 Decision 8) ---


def test_single_linkage_reproduces_connected_components():
    """linkage="single" keeps the transitive chaining (historical behaviour)."""
    config = EmbeddingValueGroupingConfig(
        fold_near_duplicates_first=False, similarity_threshold=0.5, linkage="single"
    )
    grouper, _ = _stub_grouper(_CHAIN_VECTORS, config)
    result = grouper.group(["aa", "bb", "cc"])
    # cos(aa, bb) = 0.8 and cos(bb, cc) = 0.6 both reach 0.5, so all three
    # chain into one connected component.
    assert result == {"aa": "aa", "bb": "aa", "cc": "aa"}


def test_leader_default_breaks_transitive_chaining():
    """The default leader linkage stops the chain after one hop."""
    config = EmbeddingValueGroupingConfig(
        fold_near_duplicates_first=False, similarity_threshold=0.5
    )
    grouper, _ = _stub_grouper(_CHAIN_VECTORS, config)
    result = grouper.group(["aa", "bb", "cc"])
    # aa leads and absorbs bb; cc only reaches bb (0.6), never the leader
    # aa (0.0), so it stays alone.
    assert result == {"aa": "aa", "bb": "aa", "cc": "cc"}


def test_leader_center_is_most_frequent_value():
    """The most frequent value leads, so it wins the contested middle value."""
    vectors = {"aa": _VEC_A, "bb": _VEC_B, "mm": _DIAG_VECTOR}
    grouper, _ = _stub_grouper(
        vectors,
        EmbeddingValueGroupingConfig(
            fold_near_duplicates_first=False, similarity_threshold=0.5
        ),
    )
    result = grouper.group(["bb"] * 5 + ["aa", "mm"])
    # mm is equally similar to aa and bb, but bb is the most frequent.
    assert result == {"bb": "bb", "aa": "aa", "mm": "bb"}


def test_leader_equal_frequencies_break_ties_alphabetically():
    """Equal frequencies: the alphabetical value leads and absorbs the middle."""
    vectors = {"aa": _VEC_A, "bb": _VEC_B, "mm": _DIAG_VECTOR}
    grouper, _ = _stub_grouper(
        vectors,
        EmbeddingValueGroupingConfig(
            fold_near_duplicates_first=False, similarity_threshold=0.5
        ),
    )
    result = grouper.group(["mm", "bb", "aa"])
    # mm is equally similar to aa and bb; the alphabetical leader aa wins.
    assert result == {"aa": "aa", "bb": "bb", "mm": "aa"}


def test_leader_result_independent_of_input_order():
    """Permuting the input order never changes the leader assignment."""
    vectors = {"aa": _VEC_A, "bb": _VEC_B, "mm": _DIAG_VECTOR}
    config = EmbeddingValueGroupingConfig(
        fold_near_duplicates_first=False, similarity_threshold=0.5
    )
    first, _ = _stub_grouper(vectors, config)
    second, _ = _stub_grouper(vectors, config)
    assert first.group(["mm", "bb", "aa"]) == second.group(["aa", "bb", "mm"])


# --- fold_near_duplicates_first ---


def test_embedding_fold_reduces_embedded_set():
    """Case variants fold via difflib first, so fewer values are embedded."""
    vectors = {"Drehen": _VEC_A, "Sägen": _VEC_B}
    grouper, captured = _stub_grouper(vectors)  # fold defaults to True
    result = grouper.group(["drehen", "Drehen", "Sägen"])
    assert result == {"drehen": "Drehen", "Drehen": "Drehen", "Sägen": "Sägen"}
    # The two case variants were folded to one representative before embedding.
    embedded = captured[0] if captured else []
    assert "Drehen" in embedded
    assert "drehen" not in embedded


def test_embedding_fold_disabled_embeds_every_value():
    """With fold disabled, every distinct value is embedded separately."""
    vectors = {"Drehen": _VEC_A, "drehen": _VEC_A, "Sägen": _VEC_B}
    config = EmbeddingValueGroupingConfig(fold_near_duplicates_first=False)
    grouper, captured = _stub_grouper(vectors, config)
    grouper.group(["Drehen", "drehen", "Sägen"])
    embedded = captured[0]
    assert set(embedded) == {"Drehen", "drehen", "Sägen"}


def test_fold_similarity_threshold_changes_fold_result():
    """The pre-fold threshold decides which values reach the embedding."""
    vectors = {"Drehen": _VEC_A, "Drehen Rohr": _VEC_A, "Sägen": _VEC_B}
    values = ["Drehen"] * 3 + ["Drehen Rohr", "Sägen"]
    # difflib("Drehen", "Drehen Rohr") ~= 0.706: above 0.7, below 0.85.
    default_grouper, default_captured = _stub_grouper(vectors)
    result_default = default_grouper.group(values)
    low_grouper, low_captured = _stub_grouper(
        vectors, EmbeddingValueGroupingConfig(fold_similarity_threshold=0.7)
    )
    result_low = low_grouper.group(values)
    assert set(default_captured[0]) == {"Drehen", "Drehen Rohr", "Sägen"}
    assert set(low_captured[0]) == {"Drehen", "Sägen"}
    assert result_default == result_low


# --- Pre/Core/Post decomposition (ADR 0014 Decision 9) ---


def test_embedding_core_conforms_to_strategy_protocol():
    """The embedding core structurally satisfies ValueGroupingStrategy."""
    strategy = _EmbeddingStrategy(
        lambda values: np.zeros((len(values), 2), dtype=float),
        EmbeddingValueGroupingConfig(),
    )
    assert isinstance(strategy, ValueGroupingStrategy)


def test_minimal_fake_strategy_conforms_to_protocol():
    """A plain class with cluster(values, frequency) conforms structurally."""

    class _FakeStrategy:
        def cluster(self, values, frequency):
            return [list(values)]

    assert isinstance(_FakeStrategy(), ValueGroupingStrategy)


def test_strategy_protocol_rejects_missing_cluster_method():
    """Structural conformance check: no cluster method, no strategy."""
    assert not isinstance(object(), ValueGroupingStrategy)


def test_embed_normalized_default_embeds_original_representatives():
    """embed_normalized=False (default): the model sees the original values."""
    vectors = {"Drehen Rohr": _VEC_A, "Sägen": _VEC_B}
    config = EmbeddingValueGroupingConfig(
        fold_near_duplicates_first=False, embed_normalized=False
    )
    grouper, captured = _stub_grouper(vectors, config)
    result = grouper.group(["Drehen Rohr", "Sägen"])
    assert captured[0] == ["Drehen Rohr", "Sägen"]
    assert result == {"Drehen Rohr": "Drehen Rohr", "Sägen": "Sägen"}


def test_embed_normalized_true_embeds_normalized_forms():
    """embed_normalized=True: the model sees normalized strings instead."""
    vectors = {"drehen rohr": _VEC_A, "sägen": _VEC_B}
    config = EmbeddingValueGroupingConfig(
        fold_near_duplicates_first=False, embed_normalized=True
    )
    grouper, captured = _stub_grouper(vectors, config)
    values = ["Drehen Rohr", "Drehen Rohr", "Sägen", "DREHEN ROHR"]
    result = grouper.group(values)
    assert captured[0] == ["drehen rohr", "sägen", "drehen rohr"]
    # Case variants share one normalized form, so one cluster covers both
    # originals; the canonical stays the most frequent original form.
    assert result == {
        "Drehen Rohr": "Drehen Rohr",
        "Sägen": "Sägen",
        "DREHEN ROHR": "Drehen Rohr",
    }


def test_embed_normalized_with_fold_uses_normalized_representatives():
    """With the fold on, embed_normalized embeds each representative's normalized form."""
    vectors = {"drehen rohr": _VEC_A, "sägen": _VEC_B}
    config = EmbeddingValueGroupingConfig(embed_normalized=True)
    grouper, captured = _stub_grouper(vectors, config)
    result = grouper.group(["Drehen Rohr!", "Sägen"])
    assert captured[0] == ["drehen rohr", "sägen"]
    assert result == {"Drehen Rohr!": "Drehen Rohr!", "Sägen": "Sägen"}


def test_single_representative_skips_embedding_in_group():
    """A lone representative never reaches the model in group()."""
    grouper, captured = _stub_grouper({"solo": _VEC_A})
    assert grouper.group(["solo", "solo"]) == {"solo": "solo"}
    assert captured == []


def test_single_representative_skips_embedding_in_sweep(monkeypatch):
    """A lone representative never reaches the model in the sweeps."""
    calls = []
    _monkeypatch_sweep_embeddings(monkeypatch, calls)
    report = sweep_thresholds(
        ["aa", "aa"], [0.5, 0.7], fold_near_duplicates_first=False
    )
    assert calls == []
    assert report[0.5]["group_count"] == 1


def test_embed_normalized_in_embedding_parameter_names():
    """embed_normalized is a valid parameterized-token yml parameter."""
    assert "embed_normalized" in _embedding_parameter_names()


def test_sweep_embedded_texts_follow_embed_normalized(monkeypatch):
    """The sweep embeds normalized texts when embed_normalized is set."""
    calls = []
    _monkeypatch_sweep_embeddings(monkeypatch, calls)
    report = sweep_thresholds(
        ["Aa", "aa", "cc"],
        [0.5],
        fold_near_duplicates_first=False,
        embed_normalized=True,
    )
    assert calls[0] == ["aa", "aa", "cc"]
    assert report[0.5]["group_count"] == 2


# --- Custom overrides ---


def test_embedding_custom_overrides_applied_after_grouping():
    """Custom overrides remap a grouped value after semantic matching."""
    vectors = {"Drehen": _VEC_A, "Drehen Rohr": _VEC_A, "Sägen": _VEC_B}
    config = EmbeddingValueGroupingConfig(
        fold_near_duplicates_first=False, custom_overrides={"Drehen": "DREHEN"}
    )
    grouper, _ = _stub_grouper(vectors, config)
    result = grouper.group(["Drehen", "Drehen Rohr", "Sägen"])
    assert result["Drehen"] == "DREHEN"
    assert result["Drehen Rohr"] == "Drehen"
    assert result["Sägen"] == "Sägen"


# --- Other bucket (min_share / other_label) ---


def test_other_bucket_cuts_small_groups():
    """Groups below min_share collapse into the other bucket."""
    vectors = {"big": _VEC_A, "small1": _VEC_B, "small2": _VEC_B, "small3": _VEC_B}
    config = EmbeddingValueGroupingConfig(
        fold_near_duplicates_first=False, min_share=0.4
    )
    grouper, _ = _stub_grouper(vectors, config)
    result = grouper.group(["big"] * 6 + ["small1", "small2", "small3"])
    assert result["big"] == "big"
    assert result["small1"] == "Other"
    assert result["small2"] == "Other"
    assert result["small3"] == "Other"


def test_min_share_zero_keeps_pure_clustering():
    """The default min_share keeps every cluster, however small."""
    vectors = {"big": _VEC_A, "small1": _VEC_B, "small2": _VEC_B}
    grouper, _ = _stub_grouper(
        vectors, EmbeddingValueGroupingConfig(fold_near_duplicates_first=False)
    )
    result = grouper.group(["big"] * 99 + ["small1", "small2"])
    assert result["big"] == "big"
    assert result["small1"] == "small1"
    assert result["small2"] == "small1"


def test_other_bucket_cut_uses_group_share_not_value_share():
    """A productive group of rare variants survives; a lone rare value is cut."""
    vectors = {
        "big": [1.0, 0.0, 0.0],
        "v1": [0.0, 1.0, 0.0],
        "v2": [0.0, 1.0, 0.0],
        "v3": [0.0, 1.0, 0.0],
        "v4": [0.0, 1.0, 0.0],
        "v5": [0.0, 1.0, 0.0],
        "w": [0.0, 0.0, 1.0],
    }
    config = EmbeddingValueGroupingConfig(
        fold_near_duplicates_first=False, min_share=0.08
    )
    grouper, _ = _stub_grouper(vectors, config)
    # Five rare wordings, 2 occurrences each, form one 10% group.
    values = ["big"] * 87 + ["v1", "v2", "v3", "v4", "v5"] * 2 + ["w"] * 3
    result = grouper.group(values)
    for variant in ["v1", "v2", "v3", "v4", "v5"]:
        assert result[variant] == "v1"
    assert result["big"] == "big"
    # The lone 3% wording is below the cut and goes to the bucket.
    assert result["w"] == "Other"


def test_other_label_is_configurable():
    """other_label renames the bucket target."""
    vectors = {"big": _VEC_A, "small": _VEC_B}
    config = EmbeddingValueGroupingConfig(
        fold_near_duplicates_first=False, min_share=0.5, other_label="Sonstiges"
    )
    grouper, _ = _stub_grouper(vectors, config)
    result = grouper.group(["big"] * 6 + ["small"] * 3)
    assert result["small"] == "Sonstiges"
    assert result["big"] == "big"


def test_custom_overrides_pull_values_out_of_other_bucket():
    """Overrides are applied last and can rescue a value from the bucket."""
    vectors = {"big": _VEC_A, "small1": _VEC_B, "small2": _VEC_B}
    config = EmbeddingValueGroupingConfig(
        fold_near_duplicates_first=False,
        min_share=0.4,
        custom_overrides={"small1": "small1"},
    )
    grouper, _ = _stub_grouper(vectors, config)
    result = grouper.group(["big"] * 6 + ["small1", "small2"])
    assert result["small1"] == "small1"
    assert result["small2"] == "Other"
    assert result["big"] == "big"


# --- frequency_report ---


def test_frequency_report_counts_and_shares():
    """The report lists every distinct value with count and share."""
    report = frequency_report(["Drehen", "Sägen", "Drehen", "Drehen", "Sägen"])
    assert report == [
        ("Drehen", 3, 0.6),
        ("Sägen", 2, 0.4),
    ]


def test_frequency_report_sorts_ties_alphabetically():
    """Equal counts are ordered alphabetically."""
    report = frequency_report(["b", "a", "c"])
    assert report == [("a", 1, 1 / 3), ("b", 1, 1 / 3), ("c", 1, 1 / 3)]


def test_frequency_report_empty_values():
    """Empty input yields an empty report."""
    assert frequency_report([]) == []


# --- sweep_thresholds ---


# cos(aa, bb) = 0.8, cos(bb, cc) = 0.6, cos(aa, cc) = 0.0
_SWEEP_VECTORS = {"aa": [1.0, 0.0], "bb": [1.0, 0.75], "cc": [0.0, 1.0]}


def _monkeypatch_sweep_embeddings(monkeypatch, calls=None):
    """Patch EmbeddingValueGrouper._embed with deterministic stub vectors."""

    def _stub_embed(self, values):
        if calls is not None:
            calls.append(list(values))
        return np.array([_SWEEP_VECTORS[v] for v in values], dtype=float)

    monkeypatch.setattr(EmbeddingValueGrouper, "_embed", _stub_embed)


def test_sweep_reports_metrics_per_threshold(monkeypatch):
    """Each threshold reports group count, coverage, largest and other share."""
    _monkeypatch_sweep_embeddings(monkeypatch)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    report = sweep_thresholds(values, [0.85, 0.7], fold_near_duplicates_first=False)
    assert report[0.85] == {
        "group_count": 3,
        "coverage": 1.0,
        "largest_group_share": 0.4,
        "other_share": 0.0,
    }
    # At 0.7 the similar aa/bb merge; the most frequent form ("aa") wins.
    assert report[0.7] == {
        "group_count": 2,
        "coverage": 1.0,
        "largest_group_share": 0.7,
        "other_share": 0.0,
    }


def _recomputed_metrics(assigned, frequency, other_label):
    """Recompute the sweep metrics from a final assignment map.

    Independent re-implementation of the metric aggregation so the parity
    test does not compare the production helper against itself.
    """
    total = sum(frequency.values())
    counts = Counter()
    for original, target in assigned.items():
        counts[target] += frequency[original]
    real_groups = {
        target: count for target, count in counts.items() if target != other_label
    }
    return {
        "group_count": len(real_groups),
        "coverage": sum(real_groups.values()) / total,
        "largest_group_share": (
            max(real_groups.values()) / total if real_groups else 0.0
        ),
        "other_share": counts.get(other_label, 0) / total,
    }


@pytest.mark.parametrize("linkage", ["single", "leader"])
def test_sweep_metrics_match_group_assignment(monkeypatch, linkage):
    """Sweep metrics equal metrics recomputed from the group() assignment.

    ``group()`` and the sweep helpers share one post path (canonical
    selection, bucket cut, overrides), so per threshold the sweep report and
    the metrics derived from ``group()`` on the same values must agree.
    """
    _monkeypatch_sweep_embeddings(monkeypatch)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    parameters = {
        "fold_near_duplicates_first": False,
        "min_share": 0.35,
        "other_label": "Sonstiges",
        "custom_overrides": {"bb": "cc"},
        "linkage": linkage,
    }
    report = sweep_thresholds(values, [0.5], **parameters)
    grouper, _ = _stub_grouper(
        _CHAIN_VECTORS,
        EmbeddingValueGroupingConfig(similarity_threshold=0.5, **parameters),
    )
    assigned = grouper.group(values)
    assert report[0.5] == _recomputed_metrics(assigned, Counter(values), "Sonstiges")


@pytest.mark.parametrize("linkage", ["single", "leader"])
def test_sweep_embeds_once_for_whole_grid(monkeypatch, linkage):
    """The whole threshold grid is served by a single embedding pass."""
    calls = []
    _monkeypatch_sweep_embeddings(monkeypatch, calls)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    report = sweep_thresholds(
        values,
        [0.9, 0.7, 0.5],
        fold_near_duplicates_first=False,
        linkage=linkage,
    )
    assert len(calls) == 1
    assert len(report) == 3


def test_sweep_bucket_cut_shows_in_other_share(monkeypatch):
    """min_share/other_label parameters cut small groups into the bucket."""
    _monkeypatch_sweep_embeddings(monkeypatch)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    report = sweep_thresholds(
        values,
        [0.85],
        fold_near_duplicates_first=False,
        min_share=0.35,
        other_label="Sonstiges",
    )
    # bb and cc (0.3 each) fall below 0.35 and land in the bucket.
    assert report[0.85] == {
        "group_count": 1,
        "coverage": 0.4,
        "largest_group_share": 0.4,
        "other_share": 0.6,
    }


def test_sweep_preserves_thresholds_order(monkeypatch):
    """Report keys follow the thresholds argument order."""
    _monkeypatch_sweep_embeddings(monkeypatch)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    report = sweep_thresholds(
        values, [0.7, 0.95, 0.6], fold_near_duplicates_first=False
    )
    assert list(report.keys()) == [0.7, 0.95, 0.6]


def test_sweep_empty_values_reports_zeroes():
    """Empty input yields a zero report for every threshold."""
    report = sweep_thresholds([], [0.5, 0.9])
    zero = {
        "group_count": 0,
        "coverage": 0.0,
        "largest_group_share": 0.0,
        "other_share": 0.0,
    }
    assert report == {0.5: zero, 0.9: dict(zero)}


def test_empty_sweep_report_group_count_stays_int():
    """The zero report's group_count is an int, not a float."""
    assert isinstance(_EMPTY_SWEEP_REPORT["group_count"], int)
    report = sweep_thresholds([], [0.5])
    assert isinstance(report[0.5]["group_count"], int)


def test_sweep_rejects_similarity_threshold_parameter():
    """similarity_threshold is the sweep variable, not a parameter."""
    with pytest.raises(TypeError):
        sweep_thresholds(["a"], [0.8], similarity_threshold=0.9)


def test_sweep_rejects_unknown_parameter_before_embedding(monkeypatch):
    """Unknown parameter keys fail loudly before any embedding happens."""
    calls = []
    _monkeypatch_sweep_embeddings(monkeypatch, calls)
    with pytest.raises(TypeError):
        sweep_thresholds(["a"], [0.8], nonsense=1)
    assert calls == []


def test_sweep_rejects_invalid_linkage_before_embedding(monkeypatch):
    """An invalid linkage fails in config validation, before any embedding."""
    calls = []
    _monkeypatch_sweep_embeddings(monkeypatch, calls)
    with pytest.raises(ValueError):
        sweep_thresholds(["aa"], [0.8], linkage="complete")
    assert calls == []


# --- sweep_thresholds_groups ---


def test_sweep_groups_metrics_match_sweep_thresholds(monkeypatch):
    """The compound metrics are the exact sweep_thresholds report rows."""
    _monkeypatch_sweep_embeddings(monkeypatch)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    thresholds = [0.85, 0.7]
    sweep = sweep_thresholds(values, thresholds, fold_near_duplicates_first=False)
    compound = sweep_thresholds_groups(
        values, thresholds, fold_near_duplicates_first=False
    )
    assert all(
        compound[threshold]["metrics"] == sweep[threshold] for threshold in thresholds
    )
    assert list(compound.keys()) == list(sweep.keys())


def test_sweep_groups_lists_members_with_counts(monkeypatch):
    """Each group lists its members with counts and shares, largest first."""
    _monkeypatch_sweep_embeddings(monkeypatch)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    compound = sweep_thresholds_groups(values, [0.7], fold_near_duplicates_first=False)
    groups = compound[0.7]["groups"]
    # aa/bb merge at 0.7; the most frequent form ("aa") is the canonical.
    assert groups == [
        {
            "canonical": "aa",
            "count": 7,
            "share": 0.7,
            "members": [["aa", 4], ["bb", 3]],
        },
        {
            "canonical": "cc",
            "count": 3,
            "share": 0.3,
            "members": [["cc", 3]],
        },
    ]


def test_sweep_groups_members_sort_ties_alphabetically(monkeypatch):
    """Members with equal counts order alphabetically; canonical "aa" wins."""
    _monkeypatch_sweep_embeddings(monkeypatch)
    compound = sweep_thresholds_groups(
        ["bb"] * 3 + ["aa"] * 3, [0.7], fold_near_duplicates_first=False
    )
    groups = compound[0.7]["groups"]
    assert [group["canonical"] for group in groups] == ["aa"]
    assert groups[0]["members"] == [["aa", 3], ["bb", 3]]


def test_sweep_groups_bucket_cut_appends_other_last(monkeypatch):
    """min_share casualties land in the bucket entry, appended last."""
    _monkeypatch_sweep_embeddings(monkeypatch)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    compound = sweep_thresholds_groups(
        values,
        [0.85],
        fold_near_duplicates_first=False,
        min_share=0.35,
        other_label="Sonstiges",
    )
    groups = compound[0.85]["groups"]
    assert groups == [
        {
            "canonical": "aa",
            "count": 4,
            "share": 0.4,
            "members": [["aa", 4]],
        },
        {
            "canonical": "Sonstiges",
            "count": 6,
            "share": 0.6,
            "members": [["bb", 3], ["cc", 3]],
        },
    ]
    assert compound[0.85]["metrics"]["other_share"] == 0.6


def test_sweep_groups_custom_overrides_route_values(monkeypatch):
    """Overrides applied last re-route members into the override's group."""
    _monkeypatch_sweep_embeddings(monkeypatch)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    compound = sweep_thresholds_groups(
        values,
        [0.85],
        fold_near_duplicates_first=False,
        custom_overrides={"cc": "aa"},
    )
    groups = compound[0.85]["groups"]
    assert [group["canonical"] for group in groups] == ["aa", "bb"]
    aa_group = groups[0]
    assert aa_group["count"] == 7
    assert aa_group["members"] == [["aa", 4], ["cc", 3]]


def test_sweep_groups_member_counts_sum_to_totals(monkeypatch):
    """The partition property: members and groups each sum to the total."""
    _monkeypatch_sweep_embeddings(monkeypatch)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    compound = sweep_thresholds_groups(
        values, [0.85, 0.7], fold_near_duplicates_first=False
    )
    for payload in compound.values():
        member_total = sum(
            count for group in payload["groups"] for _, count in group["members"]
        )
        assert member_total == 10
        assert sum(group["count"] for group in payload["groups"]) == 10


def test_sweep_groups_empty_values_reports_zeroes_without_groups():
    """Empty input yields zero metrics and no groups for every threshold."""
    compound = sweep_thresholds_groups([], [0.5, 0.9])
    zero = {
        "group_count": 0,
        "coverage": 0.0,
        "largest_group_share": 0.0,
        "other_share": 0.0,
    }
    assert compound == {
        0.5: {"metrics": zero, "groups": []},
        0.9: {"metrics": dict(zero), "groups": []},
    }


@pytest.mark.parametrize("linkage", ["single", "leader"])
def test_sweep_groups_embeds_once_for_whole_grid(monkeypatch, linkage):
    """The compound helper shares the single embedding pass, nothing more."""
    calls = []
    _monkeypatch_sweep_embeddings(monkeypatch, calls)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    compound = sweep_thresholds_groups(
        values, [0.9, 0.7, 0.5], fold_near_duplicates_first=False, linkage=linkage
    )
    assert len(calls) == 1
    assert len(compound) == 3


def test_sweep_groups_rejects_similarity_threshold_parameter():
    """similarity_threshold is the sweep variable, not a parameter."""
    with pytest.raises(TypeError):
        sweep_thresholds_groups(["a"], [0.8], similarity_threshold=0.9)


def test_sweep_groups_rejects_unknown_parameter_before_embedding(monkeypatch):
    """Unknown parameter keys fail loudly before any embedding happens."""
    calls = []
    _monkeypatch_sweep_embeddings(monkeypatch, calls)
    with pytest.raises(TypeError):
        sweep_thresholds_groups(["a"], [0.8], nonsense=1)
    assert calls == []


# --- Integration: EventLogPreprocessing step ---


def _flagged_mapper():
    return DataEntryMapping(
        external_name="Kurztext",
        identification=1,
        state_model_class="Process",
        state_model_attribute="PROCESS",
        special_handling=["GROUP_VALUES_EMBEDDING"],
        replacing=(None, None),
    )


def test_preprocess_applies_embedding_grouping(monkeypatch):
    """A column flagged with GROUP_VALUES_EMBEDDING is rewritten to canonicals."""
    mapper = _flagged_mapper()
    column = mapper.get_new_column_name()
    df = pd.DataFrame({column: ["Drehen Rohr", "Drehen", "Sägen", "Drehen"]})

    vectors = {"Drehen": [1.0, 0.0], "Drehen Rohr": [1.0, 0.0], "Sägen": [0.0, 1.0]}

    def _stub_embed(self, values):
        return np.array([vectors[v] for v in values], dtype=float)

    monkeypatch.setattr(EmbeddingValueGrouper, "_embed", _stub_embed)

    result = EventLogPreprocessing([mapper]).preprocess(df, store=False)
    # The two "Drehen*" variants collapse to the most frequent ("Drehen").
    assert result[column].tolist() == ["Drehen", "Drehen", "Sägen", "Drehen"]


def test_preprocess_linkage_parameter_reaches_grouper(monkeypatch):
    """A parameterized token can pin the column back to "single" linkage."""
    mapper = DataEntryMapping(
        external_name="Kurztext",
        identification=1,
        state_model_class="Process",
        state_model_attribute="PROCESS",
        special_handling=[
            {
                "GROUP_VALUES_EMBEDDING": {
                    "similarity_threshold": 0.5,
                    "linkage": "single",
                    "fold_near_duplicates_first": False,
                }
            }
        ],
        replacing=(None, None),
    )
    column = mapper.get_new_column_name()
    df = pd.DataFrame({column: ["aa", "bb", "cc"]})

    def _stub_embed(self, values):
        return np.array([_CHAIN_VECTORS[v] for v in values], dtype=float)

    monkeypatch.setattr(EmbeddingValueGrouper, "_embed", _stub_embed)

    result = EventLogPreprocessing([mapper]).preprocess(df, store=False)
    # "single" chains aa-bb-cc into one group; the leader default would keep
    # "cc" alone, so this pins the historical behaviour per column.
    assert result[column].tolist() == ["aa", "aa", "aa"]


def test_preprocess_leaves_unflagged_column_unchanged():
    """A column without the token is not touched by value grouping."""
    mapper = DataEntryMapping(
        external_name="Kurztext",
        identification=1,
        state_model_class="Process",
        state_model_attribute="PROCESS",
        replacing=(None, None),
    )
    column = mapper.get_new_column_name()
    df = pd.DataFrame({column: ["Drehen Rohr", "Drehen", "Sägen"]})

    result = EventLogPreprocessing([mapper]).preprocess(df, store=False)
    assert result[column].tolist() == ["Drehen Rohr", "Drehen", "Sägen"]


# --- Token + helper wiring ---


def test_data_entry_mapping_is_value_grouping_embedding():
    """The helper detects the token in special_handling."""
    flagged = DataEntryMapping(
        external_name="Kurztext",
        identification=1,
        state_model_class="Process",
        state_model_attribute="PROCESS",
        special_handling=["GROUP_VALUES_EMBEDDING"],
    )
    plain = DataEntryMapping(
        external_name="Kurztext",
        identification=2,
        state_model_class="Process",
        state_model_attribute="PROCESS",
        replacing=(None, None),
    )
    assert flagged.is_value_grouping_embedding() is True
    assert plain.is_value_grouping_embedding() is False


def test_linkage_fields_in_embedding_parameter_names():
    """The new config fields are valid parameterized-token yml parameters."""
    assert {"linkage", "fold_similarity_threshold"} <= _embedding_parameter_names()


def test_token_in_special_handling_enum():
    """The GROUP_VALUES_EMBEDDING token is a registered EventLogSpecialHandling."""
    assert hasattr(EventLogSpecialHandling, "GROUP_VALUES_EMBEDDING")
    assert EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string == (
        "GROUP_VALUES_EMBEDDING"
    )


def test_token_in_pipeline_building_blocks_yaml():
    """The token is listed in special_handling_options in the yaml registry."""
    from pathlib import Path

    yaml_path = Path(__file__).resolve().parents[1] / "pipeline_building_blocks.yaml"
    text = yaml_path.read_text(encoding="utf-8")
    assert "GROUP_VALUES_EMBEDDING" in text


# --- Lazy import: module imports without the [embeddings] extra ---


def test_value_grouping_module_imports_without_sentence_transformers():
    """The value_grouping module is importable without the extra installed.

    Heavy imports are lazy, so importing the module must not require
    sentence-transformers. (The extra may or may not be installed in the test
    environment; this guards the lazy-import contract either way.)
    """
    import importlib

    mod = importlib.import_module(
        "ofact.env.data_integration.preprocessing.preprocessing.value_grouping"
    )
    assert hasattr(mod, "EmbeddingValueGrouper")
    assert hasattr(mod, "EmbeddingValueGroupingConfig")
    # Importing the module must not bind sentence_transformers at module level.
    assert not hasattr(mod, "sentence_transformers")


# --- TaxonomyGrouper (ADR 0014 Decision 9, T-0070) ---


def _taxonomy_rules():
    """Return a fresh small rule inventory (categories are placeholders)."""
    return {"Bearbeitung": ["dreh"], "Prüfung": ["prüf"]}


def test_taxonomy_config_defaults():
    """TaxonomyValueGroupingConfig has the expected default values."""
    config = TaxonomyValueGroupingConfig()
    assert config.rules is None
    assert config.min_share == 0.0
    assert config.other_label == "Other"
    assert config.custom_overrides is None


@pytest.mark.parametrize(
    "rules",
    [
        {"": ["dreh"]},  # empty category
        {"   ": ["dreh"]},  # whitespace-only category
        {"Bearbeitung": []},  # no stems
        {"Bearbeitung": None},  # no stems
        {"Bearbeitung": ["dreh", ""]},  # empty stem among valid ones
        {"Bearbeitung": ["dreh", "   "]},  # whitespace-only stem
        {"Bearbeitung": ["dreh-press"]},  # hyphen outside the token alphabet
        {"Bearbeitung": ["drehen "]},  # trailing space breaks the stem regex
    ],
)
def test_taxonomy_config_rejects_dead_rules(rules):
    """Dead rule inventory entries fail loudly at config construction."""
    with pytest.raises(ValueError):
        TaxonomyValueGroupingConfig(rules=rules)


def test_taxonomy_routes_composite_heads():
    """A stem matches as a substring inside a token, head-first or not."""
    grouper = TaxonomyGrouper(
        TaxonomyValueGroupingConfig(rules={"Bearbeitung": ["dreh"], "Bohren": ["bohr"]})
    )
    mapping = grouper.group(["Plandrehen", "Fertigdrehen", "Durchbohren"])
    assert mapping == {
        "Plandrehen": "Bearbeitung",
        "Fertigdrehen": "Bearbeitung",
        "Durchbohren": "Bohren",
    }


def test_taxonomy_casefold_matches_uppercase_values():
    """Matching casefolds both sides, umlauts included."""
    grouper = TaxonomyGrouper(TaxonomyValueGroupingConfig(rules={"Prüfung": ["prüf"]}))
    mapping = grouper.group(["PRÜFUNG", "AUSHÄRTEN"])
    assert mapping == {"PRÜFUNG": "Prüfung", "AUSHÄRTEN": "AUSHÄRTEN"}


def test_taxonomy_first_declared_category_wins():
    """With two matching categories, the first declared one routes."""
    rules_a = {"Erst": ["montage"], "Zweit": ["prüf"]}
    rules_b = {"Zweit": ["prüf"], "Erst": ["montage"]}
    value = "Prüfmontage"
    first = TaxonomyGrouper(TaxonomyValueGroupingConfig(rules=rules_a))
    second = TaxonomyGrouper(TaxonomyValueGroupingConfig(rules=rules_b))
    assert first.group([value]) == {value: "Erst"}
    assert second.group([value]) == {value: "Zweit"}


def test_taxonomy_unmatched_value_maps_to_itself():
    """A value no stem matches maps to itself, not to other_label."""
    grouper = TaxonomyGrouper(TaxonomyValueGroupingConfig(rules=_taxonomy_rules()))
    mapping = grouper.group(["Zusammensetzen"])
    assert mapping == {"Zusammensetzen": "Zusammensetzen"}


def test_taxonomy_strategy_clusters_categories_and_singletons():
    """Cluster returns category clusters plus singleton clusters."""
    strategy = _TaxonomyStrategy(TaxonomyValueGroupingConfig(rules=_taxonomy_rules()))
    clusters = strategy.cluster(
        ["drehen", "prüfen", "Zusammensetzen"], Counter({"drehen": 1})
    )
    assert sorted(map(sorted, clusters)) == [
        ["Zusammensetzen"],
        ["drehen"],
        ["prüfen"],
    ]


def test_taxonomy_strategy_category_clusters_hold_groups():
    """Every matched value of a category lands in that category's cluster."""
    strategy = _TaxonomyStrategy(TaxonomyValueGroupingConfig(rules=_taxonomy_rules()))
    clusters = strategy.cluster(["Drehen", "Plandrehen", "Prüfung"], Counter())
    assert clusters == [["Drehen", "Plandrehen"], ["Prüfung"]]


def test_taxonomy_strategy_implements_protocol():
    """_TaxonomyStrategy satisfies the runtime-checkable protocol."""
    strategy = _TaxonomyStrategy(TaxonomyValueGroupingConfig(rules=_taxonomy_rules()))
    assert isinstance(strategy, ValueGroupingStrategy)


def test_taxonomy_canonical_is_category_name_not_most_frequent_member():
    """Canonical is the category name, not the most frequent member.

    Explicit user decision (T-0070): taxonomy clusters take the category
    name as canonical — the frozen-artifact form ``original -> category``
    of ADR 0014 Decision 10 — distinguishing this core from the similarity
    cores, which select the most frequent original member.
    """
    rules = {"Kategorie": ["dreh"]}
    values = ["Drehen", "Drehen", "Plandrehen"]
    grouper = TaxonomyGrouper(TaxonomyValueGroupingConfig(rules=rules))
    assert grouper.group(values) == {
        "Drehen": "Kategorie",
        "Plandrehen": "Kategorie",
    }


def test_taxonomy_no_rules_is_identity():
    """A config without rules routes nothing; every value maps to itself."""
    grouper = TaxonomyGrouper()
    mapping = grouper.group(["Drehen", "Prüfen"])
    assert mapping == {"Drehen": "Drehen", "Prüfen": "Prüfen"}


def test_taxonomy_min_share_collapses_small_categories():
    """Groups below min_share collapse into other_label after routing."""
    config = TaxonomyValueGroupingConfig(
        rules=_taxonomy_rules(),
        min_share=0.6,
        other_label="Sonstiges",
    )
    grouper = TaxonomyGrouper(config)
    values = ["drehen", "drehen", "drehen", "drehen", "drehen", "prüfen"]
    mapping = grouper.group(values)
    assert mapping["prüfen"] == "Sonstiges"
    assert mapping["drehen"] == "Bearbeitung"


def test_taxonomy_custom_overrides_apply_last():
    """custom_overrides re-route values after the rules have run."""
    config = TaxonomyValueGroupingConfig(
        rules=_taxonomy_rules(),
        custom_overrides={"Plandrehen": "Montage"},
    )
    grouper = TaxonomyGrouper(config)
    mapping = grouper.group(["Plandrehen", "drehen"])
    assert mapping == {"Plandrehen": "Montage", "drehen": "Bearbeitung"}


def test_taxonomy_rules_dict_not_mutated():
    """The strategy casefolds stems into its own copy, not the config's."""
    rules = {"Prüfung": ["PRÜF"]}
    TaxonomyGrouper(TaxonomyValueGroupingConfig(rules=rules)).group(["prüfung"])
    assert rules == {"Prüfung": ["PRÜF"]}


def test_taxonomy_group_empty_values():
    """Empty input yields the empty mapping, as for the other groupers."""
    assert (
        TaxonomyGrouper(TaxonomyValueGroupingConfig(rules=_taxonomy_rules())).group([])
        == {}
    )


def test_taxonomy_run_matrix_row():
    """A taxonomy run joins the run matrix with the standard sweep metrics."""
    grouper = TaxonomyGrouper(
        TaxonomyValueGroupingConfig(rules={"Bearbeitung": ["dreh"]})
    )
    values = ["Drehen", "Plandrehen", "Versand"]
    matrix = run_matrix({"taxonomy": grouper.group(values)}, values)
    assert matrix["taxonomy"]["group_count"] == 2
    assert matrix["taxonomy"]["coverage"] == 1.0
    assert "gold_pairs" not in matrix["taxonomy"]


# --- LlmValueGrouper (ADR 0014 Decision 10, T-0071) ---


class _MappingLLMClient:
    """Stub LLM client answering one queued JSON object per call.

    Records every ``(messages, kwargs)`` pair; a call without a queued
    response fails the test.
    """

    def __init__(self, *responses: str):
        self.calls: list[tuple[list[dict[str, str]], dict[str, object]]] = []
        self._responses = list(responses)

    def complete(self, messages, **kwargs):
        if not self._responses:
            raise AssertionError("unexpected LLM client call")
        self.calls.append((messages, kwargs))
        return self._responses.pop(0)


class _ExplodingLLMClient:
    """Stub LLM client that fails the test on any call."""

    def complete(self, messages, **kwargs):
        raise AssertionError("LlmValueGrouper must not call the client")


def _response(mapping: dict[str, str]) -> str:
    """Serialize one stub answer as the client's raw JSON string."""
    return json.dumps(mapping, ensure_ascii=False)


def _llm_config(**overrides) -> LlmValueGroupingConfig:
    """Build a grouping config with the base categories."""
    return LlmValueGroupingConfig(categories=["Drehen", "Prüfen"], **overrides)


def test_llm_grouper_requires_a_client():
    """A ``None`` client (``get_llm_client()`` without a key) fails loud."""
    with pytest.raises(ValueError, match="requires an injected LLM client"):
        LlmValueGrouper(None, _llm_config())


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"categories": None}, "categories must be a non-empty list"),
        ({"categories": []}, "categories must be a non-empty list"),
        ({"categories": "Drehen"}, "categories must be a non-empty list"),
        ({"categories": ["Drehen", "  "]}, "must be non-empty strings"),
        ({"categories": ["Drehen", "Drehen"]}, "declared twice"),
        ({"categories": ["Drehen", "drehen"]}, "duplicates a category"),
        (
            {"category_descriptions": {"Montage": "Fügen"}},
            "is not a declared category",
        ),
        (
            {"category_descriptions": {"Drehen": "  "}},
            "must be a non-blank string",
        ),
        (
            {"category_descriptions": {"Drehen": 5}},
            "must be a non-blank string",
        ),
        (
            {"few_shot": [["Fertigdrehen", "Drehen"]]},
            "must be a \\(value, category\\)",
        ),
        ({"few_shot": [("Fertigdrehen",)]}, "must be a \\(value, category\\)"),
        ({"few_shot": [("", "Drehen")]}, "non-blank value"),
        (
            {"few_shot": [("Fertigdrehen", "Montage")]},
            "which is not declared",
        ),
    ],
)
def test_llm_config_rejects_invalid_input(overrides, match):
    """The config validation fails loud on every malformed field."""
    base = {"categories": ["Drehen", "Prüfen"], **overrides}
    with pytest.raises(ValueError, match=match):
        LlmValueGroupingConfig(**base)


def test_llm_grouper_classifies_against_declared_categories():
    """Happy path: every value maps to the answered category."""
    client = _MappingLLMClient(_response({"Drehen": "Drehen", "Prüfen": "Prüfen"}))
    grouper = LlmValueGrouper(client, _llm_config())
    mapping = grouper.group(["Drehen", "Prüfen"])
    assert mapping == {"Drehen": "Drehen", "Prüfen": "Prüfen"}
    assert len(client.calls) == 1
    messages, kwargs = client.calls[0]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert kwargs == {"temperature": 0.0, "response_format": {"type": "json_object"}}


def test_llm_grouping_prompt_lists_categories_and_values():
    """The prompt names the task, the categories and the values."""
    client = _MappingLLMClient(_response({"Drehen": "Drehen"}))
    grouper = LlmValueGrouper(client, _llm_config())
    grouper.group(["Drehen"])
    prompt = client.calls[0][0][0]["content"]
    assert (
        "Ordne jeden der folgenden Werte einer Spalte genau einer"
        " Kategorie zu." in prompt
    )
    assert "Kategorien:\n- Drehen\n- Prüfen\n" in prompt
    assert "- Verwende nur die aufgezählten Kategorien, keine neuen." in prompt
    assert prompt.endswith("Werte:\n" + json.dumps(["Drehen"], ensure_ascii=False))


def test_llm_grouping_prompt_carries_descriptions_and_few_shot():
    """Descriptions and few-shot examples reach the prompt verbatim."""
    config = _llm_config(
        category_descriptions={"Drehen": "Alles am rotierenden Werkstück"},
        few_shot=[("Fertigdrehen", "Drehen")],
    )
    client = _MappingLLMClient(_response({"Plandrehen": "Drehen"}))
    grouper = LlmValueGrouper(client, config)
    grouper.group(["Plandrehen"])
    prompt = client.calls[0][0][0]["content"]
    assert "- Drehen — Alles am rotierenden Werkstück\n" in prompt
    assert "- Prüfen\n" in prompt
    assert (
        "Beispiele (Wert -> Kategorie):\n"
        + json.dumps({"Fertigdrehen": "Drehen"}, ensure_ascii=False)
        in prompt
    )


def test_llm_grouping_prompt_allows_new_categories():
    """Exploration mode swaps the strict rule for a new-category rule."""
    config = _llm_config(allow_new_categories=True)
    client = _MappingLLMClient(_response({"Drehen": "Drehen"}))
    grouper = LlmValueGrouper(client, config)
    grouper.group(["Drehen"])
    prompt = client.calls[0][0][0]["content"]
    assert "- Verwende nur die aufgezählten Kategorien, keine neuen." not in prompt
    assert "vergib eine neue kurze Kategorie." in prompt


def test_llm_grouper_routes_unknown_answers_to_other_label(caplog):
    """An answer outside the declared categories routes to ``other_label``."""
    client = _MappingLLMClient(_response({"Drehen": "Fräsen"}))
    grouper = LlmValueGrouper(client, _llm_config())
    with caplog.at_level(logging.WARNING, logger=value_grouping.__name__):
        mapping = grouper.group(["Drehen"])
    assert mapping == {"Drehen": "Other"}
    warning = caplog.records[-1]
    assert warning.getMessage() == (
        "LLM value grouper: answer 'Fräsen' for value 'Drehen' is not one"
        " of the declared categories ['Drehen', 'Prüfen']; the value"
        " routes to 'Other'"
    )


def test_llm_grouper_case_drift_resolves_to_declared_spelling():
    """A case-drifted answer maps to the declared category spelling."""
    client = _MappingLLMClient(_response({"Drehen": "drehen"}))
    grouper = LlmValueGrouper(client, _llm_config())
    mapping = grouper.group(["Drehen"])
    assert mapping == {"Drehen": "Drehen"}


def test_llm_grouper_new_categories_first_spelling_wins():
    """Exploration mode keeps the first spelling of a new category."""
    config = _llm_config(allow_new_categories=True)
    client = _MappingLLMClient(
        _response({"Schweißen": "Fügeverfahren", "Heften": "fügeverfahren"})
    )
    grouper = LlmValueGrouper(client, config)
    mapping = grouper.group(["Schweißen", "Heften"])
    assert mapping == {"Schweißen": "Fügeverfahren", "Heften": "Fügeverfahren"}


def test_llm_grouper_chunks_requests():
    """A run beyond the chunk size spans one call per chunk."""
    values = [f"Wert {index}" for index in range(_LABELLER_CHUNK_SIZE + 1)]
    client = _MappingLLMClient(
        _response({value: "Drehen" for value in values[:-1]}),
        _response({values[-1]: "Prüfen"}),
    )
    grouper = LlmValueGrouper(client, _llm_config())
    mapping = grouper.group(values)
    assert len(client.calls) == 2
    assert mapping[values[-1]] == "Prüfen"
    assert all(mapping[value] == "Drehen" for value in values[:-1])
    assert client.calls[1][0][0]["content"].endswith(
        "Werte:\n" + json.dumps([values[-1]], ensure_ascii=False)
    )


def test_llm_grouper_classifies_duplicates_once():
    """A repeated value in one run is asked once."""
    client = _MappingLLMClient(_response({"Drehen": "Drehen"}))
    grouper = LlmValueGrouper(client, _llm_config())
    mapping = grouper.group(["Drehen", "Drehen", "Drehen"])
    assert mapping == {"Drehen": "Drehen"}
    assert len(client.calls) == 1


def test_llm_grouper_memo_across_group_calls():
    """A repeated ``group()`` call answers from the memo, never re-billing."""
    client = _MappingLLMClient(_response({"Drehen": "Drehen"}))
    grouper = LlmValueGrouper(client, _llm_config())
    first = grouper.group(["Drehen"])
    second = grouper.group(["Drehen"])
    assert first == second == {"Drehen": "Drehen"}
    assert len(client.calls) == 1


def test_llm_grouper_min_share_collapses_small_groups():
    """Groups below ``min_share`` collapse into ``other_label``."""
    client = _MappingLLMClient(_response({"drehen": "Drehen", "prüfen": "Prüfen"}))
    config = _llm_config(min_share=0.6, other_label="Sonstiges")
    grouper = LlmValueGrouper(client, config)
    mapping = grouper.group(["drehen"] * 6 + ["prüfen"])
    assert mapping["drehen"] == "Drehen"
    assert mapping["prüfen"] == "Sonstiges"


def test_llm_grouper_applies_custom_overrides_last():
    """Explicit overrides replace the classified category."""
    client = _MappingLLMClient(_response({"Plandrehen": "Drehen"}))
    config = _llm_config(custom_overrides={"Plandrehen": "Montage"})
    grouper = LlmValueGrouper(client, config)
    mapping = grouper.group(["Plandrehen"])
    assert mapping == {"Plandrehen": "Montage"}


def test_llm_grouper_empty_input_makes_no_call():
    """An empty value list returns ``{}`` without a client call."""
    grouper = LlmValueGrouper(_ExplodingLLMClient(), _llm_config())
    assert grouper.group([]) == {}


def test_llm_strategy_satisfies_the_protocol():
    """The LLM core is a ``ValueGroupingStrategy``."""
    strategy = _LlmStrategy(_llm_config(), _MappingLLMClient(), {})
    assert isinstance(strategy, ValueGroupingStrategy)


def test_llm_strategy_clusters_declared_categories_in_order():
    """``cluster`` returns declared-category clusters plus singletons."""
    client = _MappingLLMClient(
        _response(
            {
                "Versand": "Räumen",
                "Plandrehen": "Drehen",
                "Qualität prüfen": "prüfen",
            }
        )
    )
    strategy = _LlmStrategy(_llm_config(), client, {})
    values = ["Versand", "Plandrehen", "Qualität prüfen"]
    clusters = strategy.cluster(values, Counter(values))
    assert clusters == [["Plandrehen"], ["Qualität prüfen"], ["Versand"]]


def test_llm_grouper_rejects_transport_garbage():
    """A response that is not valid JSON fails the whole pass loud."""
    client = _MappingLLMClient("kein JSON")
    grouper = LlmValueGrouper(client, _llm_config())
    with pytest.raises(
        ValueError, match="LLM value grouper response is not valid JSON"
    ):
        grouper.group(["Drehen"])


def test_llm_grouper_maps_key_drift_back(caplog):
    """A drifted response key maps back to its requested value."""
    client = _MappingLLMClient(_response({"masskontrolle": "Drehen"}))
    grouper = LlmValueGrouper(client, _llm_config())
    with caplog.at_level(logging.WARNING, logger=value_grouping.__name__):
        mapping = grouper.group(["MASSKONTROLLE"])
    assert mapping == {"MASSKONTROLLE": "Drehen"}
    assert caplog.records[-1].getMessage() == (
        "LLM value grouper key drift accepted: response key 'masskontrolle'"
        " mapped back to requested value 'MASSKONTROLLE'"
    )


def test_llm_run_matrix_row():
    """A completed LLM run contributes a row to the run matrix."""
    client = _MappingLLMClient(_response({"Drehen": "Drehen", "Versand": "Prüfen"}))
    grouper = LlmValueGrouper(client, _llm_config())
    values = ["Drehen", "Versand"]
    matrix = run_matrix({"llm": grouper.group(values)}, values)
    assert matrix["llm"]["group_count"] == 2
    assert matrix["llm"]["coverage"] == 1.0
    assert "gold_pairs" not in matrix["llm"]


# --- Frozen mapping artifact (ADR 0014 Decision 10, T-0071 Step 2) ---


_FROZEN_YML = """\
# This file was developed with AI assistance.
column: Kurztext
model: FhGenie-demo-model
categories:
- Drehen
- Prüfen
mapping:
  MASSKONTROLLE: Prüfen
  Drehen: Drehen
"""


def _saved_artifact(tmp_path):
    """Save the standard mapping artifact into ``tmp_path``."""
    return save_frozen_grouping(
        {"MASSKONTROLLE": "Prüfen", "Drehen": "Drehen"},
        "Kurztext",
        tmp_path / "frozen_grouping_kurztext.yml",
        model="FhGenie-demo-model",
        categories=["Drehen", "Prüfen"],
    )


def test_frozen_grouping_save_then_load_roundtrip(tmp_path):
    """Save writes a loader-compatible artifact; load returns the mapping."""
    artifact = _saved_artifact(tmp_path)
    assert artifact.exists()
    assert (
        artifact.read_text(encoding="utf-8").splitlines()[0]
        == "# This file was developed with AI assistance."
    )
    loaded = load_frozen_grouping(artifact)
    assert loaded == {"MASSKONTROLLE": "Prüfen", "Drehen": "Drehen"}
    assert list(loaded) == ["MASSKONTROLLE", "Drehen"]


def test_frozen_grouping_save_minimal_document(tmp_path):
    """Without provenance the artifact holds only column and mapping."""
    artifact = save_frozen_grouping(
        {"Drehen": "Drehen"}, "Kurztext", tmp_path / "m.yml"
    )
    text = artifact.read_text(encoding="utf-8")
    assert "model" not in text
    assert "categories" not in text
    assert load_frozen_grouping(artifact) == {"Drehen": "Drehen"}


@pytest.mark.parametrize(
    "mapping, match",
    [
        ({}, "mapping must be a non-empty mapping"),
        ("Drehen", "mapping must be a non-empty mapping"),
        ({3: "Drehen"}, "mapping keys must be non-empty strings"),
        ({"  ": "Drehen"}, "mapping keys must be non-empty strings"),
        ({"Drehen": 5}, "must be a non-empty string"),
        ({"Drehen": "  "}, "must be a non-empty string"),
    ],
)
def test_frozen_grouping_save_rejects_invalid_mapping(mapping, match, tmp_path):
    """A malformed review mapping fails loud before anything is written."""
    with pytest.raises(ValueError, match=match):
        save_frozen_grouping(mapping, "Kurztext", tmp_path / "bad.yml")
    assert not (tmp_path / "bad.yml").exists()


def test_frozen_grouping_save_rejects_blank_column(tmp_path):
    """A blank column fails loud before anything is written."""
    with pytest.raises(ValueError, match="column must be a non-empty string"):
        save_frozen_grouping({"Drehen": "Drehen"}, "  ", tmp_path / "bad.yml")
    assert not (tmp_path / "bad.yml").exists()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"model": "  "}, "model must be a non-empty string"),
        ({"model": 5}, "model must be a non-empty string"),
        ({"categories": []}, "categories must be a non-empty list"),
        ({"categories": "Drehen"}, "categories must be a non-empty list"),
        ({"categories": ["Drehen", "  "]}, "categories must be a non-empty list"),
    ],
)
def test_frozen_grouping_save_rejects_invalid_provenance(kwargs, match, tmp_path):
    """A malformed model name or provenance category list fails loud."""
    with pytest.raises(ValueError, match=match):
        save_frozen_grouping(
            {"Drehen": "Drehen"}, "Kurztext", tmp_path / "bad.yml", **kwargs
        )
    assert not (tmp_path / "bad.yml").exists()


def test_frozen_grouping_load_rejects_missing_file(tmp_path):
    """A load of a non-existent artifact fails loud as a missing file."""
    with pytest.raises(FileNotFoundError):
        load_frozen_grouping(tmp_path / "missing.yml")


@pytest.mark.parametrize(
    "text, match",
    [
        ("- a\n- b\n", "must contain a yml mapping"),
        ("column: Kurztext\n", "missing: \\['mapping'\\]"),
        ("mapping:\n  A: B\n", "missing: \\['column'\\]"),
        ("extra: 1\ncolumn: Kurztext\nmapping:\n  A: B\n", "unknown: \\['extra'\\]"),
        (
            "column: ''\nmapping:\n  A: B\n",
            "file column must be a non-empty string",
        ),
        (
            "column: Kurztext\nmodel: ''\nmapping:\n  A: B\n",
            "file model must be a non-empty string",
        ),
        (
            "column: Kurztext\ncategories: []\nmapping:\n  A: B\n",
            "file categories must be a non-empty list",
        ),
        (
            "column: Kurztext\nmapping: {}\n",
            "file mapping must be a non-empty mapping",
        ),
        (
            "column: Kurztext\nmapping:\n  A: 5\n",
            "mapping for 'A' must be a non-empty string",
        ),
    ],
)
def test_frozen_grouping_load_rejects_schema_violations(text, match, tmp_path):
    """Every hand-written deviation from the schema fails the strict load."""
    artifact = tmp_path / "hand_written.yml"
    artifact.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_frozen_grouping(artifact)


def test_frozen_grouping_load_accepts_a_valid_handwritten_file(tmp_path):
    """A valid hand-written artifact (provenance aside) loads unchanged."""
    artifact = tmp_path / "hand_written.yml"
    artifact.write_text(_FROZEN_YML, encoding="utf-8")
    assert load_frozen_grouping(artifact) == {
        "MASSKONTROLLE": "Prüfen",
        "Drehen": "Drehen",
    }


def test_custom_overrides_snippet_renders_the_mapping(tmp_path):
    """The snippet is valid yml reproducing the artifact under custom_overrides."""
    import yaml

    snippet = custom_overrides_snippet(_saved_artifact(tmp_path))
    assert snippet.splitlines()[0] == "custom_overrides:"
    assert yaml.safe_load(snippet) == {
        "custom_overrides": {"MASSKONTROLLE": "Prüfen", "Drehen": "Drehen"}
    }


def test_loaded_artifact_has_the_last_word_as_custom_overrides(tmp_path):
    """The frozen artifact, wired as custom_overrides, overrides the core answer."""
    client = _MappingLLMClient(
        _response({"Drehen": "Prüfen", "MASSKONTROLLE": "Drehen"})
    )
    overrides = load_frozen_grouping(_saved_artifact(tmp_path))
    grouper = LlmValueGrouper(client, _llm_config(custom_overrides=overrides))
    assert grouper.group(["Drehen", "MASSKONTROLLE"]) == {
        "Drehen": "Drehen",
        "MASSKONTROLLE": "Prüfen",
    }


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
