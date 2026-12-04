# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the test suite for the gold-sample analysis helpers.

It covers loading, drawing, interrater agreement, gold comparison, the run
matrix, the method diff, the gold sweep and the LLM labeller of
``value_grouping`` with hand-computed fixtures. The embedding-based sweep
tests stub the model seam, and the labeller tests stub the client seam, so
the suite runs without the ``[embeddings]`` extra, without any model download
and without any network call.
Usage: pytest ofact/env/data_integration/tests/test_value_grouping_gold_sample.py
"""

import json
import logging
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from ofact.env.data_integration.preprocessing.preprocessing import value_grouping
from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
    EmbeddingValueGrouper,
    GoldSample,
    GoldSampleEntry,
    compare_to_gold_sample,
    draw_gold_sample_values,
    fill_agreed_labels,
    gold_sample_agreement,
    label_gold_sample,
    load_gold_sample,
    method_diff,
    run_matrix,
    save_gold_sample,
    sweep_gold_sample,
)


# ── Shared fixtures ───────────────────────────────────────────────────────────


def _entry(value, **labels):
    """Build one gold-sample entry dict, unspecified labels default to None."""
    return {
        "value": value,
        "label_a": labels.get("label_a"),
        "label_b": labels.get("label_b"),
        "label": labels.get("label"),
    }


def _sample(entries):
    """Build a two-annotator GoldSample around the given entry dicts."""
    return GoldSample(
        source="probe.csv",
        column="Kurztext",
        annotators=["Anja", "Ben"],
        entries=[GoldSampleEntry(**entry) for entry in entries],
    )


def _labelled_sample(pairs):
    """Build a GoldSample from (value, final label) pairs, draft otherwise."""
    return _sample([_entry(value, label=label) for value, label in pairs])


def _write_sample(
    path, entries, source="probe.csv", column="Kurztext", annotators=("Anja", "Ben")
):
    """Write a gold-sample yml file and return its path."""
    document = {
        "source": source,
        "column": column,
        "annotators": annotators,
        "entries": entries,
    }
    path.write_text(
        yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


_ENTRY = _entry("Drehen")


# --- load_gold_sample ---


def test_load_gold_sample_round_trip(tmp_path):
    """A well-formed file loads with every field preserved, in file order."""
    entries = [
        _entry("Drehen", label_a="spanen", label_b="spanen", label="spanen"),
        _entry("Prüfen"),
    ]
    path = _write_sample(tmp_path / "gold.yml", entries)
    sample = load_gold_sample(path)
    assert sample.source == "probe.csv"
    assert sample.column == "Kurztext"
    assert sample.annotators == ["Anja", "Ben"]
    assert [entry.value for entry in sample.entries] == ["Drehen", "Prüfen"]
    first = sample.entries[0]
    assert (first.label_a, first.label_b, first.label) == ("spanen",) * 3
    assert sample.entries[1].label is None


def test_load_gold_sample_accepts_empty_annotators(tmp_path):
    """A draft before the probe starts carries an empty annotator list."""
    path = _write_sample(tmp_path / "gold.yml", [_ENTRY], annotators=())
    sample = load_gold_sample(path)
    assert sample.annotators == []


def test_load_gold_sample_rejects_missing_file(tmp_path):
    """A missing file raises before any schema validation."""
    with pytest.raises(FileNotFoundError):
        load_gold_sample(tmp_path / "absent.yml")


def test_load_gold_sample_rejects_non_mapping_document(tmp_path):
    """A yml list at the top level is not a gold sample."""
    path = tmp_path / "gold.yml"
    path.write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_gold_sample(path)


def test_load_gold_sample_rejects_missing_top_level_key(tmp_path):
    """The top-level schema is fixed; a missing key fails."""
    document = {"source": "probe.csv", "column": "Kurztext", "entries": [_ENTRY]}
    path = tmp_path / "gold.yml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError):
        load_gold_sample(path)


def test_load_gold_sample_rejects_unknown_top_level_key(tmp_path):
    """The top-level schema is fixed; an extra key fails."""
    document = {
        "source": "probe.csv",
        "column": "Kurztext",
        "annotators": [],
        "entries": [_ENTRY],
        "sampling": "uniform",
    }
    path = tmp_path / "gold.yml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError):
        load_gold_sample(path)


@pytest.mark.parametrize("key", ["source", "column"])
def test_load_gold_sample_rejects_blank_string_fields(tmp_path, key):
    """Source and column must be non-blank strings."""
    kwargs = {"source": "probe.csv", "column": "Kurztext"}
    kwargs[key] = " "
    path = _write_sample(tmp_path / "gold.yml", [_ENTRY], **kwargs)
    with pytest.raises(ValueError):
        load_gold_sample(path)


def test_load_gold_sample_rejects_malformed_annotators(tmp_path):
    """Annotators must be a list of non-empty strings."""
    path = _write_sample(tmp_path / "a.yml", [_ENTRY], annotators="Anja, Ben")
    with pytest.raises(ValueError):
        load_gold_sample(path)
    path = _write_sample(tmp_path / "b.yml", [_ENTRY], annotators=["Anja", 3])
    with pytest.raises(ValueError):
        load_gold_sample(path)


def test_load_gold_sample_rejects_empty_entries(tmp_path):
    """An entry list without entries fails."""
    path = _write_sample(tmp_path / "gold.yml", [])
    with pytest.raises(ValueError):
        load_gold_sample(path)


def test_load_gold_sample_rejects_entry_with_wrong_keys(tmp_path):
    """Entry keys are fixed; missing or extra keys fail with the position."""
    missing_label = {"value": "x", "label_a": None, "label_b": None}
    path = _write_sample(tmp_path / "a.yml", [missing_label])
    with pytest.raises(ValueError):
        load_gold_sample(path)
    path = _write_sample(tmp_path / "b.yml", [dict(_ENTRY, value="x", note="extra")])
    with pytest.raises(ValueError):
        load_gold_sample(path)


def test_load_gold_sample_rejects_bad_value(tmp_path):
    """Values must be non-blank strings."""
    path = _write_sample(tmp_path / "a.yml", [dict(_ENTRY, value=5)])
    with pytest.raises(ValueError):
        load_gold_sample(path)
    path = _write_sample(tmp_path / "b.yml", [dict(_ENTRY, value="   ")])
    with pytest.raises(ValueError):
        load_gold_sample(path)


def test_load_gold_sample_rejects_non_string_label(tmp_path):
    """Labels must be strings or null."""
    path = _write_sample(tmp_path / "gold.yml", [dict(_ENTRY, value="x", label_b=3)])
    with pytest.raises(ValueError):
        load_gold_sample(path)


def test_load_gold_sample_blank_labels_count_as_unlabelled(tmp_path):
    """Empty and whitespace-only labels load as unlabelled."""
    entries = [_entry("x", label_a="   ", label_b="", label="")]
    path = _write_sample(tmp_path / "gold.yml", entries)
    sample = load_gold_sample(path)
    assert sample.entries[0].label_a is None
    assert sample.entries[0].label_b is None
    assert sample.entries[0].label is None


def test_load_gold_sample_rejects_duplicate_value(tmp_path):
    """Each distinct value may appear once."""
    entries = [_entry("Drehen"), _entry("Drehen")]
    path = _write_sample(tmp_path / "gold.yml", entries)
    with pytest.raises(ValueError, match="Drehen"):
        load_gold_sample(path)


# --- draw_gold_sample_values ---


def test_draw_gold_sample_values_is_reproducible():
    """The same seed draws the same distinct sample every time."""
    values = [f"v{i}" for i in range(50)] * 3
    first = draw_gold_sample_values(values, 10, seed=42)
    second = draw_gold_sample_values(values, 10, seed=42)
    assert first == second
    assert len(first) == 10
    assert len(set(first)) == 10


def test_draw_gold_sample_values_draws_a_distinct_subset():
    """The draw is over distinct values, never duplicate rows."""
    values = ["aa"] * 5 + ["bb"] * 4 + ["cc"] * 3 + ["dd"] * 2 + ["ee"]
    drawn = draw_gold_sample_values(values, 3, seed=0)
    assert len(drawn) == 3
    assert len(set(drawn)) == 3
    assert set(drawn) <= {"aa", "bb", "cc", "dd", "ee"}


def test_draw_gold_sample_values_orders_by_frequency_then_value():
    """Rows are most frequent first, ties alphabetically."""
    values = ["aa"] * 5 + ["zz"] * 5 + ["bb"] * 4 + ["cc"] * 3 + ["dd"] * 2 + ["ee"]
    assert draw_gold_sample_values(values, 6, seed=1) == [
        "aa",
        "zz",
        "bb",
        "cc",
        "dd",
        "ee",
    ]


def test_draw_gold_sample_values_returns_every_value_when_count_exceeds():
    """Small columns give the whole distinct value list, not an error."""
    values = ["bb", "aa", "bb"]
    assert draw_gold_sample_values(values, 100, seed=7) == ["bb", "aa"]


def test_draw_gold_sample_values_empty_column():
    """An empty column yields an empty draw."""
    assert draw_gold_sample_values([], 5, seed=1) == []


def test_draw_gold_sample_values_rejects_bad_counts():
    """Zero, negative and non-integer counts fail before any draw."""
    for count in (0, -3, 2.5):
        with pytest.raises(ValueError):
            draw_gold_sample_values(["aa"], count, seed=1)


# --- gold_sample_agreement ---


def test_gold_sample_agreement_full_agreement():
    """Two identical labellings agree on every share."""
    sample = _sample(
        [
            _entry("a", label_a="spanen", label_b="spanen", label="spanen"),
            _entry("b", label_a="pruefen", label_b="pruefen", label="pruefen"),
            _entry("c", label_a="richten", label_b="richten", label="richten"),
        ]
    )
    report = gold_sample_agreement(sample)
    assert report == {
        "entries": 3,
        "final_labelled": 3,
        "agreement_labelled": 3,
        "label_agreement_share": 1.0,
        "partition_agreement_share": 1.0,
    }


def test_gold_sample_agreement_partial_hand_computed():
    """(x,x), (x,y), (y,y): label share 2/3, partition share 1/3."""
    sample = _sample(
        [
            _entry("a", label_a="x", label_b="x"),
            _entry("b", label_a="x", label_b="y"),
            _entry("c", label_a="y", label_b="y"),
        ]
    )
    report = gold_sample_agreement(sample)
    assert report["entries"] == 3
    assert report["final_labelled"] == 0
    assert report["agreement_labelled"] == 3
    assert report["label_agreement_share"] == pytest.approx(2 / 3)
    assert report["partition_agreement_share"] == pytest.approx(1 / 3)


def test_gold_sample_agreement_folds_case_and_whitespace():
    """Casing and stray whitespace cannot fake disagreement."""
    sample = _sample(
        [
            _entry("a", label_a=" Spanen ", label_b="spanen"),
            _entry("b", label_a="spanen", label_b="SPANen"),
        ]
    )
    report = gold_sample_agreement(sample)
    assert report["label_agreement_share"] == 1.0
    assert report["partition_agreement_share"] == 1.0


def test_gold_sample_agreement_partition_survives_renaming():
    """Purely renamed group labels drop the label share, not the partition."""
    sample = _sample(
        [
            _entry("a", label_a="spanen", label_b="zerspanen"),
            _entry("b", label_a="spanen", label_b="zerspanen"),
            _entry("c", label_a="fraesen", label_b="bohren"),
        ]
    )
    report = gold_sample_agreement(sample)
    assert report["label_agreement_share"] == 0.0
    assert report["partition_agreement_share"] == 1.0


def test_gold_sample_agreement_counts_label_states_separately():
    """Unlabelled, final-only, probe-only and complete entries split cleanly."""
    sample = _sample(
        [
            _entry("a"),
            _entry("b", label="spanen"),
            _entry("c", label_a="x", label_b="x"),
            _entry("d", label_a="y", label_b="y", label="y"),
        ]
    )
    report = gold_sample_agreement(sample)
    assert report["entries"] == 4
    assert report["final_labelled"] == 2
    assert report["agreement_labelled"] == 2
    assert report["label_agreement_share"] == 1.0
    assert report["partition_agreement_share"] == 1.0


def test_gold_sample_agreement_without_labels_is_zero():
    """Shares are 0.0 while nothing is doubly-labelled."""
    report = gold_sample_agreement(_sample([_entry("a"), _entry("b")]))
    assert report["agreement_labelled"] == 0
    assert report["label_agreement_share"] == 0.0
    assert report["partition_agreement_share"] == 0.0


# --- compare_to_gold_sample ---


def test_compare_to_gold_sample_perfect_run():
    """A run that reproduces the gold partition scores 1.0 everywhere."""
    sample = _labelled_sample([("a", "G1"), ("b", "G1"), ("c", "G2")])
    report = compare_to_gold_sample({"a": "x", "b": "x", "c": "y"}, sample)
    assert report["gold_labelled"] == 3
    assert report["gold_evaluated"] == 3
    assert report["gold_missing_from_mapping"] == 0
    assert report["gold_other_share"] == 0.0
    assert report["gold_correct_pair_count"] == 1
    assert report["gold_precision"] == 1.0
    assert report["gold_recall"] == 1.0
    assert report["gold_f1"] == 1.0


def test_compare_to_gold_sample_flags_wrongly_merged_pairs():
    """Gold-separate values sharing a canonical are a false merge."""
    sample = _labelled_sample([("a", "G1"), ("b", "G2")])
    report = compare_to_gold_sample({"a": "x", "b": "x"}, sample)
    assert report["gold_wrongly_merged_pair_count"] == 1
    assert report["gold_wrongly_merged_pairs"] == [["a", "b"]]
    assert report["gold_precision"] == 0.0
    assert report["gold_recall"] == 0.0
    assert report["gold_f1"] == 0.0


def test_compare_to_gold_sample_flags_wrongly_split_pairs():
    """Gold-together values in different groups are a false split."""
    sample = _labelled_sample([("a", "G1"), ("b", "G1")])
    report = compare_to_gold_sample({"a": "x", "b": "y"}, sample)
    assert report["gold_wrongly_split_pair_count"] == 1
    assert report["gold_wrongly_split_pairs"] == [["a", "b"]]
    assert report["gold_precision"] == 0.0
    assert report["gold_recall"] == 0.0


def test_compare_to_gold_sample_mixed_run_hand_computed():
    """Hand-computed mixed case: P=1/4, R=1/2, F1=1/3."""
    sample = _labelled_sample(
        [("a", "G1"), ("b", "G1"), ("c", "G2"), ("d", "G2"), ("e", "G3")]
    )
    report = compare_to_gold_sample(
        {"a": "x", "b": "x", "c": "x", "d": "y", "e": "y"}, sample
    )
    assert report["gold_correct_pair_count"] == 1
    assert report["gold_wrongly_merged_pairs"] == [["a", "c"], ["b", "c"], ["d", "e"]]
    assert report["gold_wrongly_split_pairs"] == [["c", "d"]]
    assert report["gold_precision"] == pytest.approx(0.25)
    assert report["gold_recall"] == pytest.approx(0.5)
    assert report["gold_f1"] == pytest.approx(1 / 3)


def test_compare_to_gold_sample_excludes_both_other_pairs():
    """A fully-other pair carries no judgement, only the other share."""
    sample = _labelled_sample([("a", "G1"), ("b", "G1")])
    report = compare_to_gold_sample({"a": "Other", "b": "Other"}, sample)
    assert report["gold_other_share"] == 1.0
    assert report["gold_correct_pair_count"] == 0
    assert report["gold_wrongly_merged_pair_count"] == 0
    assert report["gold_wrongly_split_pair_count"] == 0
    assert report["gold_f1"] == 0.0


def test_compare_to_gold_sample_counts_one_other_side_as_split():
    """One value in the other bucket splits it from its gold partner."""
    sample = _labelled_sample([("a", "G1"), ("b", "G1")])
    report = compare_to_gold_sample({"a": "x", "b": "Other"}, sample)
    assert report["gold_other_share"] == 0.5
    assert report["gold_wrongly_split_pairs"] == [["a", "b"]]


def test_compare_to_gold_sample_honours_a_custom_other_label():
    """A German report language uses 'Sonstiges' as the other bucket."""
    sample = _labelled_sample([("a", "G1"), ("b", "G1")])
    report = compare_to_gold_sample(
        {"a": "Sonstiges", "b": "Sonstiges"}, sample, other_label="Sonstiges"
    )
    assert report["gold_other_share"] == 1.0
    assert report["gold_wrongly_split_pair_count"] == 0


def test_compare_to_gold_sample_reports_missing_values():
    """Sample values the run never saw stay counted as missing."""
    sample = _labelled_sample([("a", "G1"), ("b", "G1"), ("c", "G2")])
    report = compare_to_gold_sample({"a": "x", "b": "x"}, sample)
    assert report["gold_labelled"] == 3
    assert report["gold_evaluated"] == 2
    assert report["gold_missing_from_mapping"] == 1
    assert report["gold_correct_pair_count"] == 1


def test_compare_to_gold_sample_skips_unlabelled_entries():
    """Unlabelled sample values never enter any pair."""
    sample = _sample([_entry("a", label="G1"), _entry("b", label="G1"), _entry("c")])
    report = compare_to_gold_sample({"a": "x", "b": "x", "c": "z"}, sample)
    assert report["gold_labelled"] == 2
    assert report["gold_evaluated"] == 2
    assert report["gold_correct_pair_count"] == 1
    assert report["gold_f1"] == 1.0


def test_compare_to_gold_sample_folds_gold_labels():
    """Gold labels differing only in casing describe one group."""
    sample = _labelled_sample([("a", " G1 "), ("b", "g1")])
    report = compare_to_gold_sample({"a": "x", "b": "y"}, sample)
    assert report["gold_wrongly_split_pairs"] == [["a", "b"]]


def test_compare_to_gold_sample_with_too_few_values_is_zero():
    """Fewer than two evaluable values leave every metric at zero."""
    single = _labelled_sample([("a", "G1")])
    report = compare_to_gold_sample({"a": "x"}, single)
    assert report["gold_evaluated"] == 1
    assert report["gold_f1"] == 0.0
    unlabelled = _sample([_entry("a")])
    report = compare_to_gold_sample({"a": "x"}, unlabelled)
    assert report["gold_evaluated"] == 0
    assert report["gold_f1"] == 0.0


# --- run_matrix ---


def test_run_matrix_combines_sweep_and_gold_metrics():
    """A row is the sweep metrics plus the full gold report."""
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    sample = _labelled_sample([("aa", "G1"), ("bb", "G1"), ("cc", "G2")])
    runs = {"leader": {"aa": "aa", "bb": "aa", "cc": "cc"}}
    report = run_matrix(runs, values, gold_sample=sample)
    assert report == {
        "leader": {
            "group_count": 2,
            "coverage": 1.0,
            "largest_group_share": 0.7,
            "other_share": 0.0,
            "gold_labelled": 3,
            "gold_evaluated": 3,
            "gold_missing_from_mapping": 0,
            "gold_other_share": 0.0,
            "gold_correct_pair_count": 1,
            "gold_wrongly_merged_pair_count": 0,
            "gold_wrongly_split_pair_count": 0,
            "gold_precision": 1.0,
            "gold_recall": 1.0,
            "gold_f1": 1.0,
            "gold_wrongly_merged_pairs": [],
            "gold_wrongly_split_pairs": [],
        }
    }


def test_run_matrix_without_gold_returns_sweep_metrics_only():
    """Rows without a gold sample carry exactly the four sweep metrics."""
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    runs = {"emb": {"aa": "aa", "bb": "aa", "cc": "cc"}}
    assert run_matrix(runs, values) == {
        "emb": {
            "group_count": 2,
            "coverage": 1.0,
            "largest_group_share": 0.7,
            "other_share": 0.0,
        }
    }


def test_run_matrix_preserves_run_order():
    """Rows keep the runs' definition order for stable report tables."""
    runs = {"leader": {"aa": "aa"}, "single": {"aa": "aa"}}
    assert list(run_matrix(runs, ["aa"])) == ["leader", "single"]


def test_run_matrix_without_runs_is_empty():
    """No runs, no rows — regardless of the column."""
    assert run_matrix({}, ["aa"]) == {}
    assert run_matrix({}, []) == {}


def test_run_matrix_rejects_empty_values_with_runs():
    """Comparing runs of an empty column is a caller bug."""
    with pytest.raises(ValueError):
        run_matrix({"emb": {}}, [])


def test_run_matrix_rejects_foreign_mapping_values():
    """Mapping values outside the column fail loudly, naming the run."""
    runs = {"typo": {"aa": "aa", "zz": "z"}}
    with pytest.raises(ValueError, match="typo"):
        run_matrix(runs, ["aa", "bb"])


def test_run_matrix_tracks_the_other_bucket():
    """Sweep and gold other-share answer two different questions."""
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    sample = _labelled_sample([("aa", "G1"), ("bb", "G1"), ("cc", "G2")])
    runs = {"cut": {"aa": "aa", "bb": "Other", "cc": "cc"}}
    row = run_matrix(runs, values, gold_sample=sample)["cut"]
    assert row["other_share"] == pytest.approx(0.3)
    assert row["gold_other_share"] == pytest.approx(1 / 3)
    assert row["gold_wrongly_split_pairs"] == [["aa", "bb"]]


# --- method_diff ---


def test_method_diff_lists_disagreements_sorted():
    """Only common values with differing targets appear, alphabetically."""
    single = {"aa": "aa", "bb": "aa", "cc": "cc", "dd": "dd"}
    leader = {"aa": "aa", "bb": "bb", "cc": "cc", "dd": "d"}
    diff = method_diff(single, leader, name_a="single", name_b="leader")
    assert diff == {
        "bb": {"single": "aa", "leader": "bb"},
        "dd": {"single": "dd", "leader": "d"},
    }
    assert list(diff) == ["bb", "dd"]


def test_method_diff_ignores_agreeing_and_foreign_values():
    """Agreeing targets and one-sided values never appear."""
    single = {"aa": "aa", "xx": "yy"}
    leader = {"aa": "aa", "bb": "bb"}
    assert method_diff(single, leader) == {}


# --- sweep_gold_sample ---


# cos(aa, bb) = 0.8, cos(bb, cc) = 0.6, cos(aa, cc) = 0.0
_SWEEP_VECTORS = {"aa": [1.0, 0.0], "bb": [1.0, 0.75], "cc": [0.0, 1.0]}


def _monkeypatch_sweep_embeddings(monkeypatch):
    """Patch EmbeddingValueGrouper._embed with deterministic stub vectors."""

    def _stub_embed(self, values):
        return np.array([_SWEEP_VECTORS[v] for v in values], dtype=float)

    monkeypatch.setattr(EmbeddingValueGrouper, "_embed", _stub_embed)


def test_sweep_gold_sample_merges_metrics_per_threshold(monkeypatch):
    """Each threshold row combines the sweep metrics with the gold metrics."""
    _monkeypatch_sweep_embeddings(monkeypatch)
    values = ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3
    sample = _labelled_sample([("aa", "spanen"), ("bb", "spanen"), ("cc", "pruefen")])
    report = sweep_gold_sample(
        values, [0.85, 0.7], sample, fold_near_duplicates_first=False
    )
    assert report[0.85]["group_count"] == 3
    assert report[0.85]["gold_wrongly_split_pair_count"] == 1
    assert report[0.85]["gold_f1"] == 0.0
    assert report[0.7]["group_count"] == 2
    assert report[0.7]["gold_correct_pair_count"] == 1
    assert report[0.7]["gold_f1"] == 1.0


def test_sweep_gold_sample_empty_values_mirrors_sweep_thresholds():
    """Empty values yield empty-metric rows with zero gold metrics."""
    sample = _labelled_sample([("aa", "spanen"), ("bb", "pruefen")])
    report = sweep_gold_sample([], [0.8, 0.9], sample)
    assert set(report) == {0.8, 0.9}
    assert report[0.8]["group_count"] == 0
    assert report[0.8]["gold_evaluated"] == 0
    assert report[0.8]["gold_missing_from_mapping"] == 2
    assert report[0.8]["gold_f1"] == 0.0


def test_sweep_gold_sample_rejects_invalid_parameters():
    """similarity_threshold and unknown keys fail before any embedding."""
    sample = _labelled_sample([("aa", "spanen")])
    with pytest.raises(TypeError):
        sweep_gold_sample(["aa"], [0.8], sample, similarity_threshold=0.9)
    with pytest.raises(TypeError):
        sweep_gold_sample(["aa"], [0.8], sample, fold_tresholds_first=True)


# --- label_gold_sample (LLM passes via stub clients at the seam) ---


class _RecordingClient:
    """Stub LLM client: records calls and replays a canned response."""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.response


class _ExplodingClient:
    """Stub LLM client: any call fails the test (no call is expected)."""

    def complete(self, messages, **kwargs):
        raise AssertionError("llm client must not be called")


def _go_tern(values):
    """Build a canned JSON response mapping each value to a go/tern label."""
    return json.dumps({value: " Ternarbeit " for value in values}, ensure_ascii=False)


def test_label_gold_sample_fills_the_requested_slot():
    """One pass labels every open entry of the slot, labels stored stripped."""
    sample = _sample([_entry("Drehen"), _entry("Schweißen")])
    client = _RecordingClient(_go_tern(["Drehen", "Schweißen"]))
    labelled = label_gold_sample(sample, client, "label_a", "GLM 5.2")
    assert [entry.label_a for entry in labelled.entries] == [
        "Ternarbeit",
        "Ternarbeit",
    ]
    assert [entry.label_b for entry in labelled.entries] == [None, None]
    assert [entry.label for entry in labelled.entries] == [None, None]
    assert labelled.annotators == ["Anja", "Ben", "GLM 5.2"]


def test_label_gold_sample_passes_one_call_with_temperature_zero():
    """Small samples stay one complete() call at temperature 0.0 and json_object."""
    sample = _sample([_entry("Drehen"), _entry("Prüfen")])
    client = _RecordingClient(_go_tern(["Drehen", "Prüfen"]))
    label_gold_sample(sample, client, "label_b", "GLM 5.2")
    assert len(client.calls) == 1
    messages, kwargs = client.calls[0]
    assert kwargs["temperature"] == 0.0
    assert kwargs["response_format"] == {"type": "json_object"}
    prompt = messages[0]["content"]
    assert messages[0]["role"] == "user"
    assert "Kurztext" in prompt
    assert json.dumps(["Drehen", "Prüfen"], ensure_ascii=False) in prompt


class _SequencedClient:
    """Stub LLM client: plays one canned response per complete() call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.responses.pop(0)


def test_label_gold_sample_chunks_at_fifty_values():
    """51 values become one 50-value and one 1-value complete() call."""
    values = [f"wert {index:03d}" for index in range(51)]
    sample = _sample([_entry(value) for value in values])
    client = _SequencedClient([_go_tern(values[:50]), _go_tern(values[50:])])
    labelled = label_gold_sample(sample, client, "label_a", "GLM 5.2")
    assert len(client.calls) == 2
    first_prompt = client.calls[0][0][0]["content"]
    second_prompt = client.calls[1][0][0]["content"]
    assert json.dumps(values[:50], ensure_ascii=False) in first_prompt
    assert json.dumps(values[50:], ensure_ascii=False) in second_prompt
    assert json.dumps(values, ensure_ascii=False) not in second_prompt
    assert [entry.label_a for entry in labelled.entries] == ["Ternarbeit"] * 51


def test_label_gold_sample_fifty_values_stay_one_call():
    """The chunk boundary itself: exactly 50 values still fit one call."""
    values = [f"wert {index:03d}" for index in range(50)]
    sample = _sample([_entry(value) for value in values])
    client = _SequencedClient([_go_tern(values)])
    label_gold_sample(sample, client, "label_a", "GLM 5.2")
    assert len(client.calls) == 1


def test_labeller_chunks_split_case_fold_duplicates():
    """Case-fold-duplicate values never share one chunk; order is kept."""
    chunks = value_grouping._labeller_chunks(["a", "A", "a"], 50)
    assert chunks == [["a"], ["A"], ["a"]]


def test_labeller_chunks_split_punctuation_fold_duplicates():
    """Values sharing a labeller key never share one chunk; order is kept."""
    chunks = value_grouping._labeller_chunks(["Lagern:", "Lagern", "Prüfen"], 50)
    assert chunks == [["Lagern:"], ["Lagern", "Prüfen"]]


def test_label_gold_sample_separates_case_fold_duplicates_into_chunks():
    """A case-fold duplicate closes its chunk early; later values continue."""
    values = [f"wert {index:03d}" for index in range(51)]
    values[10] = "WERT 005"
    sample = _sample([_entry(value) for value in values])
    client = _SequencedClient([_go_tern(values[:10]), _go_tern(values[10:])])
    labelled = label_gold_sample(sample, client, "label_a", "GLM 5.2")
    assert len(client.calls) == 2
    first_prompt = client.calls[0][0][0]["content"]
    second_prompt = client.calls[1][0][0]["content"]
    assert json.dumps(values[:10], ensure_ascii=False) in first_prompt
    assert json.dumps(values[10:], ensure_ascii=False) in second_prompt
    assert all(entry.label_a == "Ternarbeit" for entry in labelled.entries)


def test_label_gold_sample_fails_the_whole_pass_on_a_bad_chunk():
    """A contract-breaking chunk fails the pass; no partial labels leak."""
    values = [f"wert {index:03d}" for index in range(51)]
    sample = _sample([_entry(value) for value in values])
    client = _SequencedClient([_go_tern(values[:50]), "kein json"])
    with pytest.raises(ValueError, match="not valid JSON"):
        label_gold_sample(sample, client, "label_a", "GLM 5.2")
    assert len(client.calls) == 2


def test_label_gold_sample_resumes_and_keeps_existing_labels():
    """A second pass asks only for the still-open entries of its slot."""
    sample = _sample(
        [
            _entry("Drehen", label_a="spanen"),
            _entry("Prüfen"),
            _entry("Schweißen"),
        ]
    )
    client = _RecordingClient(_go_tern(["Prüfen", "Schweißen"]))
    labelled = label_gold_sample(sample, client, "label_a", "GLM 5.2")
    assert [entry.label_a for entry in labelled.entries] == [
        "spanen",
        "Ternarbeit",
        "Ternarbeit",
    ]
    values_json = json.dumps(["Prüfen", "Schweißen"], ensure_ascii=False)
    assert values_json in client.calls[0][0][0]["content"]


def test_label_gold_sample_without_open_entries_makes_no_call():
    """A slot without open entries copies the sample without any client call."""
    sample = _sample([_entry("Drehen", label_a="spanen", label_b="spanen")])
    labelled = label_gold_sample(sample, _ExplodingClient(), "label_a", "GLM 5.2")
    assert [entry.label_a for entry in labelled.entries] == ["spanen"]
    assert labelled.annotators == sample.annotators


def test_label_gold_sample_rejects_a_foreign_slot():
    """Only the two annotation slots exist; anything else fails early."""
    sample = _sample([_entry("Drehen")])
    with pytest.raises(ValueError, match="slot"):
        label_gold_sample(sample, _ExplodingClient(), "label", "GLM 5.2")


def test_label_gold_sample_rejects_a_blank_annotator_name():
    """Blank and non-string annotator names fail before any client call."""
    sample = _sample([_entry("Drehen")])
    for name in ("", "   ", None, 5):
        with pytest.raises(ValueError, match="annotator_name"):
            label_gold_sample(sample, _ExplodingClient(), "label_a", name)


def test_label_gold_sample_appends_the_annotator_once():
    """Both passes under the same model name record it exactly once."""
    draft = GoldSample(
        source="probe.csv",
        column="Kurztext",
        annotators=[],
        entries=[
            GoldSampleEntry(value="Drehen", label_a="spanen"),
            GoldSampleEntry(value="Prüfen"),
        ],
    )
    client = _RecordingClient(_go_tern(["Prüfen"]))
    pass_a = label_gold_sample(draft, client, "label_a", "GLM 5.2")
    assert pass_a.annotators == ["GLM 5.2"]
    client.response = _go_tern(["Drehen", "Prüfen"])
    pass_b = label_gold_sample(pass_a, client, "label_b", "GLM 5.2")
    assert pass_b.annotators == ["GLM 5.2"]
    assert [entry.label_b for entry in pass_b.entries] == ["Ternarbeit"] * 2


def test_label_gold_sample_never_mutates_the_input():
    """The input sample keeps its unlabelled entries and annotators."""
    sample = _sample([_entry("Drehen")])
    label_gold_sample(sample, _RecordingClient(_go_tern(["Drehen"])), "label_a", "GLM")
    assert sample.entries[0].label_a is None
    assert sample.annotators == ["Anja", "Ben"]


def test_label_gold_sample_tolerates_fences_around_the_payload():
    """Fenced responses and leading prose still parse to the same object."""
    fenced = "Ergebnis:\n```json\n" + _go_tern(["Drehen"]) + "\n```"
    sample = _sample([_entry("Drehen")])
    labelled = label_gold_sample(sample, _RecordingClient(fenced), "label_a", "GLM 5.2")
    assert labelled.entries[0].label_a == "Ternarbeit"


def test_label_gold_sample_rejects_missing_keys():
    """A response that skips a requested value fails, naming the value."""
    response = json.dumps({"Drehen": "spanen"})
    sample = _sample([_entry("Drehen"), _entry("Prüfen")])
    with pytest.raises(ValueError, match="missing: \\['Prüfen'\\]"):
        label_gold_sample(sample, _RecordingClient(response), "label_a", "GLM 5.2")


def test_label_gold_sample_rejects_extra_keys():
    """A response that invents unrequested values fails, naming the value."""
    response = json.dumps({"Drehen": "spanen", "Räumen": "spanen"})
    sample = _sample([_entry("Drehen")])
    with pytest.raises(ValueError, match="unexpected: \\['Räumen'\\]"):
        label_gold_sample(sample, _RecordingClient(response), "label_a", "GLM 5.2")


def test_label_gold_sample_caps_the_error_examples_at_ten():
    """Key-mismatch errors name at most ten examples per direction."""
    values = [f"wert {index:02d}" for index in range(12)]
    sample = _sample([_entry(value) for value in values])
    response = json.dumps({"wert 00": "x"})
    with pytest.raises(ValueError) as report:
        label_gold_sample(sample, _RecordingClient(response), "label_a", "GLM 5.2")
    message = str(report.value)
    assert "wert 03" in message
    assert "wert 10" in message
    assert "wert 11" not in message


def test_label_gold_sample_rejects_non_object_payload():
    """A valid JSON list instead of one object fails."""
    sample = _sample([_entry("Drehen")])
    with pytest.raises(ValueError, match="not one JSON object"):
        label_gold_sample(sample, _RecordingClient('["Drehen"]'), "label_a", "GLM 5.2")


def test_label_gold_sample_rejects_a_non_string_label():
    """Numeric labels are not group labels."""
    response = json.dumps({"Drehen": 3})
    sample = _sample([_entry("Drehen")])
    with pytest.raises(ValueError, match="non-string or blank label"):
        label_gold_sample(sample, _RecordingClient(response), "label_a", "GLM 5.2")


def test_label_gold_sample_rejects_a_blank_label():
    """Blank-after-strip is not a label."""
    response = json.dumps({"Drehen": "   "})
    sample = _sample([_entry("Drehen")])
    with pytest.raises(ValueError, match="non-string or blank label"):
        label_gold_sample(sample, _RecordingClient(response), "label_a", "GLM 5.2")


def test_label_gold_sample_rejects_garbage_with_a_bounded_excerpt():
    """Unparsable responses fail with the first ~200 characters as excerpt."""
    sample = _sample([_entry("Drehen")])
    response = "x" * 250
    with pytest.raises(ValueError) as report:
        label_gold_sample(sample, _RecordingClient(response), "label_a", "GLM 5.2")
    assert re.search(r"response: 'x{199,200}", str(report.value))
    assert "x" * 201 not in str(report.value)


def test_label_gold_sample_maps_back_case_drift_keys(caplog):
    """A response key differing only in case resolves to its requested value."""
    response = json.dumps({"Drehen": "spanen", "Masskontrolle": "prüfen"})
    sample = _sample([_entry("Drehen"), _entry("MASSKONTROLLE")])
    with caplog.at_level(logging.WARNING):
        labelled = label_gold_sample(
            sample, _RecordingClient(response), "label_a", "GLM 5.2"
        )
    assert [entry.label_a for entry in labelled.entries] == ["spanen", "prüfen"]
    assert "key drift accepted" in caplog.text
    assert (
        "'Masskontrolle' mapped back to requested value 'MASSKONTROLLE'" in caplog.text
    )


def test_label_gold_sample_maps_back_whitespace_drift_keys(caplog):
    """Stray spaces around a response key also resolve after folding."""
    response = json.dumps({"  Drehen  ": "spanen", "masskontrolle ": "prüfen"})
    sample = _sample([_entry("Drehen"), _entry("MASSKONTROLLE")])
    with caplog.at_level(logging.WARNING):
        labelled = label_gold_sample(
            sample, _RecordingClient(response), "label_a", "GLM 5.2"
        )
    assert [entry.label_a for entry in labelled.entries] == ["spanen", "prüfen"]
    assert caplog.text.count("key drift accepted") == 2


def test_parse_labeller_response_rejects_ambiguous_case_drift():
    """Case-fold-equal requested values leave a drifted key unresolvable."""
    response = json.dumps({"drehen": "spanen"})
    with pytest.raises(ValueError, match="missing"):
        value_grouping._parse_labeller_response(response, ["DREHEN", "Drehen"])


def test_parse_labeller_response_rejects_unresolved_extra_keys():
    """One resolvable drift does not rescue an unresolvable extra key."""
    response = json.dumps({"Masskontrolle": "prüfen", "Räumen": "spanen"})
    with pytest.raises(ValueError, match=r"unexpected: \['Masskontrolle', 'Räumen'\]"):
        value_grouping._parse_labeller_response(response, ["MASSKONTROLLE"])


def test_label_gold_sample_maps_back_trailing_punctuation_drift(caplog):
    """A response key dropping a trailing colon resolves to its value."""
    response = json.dumps({"Einlagern / Uhde Lg.Nr.": "einlagern"})
    sample = _sample([_entry("Einlagern / Uhde Lg.Nr.:")])
    with caplog.at_level(logging.WARNING):
        labelled = label_gold_sample(
            sample, _RecordingClient(response), "label_a", "GLM 5.2"
        )
    assert [entry.label_a for entry in labelled.entries] == ["einlagern"]
    assert (
        "'Einlagern / Uhde Lg.Nr.' mapped back to requested value"
        " 'Einlagern / Uhde Lg.Nr.:'" in caplog.text
    )


def test_parse_labeller_response_rejects_ambiguous_punctuation_drift():
    """Punctuation-equal requested values leave a drifted key unresolvable."""
    response = json.dumps({"Lagern": "einlagern"})
    with pytest.raises(ValueError, match="missing"):
        value_grouping._parse_labeller_response(response, ["Lagern:", "Lagern"])


# --- fill_agreed_labels ---


def test_fill_agreed_labels_fills_only_agreed_open_entries():
    """Agreed slot pairs inherit the original label_a string; others stay open."""
    sample = _sample(
        [
            _entry("Drehen", label_a="spanen", label_b="spanen"),
            _entry("Prüfen", label_a="prüfen", label_b="Prüfen ", label="prüfen"),
            _entry("Schweißen"),
        ]
    )
    filled = fill_agreed_labels(sample)
    assert [entry.label for entry in filled.entries] == [
        "spanen",
        "prüfen",
        None,
    ]


def test_fill_agreed_labels_uses_normalized_comparison():
    """Case and whitespace differences do not count as disagreement."""
    sample = _sample([_entry("Drehen", label_a="Spanen", label_b="  spanen  ")])
    filled = fill_agreed_labels(sample)
    assert filled.entries[0].label == "Spanen"


def test_fill_agreed_labels_never_overwrites_final_labels():
    """An explicit final label beats the slot agreement."""
    sample = _sample(
        [_entry("Drehen", label_a="spanen", label_b="spanen", label="Ternarbeit")]
    )
    filled = fill_agreed_labels(sample)
    assert filled.entries[0].label == "Ternarbeit"


def test_fill_agreed_labels_returns_a_copy():
    """The input sample and its annotators stay untouched."""
    sample = _sample([_entry("Drehen", label_a="spanen", label_b="spanen")])
    filled = fill_agreed_labels(sample)
    assert filled is not sample
    assert sample.entries[0].label is None
    assert filled.annotators == sample.annotators


# --- save_gold_sample ---


def test_save_gold_sample_round_trips_through_the_loader(tmp_path):
    """A saved file leads back to an equal sample and carries the marker."""
    sample = _sample(
        [
            _entry("FERTIG DREHEN", label_a="Ternarbeit", label_b="Ternarbeit"),
            _entry("Prüfen", label_a="prüfen", label_b="kontrolle", label=None),
            _entry("Zusammenstellen"),
        ]
    )
    sample.annotators.append("GLM 5.2")
    path = save_gold_sample(sample, tmp_path / "gold.yml")
    assert isinstance(path, Path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == (
        "# This file was developed with AI assistance."
    )
    assert load_gold_sample(path) == sample


def test_save_gold_sample_drops_a_prior_comment_header(tmp_path):
    """Saving replaces a decorative header with the marker line always."""
    path = tmp_path / "gold.yml"
    path.write_text(
        "# Draw: 300 distinct values, seed 42.\n"
        + yaml.safe_dump(
            {
                "source": "probe.csv",
                "column": "Kurztext",
                "annotators": [],
                "entries": [_ENTRY],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    sample = load_gold_sample(path)
    saved = save_gold_sample(sample, path)
    text = Path(saved).read_text(encoding="utf-8")
    assert text.splitlines()[0] == "# This file was developed with AI assistance."
    assert "Draw:" not in text
    assert load_gold_sample(saved) == sample


def test_save_gold_sample_accepts_a_string_path(tmp_path):
    """Passing the path as a string works and returns the same target."""
    sample = _sample([_entry("Drehen", label="spanen")])
    path = save_gold_sample(sample, str(tmp_path / "gold.yml"))
    assert path == tmp_path / "gold.yml"
    assert load_gold_sample(path) == sample


# --- labeller boundary (ADR 0014 Decision 10) ---


def test_value_grouping_module_does_not_import_the_copilot():
    """The labeller seam stays injectable; no copilot import in the module."""
    source = Path(value_grouping.__file__).read_text(encoding="utf-8")
    import_lines = "\n".join(
        line
        for line in source.splitlines()
        if line.lstrip().startswith(("import ", "from "))
    )
    assert "copilot" not in import_lines
