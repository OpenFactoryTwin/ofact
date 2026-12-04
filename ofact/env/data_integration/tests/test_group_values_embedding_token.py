# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""Tests for the parameterized GROUP_VALUES_EMBEDDING token wiring.

This file is a test module for the end-to-end token path (T-0063): mapper
parsing, both-form detection, per-column config build, the run-scoped model
cache and the xlsx analysis export. The real embedding model is never
loaded: ``_embed`` (the only network touchpoint) is overridden with
deterministic vectors, so the suite runs without the ``[embeddings]`` extra
and without any model download.
Usage: pytest ofact/env/data_integration/tests/test_group_values_embedding_token.py
"""

import numpy as np
import pandas as pd
import pytest

from ofact.env.data_integration.interim_results import (
    InterimResultWriter,
    InterimResultsConfig,
    InterimStage,
    STAGE_ORDER,
)
from ofact.env.data_integration.mapper_initialization import _parse_special_handling
from ofact.env.data_integration.preprocessing.data_entry_mapping import (
    DataEntryMapping,
    split_special_handling_entry,
)
from ofact.env.data_integration.preprocessing.preprocessing.preprocessing import (
    EventLogPreprocessing,
)
from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
    EmbeddingValueGrouper,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


def _special_handling_column(raw) -> pd.Series:
    """Build a one-cell `special_handling` column like the mapping sheet."""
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
_SWEEP_VECTORS = {"aa": [1.0, 0.0], "bb": [1.0, 0.75], "cc": [0.0, 1.0]}


def _stub_embeddings(monkeypatch) -> None:
    """Patch EmbeddingValueGrouper._embed with deterministic stub vectors."""

    def _stub_embed(self, values):
        return np.array([_SWEEP_VECTORS[v] for v in values], dtype=float)

    monkeypatch.setattr(EmbeddingValueGrouper, "_embed", _stub_embed)


def _writer(tmp_path) -> InterimResultWriter:
    return InterimResultWriter(
        InterimResultsConfig(enabled=True, base_path=tmp_path, file_format="xlsx")
    )


# ── Parsing: mapper_initialization._parse_special_handling ────────────────────


def test_parse_bare_token_still_passes():
    """The classic bare string form parses unchanged (backward compatible)."""
    parsed = _parse_special_handling(_special_handling_column('["ffill"]'))
    assert parsed == ["ffill"]


def test_parse_unset_cell_yields_empty_list():
    """An unset cell (None / NaN) yields the empty list."""
    for unset in (None, float("nan")):
        column = _special_handling_column(unset)
        assert _parse_special_handling(column) == []


def test_parse_parameterized_dict_form_is_accepted():
    """The single-key dict form keeps its token name and parameter mapping."""
    raw = '[{"GROUP_VALUES_EMBEDDING": {"similarity_threshold": 0.9}}]'
    parsed = _parse_special_handling(_special_handling_column(raw))
    assert parsed == [{"GROUP_VALUES_EMBEDDING": {"similarity_threshold": 0.9}}]
    name, parameters = split_special_handling_entry(parsed[0])
    assert name == "GROUP_VALUES_EMBEDDING"
    assert parameters == {"similarity_threshold": 0.9}


def test_parse_rejects_unknown_parameter_keys():
    """A parameter key outside EmbeddingValueGroupingConfig fails loudly."""
    raw = '[{"GROUP_VALUES_EMBEDDING": {"nonsense_key": 1}}]'
    with pytest.raises(ValueError, match="Unknown GROUP_VALUES_EMBEDDING parameters"):
        _parse_special_handling(_special_handling_column(raw))


def test_parse_rejects_unknown_token_in_dict_form():
    """A dict entry whose token is not registered fails loudly."""
    raw = '[{"NO_SUCH_TOKEN": {}}]'
    with pytest.raises(ValueError, match="Unknown special_handling token"):
        _parse_special_handling(_special_handling_column(raw))


def test_parse_rejects_token_without_parameters():
    """A dict entry with a token that takes no parameters fails loudly."""
    raw = '[{"ffill": {}}]'
    with pytest.raises(ValueError, match="takes no parameters"):
        _parse_special_handling(_special_handling_column(raw))


def test_parse_rejects_multi_key_dict_entry():
    """A dict entry with more than one key fails loudly."""
    raw = '[{"GROUP_VALUES_EMBEDDING": {}, "ffill": None}]'
    with pytest.raises(ValueError, match="Invalid special_handling entry"):
        _parse_special_handling(_special_handling_column(raw))


def test_parse_rejects_non_dict_parameter_body():
    """A dict entry whose parameter value is not a mapping fails loudly."""
    raw = '[{"GROUP_VALUES_EMBEDDING": 42}]'
    with pytest.raises(ValueError, match="must be a mapping"):
        _parse_special_handling(_special_handling_column(raw))


def test_parse_bare_unknown_string_still_passes():
    """Bare strings keep the legacy permissive behaviour (no registry check)."""
    parsed = _parse_special_handling(_special_handling_column('["does_not_exist"]'))
    assert parsed == ["does_not_exist"]


# ── Both-form detection: DataEntryMapping ─────────────────────────────────────


def test_is_value_grouping_embedding_detects_bare_token():
    """Bare-token mappers are still flagged."""
    assert _mapper(["GROUP_VALUES_EMBEDDING"], 1).is_value_grouping_embedding()


def test_is_value_grouping_embedding_detects_dict_token():
    """Parameterized mappers are flagged too."""
    flagged = _mapper([{"GROUP_VALUES_EMBEDDING": {"similarity_threshold": 0.9}}], 2)
    assert flagged.is_value_grouping_embedding()


def test_is_value_grouping_embedding_negative_cases():
    """Unflagged and other-token mappers (either form) are not detected."""
    assert not _mapper([], 3).is_value_grouping_embedding()
    assert not _mapper(["CLASSIFY_SUBTYPE"], 4).is_value_grouping_embedding()
    assert not _mapper([{"CLASSIFY_SUBTYPE": {}}], 5).is_value_grouping_embedding()


# ── Parameter access: DataEntryMapping.get_value_grouping_parameters ──────────


def test_get_value_grouping_parameters_bare_token_yields_empty():
    """Bare token (or absence) yields the empty parameter mapping."""
    assert _mapper(["GROUP_VALUES_EMBEDDING"], 6).get_value_grouping_parameters() == {}


def test_get_value_grouping_parameters_returns_parsed_parameters():
    """The parameter mapping of the dict form is returned as parsed."""
    mapper = _mapper(
        [{"GROUP_VALUES_EMBEDDING": {"similarity_threshold": 0.6, "min_share": 0.2}}],
        7,
    )
    assert mapper.get_value_grouping_parameters() == {
        "similarity_threshold": 0.6,
        "min_share": 0.2,
    }


def test_get_value_grouping_parameters_none_body_yields_empty():
    """A dict entry with a None body (no parameters) yields the empty mapping."""
    mapper = _mapper([{"GROUP_VALUES_EMBEDDING": None}], 8)
    assert mapper.is_value_grouping_embedding()
    assert mapper.get_value_grouping_parameters() == {}


# ── Per-column config build in preprocess() ───────────────────────────────────


def _dict_token(parameters: dict) -> list:
    return [{EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string: parameters}]


def test_preprocess_uses_per_column_threshold(monkeypatch):
    """A per-column threshold overrides the module default for that column."""
    _stub_embeddings(monkeypatch)
    low = _mapper(
        _dict_token({"similarity_threshold": 0.7, "fold_near_duplicates_first": False}),
        10,
    )
    high = _mapper(
        _dict_token(
            {"similarity_threshold": 0.85, "fold_near_duplicates_first": False}
        ),
        11,
    )
    low_column = low.get_new_column_name()
    high_column = high.get_new_column_name()
    frame = pd.DataFrame(
        {low_column: ["aa", "bb", "cc"], high_column: ["aa", "bb", "cc"]}
    )

    result = EventLogPreprocessing([low, high]).preprocess(frame, store=False)

    # cos(aa, bb) = 0.8: merges at 0.7, stays separate at 0.85.
    assert result[low_column].tolist() == ["aa", "aa", "cc"]
    assert result[high_column].tolist() == ["aa", "bb", "cc"]


def test_preprocess_bare_token_falls_back_to_module_defaults(monkeypatch):
    """A bare token groups with EmbeddingValueGroupingConfig defaults (0.75)."""
    _stub_embeddings(monkeypatch)
    mapper = _mapper(["GROUP_VALUES_EMBEDDING"], 12)
    column = mapper.get_new_column_name()
    frame = pd.DataFrame({column: ["aa", "bb", "cc"]})

    result = EventLogPreprocessing([mapper]).preprocess(frame, store=False)

    # Default 0.75: aa/bb merge (cos 0.8), cc stays separate (cos 0.6).
    assert result[column].tolist() == ["aa", "aa", "cc"]


def test_preprocess_partial_parameters_fall_back_to_defaults(monkeypatch):
    """Missing keys fall back to module defaults; given keys override."""
    _stub_embeddings(monkeypatch)
    mapper = _mapper(_dict_token({"fold_near_duplicates_first": False}), 13)
    column = mapper.get_new_column_name()
    frame = pd.DataFrame({column: ["aa", "bb", "cc"]})

    result = EventLogPreprocessing([mapper]).preprocess(frame, store=False)

    # similarity_threshold defaults to 0.75, so aa/bb merge to "aa".
    assert result[column].tolist() == ["aa", "aa", "cc"]


# ── Run-scoped model cache ────────────────────────────────────────────────────


def test_model_cache_reuses_grouper_per_model_name(monkeypatch):
    """Mappers [m1, m2, m1] build exactly two groupers within one run."""
    _stub_embeddings(monkeypatch)
    created = []

    class _TrackingGrouper(EmbeddingValueGrouper):
        def __init__(self, config=None):
            super().__init__(config)
            created.append(self)

    monkeypatch.setattr(
        "ofact.env.data_integration.preprocessing.preprocessing.value_grouping"
        ".EmbeddingValueGrouper",
        _TrackingGrouper,
    )

    parameters = {"fold_near_duplicates_first": False}
    first = _mapper(_dict_token({"model_name": "m1", **parameters}), 20)
    second = _mapper(_dict_token({"model_name": "m2", **parameters}), 21)
    third = _mapper(_dict_token({"model_name": "m1", **parameters}), 22)
    frame = pd.DataFrame(
        {
            first.get_new_column_name(): ["aa", "bb"],
            second.get_new_column_name(): ["aa", "cc"],
            third.get_new_column_name(): ["bb", "cc"],
        }
    )

    EventLogPreprocessing([first, second, third]).preprocess(frame, store=False)

    assert len(created) == 2
    assert created[0] is not created[1]
    assert {grouper.config.model_name for grouper in created} == {"m1", "m2"}


# ── Export: export_grouping_analysis ─────────────────────────────────────────


def test_export_writes_workbook_with_both_sheets(tmp_path, monkeypatch):
    """The export writes frequency and sweep sheets into one workbook."""
    _stub_embeddings(monkeypatch)
    mapper = _mapper(_dict_token({"fold_near_duplicates_first": False}), 30)
    column = mapper.get_new_column_name()
    frame = pd.DataFrame({column: ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3})

    path = EventLogPreprocessing([mapper]).export_grouping_analysis(
        frame, _writer(tmp_path), thresholds=(0.85,)
    )

    assert path is not None
    assert path.name == "06_grouping_analysis.xlsx"
    workbook = pd.read_excel(path, sheet_name=None)
    assert set(workbook) == {f"{column}__frequency", f"{column}__sweep"}


def test_export_frequency_sheet_reports_counts_and_shares(tmp_path, monkeypatch):
    """The frequency sheet lists values by count with their share."""
    _stub_embeddings(monkeypatch)
    mapper = _mapper(_dict_token({"fold_near_duplicates_first": False}), 31)
    sheet = f"{mapper.get_new_column_name()}__frequency"
    frame = pd.DataFrame(
        {mapper.get_new_column_name(): ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3}
    )

    path = EventLogPreprocessing([mapper]).export_grouping_analysis(
        frame, _writer(tmp_path), thresholds=(0.85,)
    )

    frequency = pd.read_excel(path, sheet_name=sheet)
    assert list(frequency.columns) == ["value", "count", "share"]
    assert frequency["value"].tolist() == ["aa", "bb", "cc"]
    assert frequency["count"].tolist() == [4, 3, 3]
    assert frequency["share"].tolist() == pytest.approx([0.4, 0.3, 0.3])


def test_export_sweep_sheet_reports_metrics_per_threshold(tmp_path, monkeypatch):
    """The sweep sheet lists the grouping metrics for each threshold."""
    _stub_embeddings(monkeypatch)
    mapper = _mapper(_dict_token({"fold_near_duplicates_first": False}), 32)
    sheet = f"{mapper.get_new_column_name()}__sweep"
    frame = pd.DataFrame(
        {mapper.get_new_column_name(): ["aa"] * 4 + ["bb"] * 3 + ["cc"] * 3}
    )

    path = EventLogPreprocessing([mapper]).export_grouping_analysis(
        frame, _writer(tmp_path), thresholds=(0.85, 0.7)
    )

    sweep = pd.read_excel(path, sheet_name=sheet)
    assert list(sweep.columns) == [
        "similarity_threshold",
        "group_count",
        "coverage",
        "largest_group_share",
        "other_share",
    ]
    assert sweep["similarity_threshold"].tolist() == [0.85, 0.7]
    assert sweep["group_count"].tolist() == [3, 2]
    assert sweep["largest_group_share"].tolist() == pytest.approx([0.4, 0.7])
    assert sweep["coverage"].tolist() == pytest.approx([1.0, 1.0])
    assert sweep["other_share"].tolist() == pytest.approx([0.0, 0.0])


def test_export_disabled_writer_returns_none(tmp_path, monkeypatch):
    """A disabled writer yields None without computing analysis tables."""
    _stub_embeddings(monkeypatch)
    mapper = _mapper(_dict_token({"fold_near_duplicates_first": False}), 33)
    column = mapper.get_new_column_name()
    frame = pd.DataFrame({column: ["aa", "bb"]})
    disabled = InterimResultWriter(InterimResultsConfig(enabled=False))

    assert (
        EventLogPreprocessing([mapper]).export_grouping_analysis(frame, disabled)
        is None
    )


def test_export_without_flagged_columns_returns_none(tmp_path):
    """Without a flagged mapper the export has nothing to write."""
    unflagged = EventLogPreprocessing([_mapper([], 34)])
    frame = pd.DataFrame({"Process'_PROCESS_34": ["aa", "bb"]})

    assert unflagged.export_grouping_analysis(frame, _writer(tmp_path)) is None


# ── preprocess() never invokes the analysis helpers ───────────────────────────


def _raise_if_called(*args, **kwargs):
    raise AssertionError("analysis helpers must not be called by preprocess()")


def test_preprocess_never_invokes_analysis_helpers(monkeypatch):
    """Grouping in preprocess() must not call the analysis helpers."""
    _stub_embeddings(monkeypatch)
    helper_module = (
        "ofact.env.data_integration.preprocessing.preprocessing.value_grouping"
    )
    monkeypatch.setattr(f"{helper_module}.frequency_report", _raise_if_called)
    monkeypatch.setattr(f"{helper_module}.sweep_thresholds", _raise_if_called)

    mapper = _mapper(["GROUP_VALUES_EMBEDDING"], 40)
    column = mapper.get_new_column_name()
    frame = pd.DataFrame({column: ["aa", "bb", "aa"]})

    result = EventLogPreprocessing([mapper]).preprocess(frame, store=False)

    # Grouping itself still works (default 0.75 merges aa/bb to "aa").
    assert result[column].tolist() == ["aa", "aa", "aa"]


# ── InterimStage: enum member wiring ──────────────────────────────────────────


def test_grouping_analysis_stage_registered_after_aggregation():
    """GROUPING_ANALYSIS is the last stage, right after AGGREGATION."""
    assert InterimStage.GROUPING_ANALYSIS.value == "06_grouping_analysis"
    assert STAGE_ORDER[-1] is InterimStage.GROUPING_ANALYSIS
    assert STAGE_ORDER.index(InterimStage.GROUPING_ANALYSIS) == (
        STAGE_ORDER.index(InterimStage.AGGREGATION) + 1
    )
