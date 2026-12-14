# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is a pure helper test module for the value grouping analysis.

It exercises the review helpers of the ADR 0014 review loop in
``data_driven_model_generation/callbacks/column_callbacks.py`` — the read-only grouping
analysis plus the gold-sample probe actions of the analysis modal (every LLM
pass stubbed at the client seam, never a real client). Importing the module
also registers all callbacks, so collection doubles as an app-import
smoke test.

Usage example:
    pytest ofact_ui/tests/modules/data_driven_model_generation -q
"""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
import dash
from dash.exceptions import PreventUpdate

from ofact.env.data_integration.config import PIPELINE_CONFIG_PATH
from ofact.env.data_integration.preprocessing.preprocessing.value_grouping import (
    GoldSample,
    GoldSampleEntry,
    load_gold_sample,
    save_gold_sample,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
)
from ofact_ui.modules.data_driven_model_generation.callbacks import column_callbacks
from ofact_ui.modules.data_driven_model_generation.callbacks.column_callbacks import (
    _gold_current_gold_sample,
    _gold_remember_gold_sample,
    _grouping_cache_key,
    _grouping_values_cache_put,
    _GOLD_SAMPLE_CACHE,
    _GOLD_SAMPLE_CACHE_MAX,
    _ident_key,
    apply_agreed_gold_labels,
    apply_final_labels,
    detect_grouping_token,
    derive_categories_from_data,
    frequency_table_records,
    gold_table_records,
    gold_stats_line,
    group_table_records,
    load_gold_section,
    open_grouping_analysis,
    resolve_categories_artifact_path,
    resolve_gold_sample_path,
    run_gold_pass_a,
    run_gold_pass_b,
    save_gold_section,
    watch_col_surface,
    watch_gold_surface,
)
from ofact_ui.modules.data_driven_model_generation.ui.panels.col_mapping_panel import (
    col_mapping_panel,
)

_EMBEDDING = EventLogSpecialHandling.GROUP_VALUES_EMBEDDING.string
_DIFFLIB = EventLogSpecialHandling.GROUP_VALUES.string

# ── _ident_key ────────────────────────────────────────────────────────────────


def test_ident_key_normalizes_int_float_and_str():
    """2, "3" and 4.0 all normalize to int identifications."""
    assert _ident_key(2) == 2
    assert _ident_key("3") == 3
    assert _ident_key(4.0) == 4


def test_ident_key_rejects_missing_and_garbage():
    """None, "", "nan" and non-numeric strings yield None."""
    assert _ident_key(None) is None
    assert _ident_key("") is None
    assert _ident_key("nan") is None
    assert _ident_key("abc") is None


# ── detect_grouping_token ─────────────────────────────────────────────────────


def test_detect_grouping_token_difflib_bare():
    """A bare GROUP_VALUES list entry carries the difflib token."""
    assert detect_grouping_token([_DIFFLIB]) == _DIFFLIB


def test_detect_grouping_token_embedding_bare():
    """A bare GROUP_VALUES_EMBEDDING list entry carries the embedding token."""
    assert detect_grouping_token([_EMBEDDING]) == _EMBEDDING


def test_detect_grouping_token_parameterized_dict_entry():
    """A single-key mapping entry yields the token name for parameterized use."""
    assert (
        detect_grouping_token(["ffill", {_EMBEDDING: {"similarity_threshold": 0.8}}])
        == _EMBEDDING
    )


def test_detect_grouping_token_embedding_wins_over_difflib():
    """With both tokens present, the embedding token wins, mirroring the pipeline."""
    assert detect_grouping_token([_DIFFLIB, {_EMBEDDING: {}}]) == _EMBEDDING


def test_detect_grouping_token_without_grouping_entries():
    """Entries without a grouping token, and empty lists, carry no token."""
    assert detect_grouping_token(["ffill", "dropna"]) is None
    assert detect_grouping_token([]) is None


def test_detect_grouping_token_non_list_carries_no_token():
    """Non-list cells (str, None) carry no token, like the pipeline's detection."""
    assert detect_grouping_token(f"{_DIFFLIB}, ffill") is None
    assert detect_grouping_token(None) is None


# ── frequency_table_records ────────────────────────────────────────────────────


def test_frequency_table_records_preserves_order_and_formats_share():
    """Records keep frequency_report order; shares render as percentages."""
    report = [("b", 3, 0.75), ("a", 1, 0.25)]
    assert frequency_table_records(report) == [
        {"value": "b", "count": 3, "share": "75.00%"},
        {"value": "a", "count": 1, "share": "25.00%"},
    ]


def test_frequency_table_records_empty_report():
    """An empty report yields no records."""
    assert frequency_table_records([]) == []


# ── group_table_records ──────────────────────────────────────────────────────


def test_group_table_records_builds_rows_and_formats_share():
    """Each group becomes one record with joined members and percent share."""
    groups = [
        {
            "canonical": "Drehen",
            "count": 7,
            "share": 0.7,
            "members": [["Drehen", 4], ["Drehen Rohr", 3]],
        },
        {
            "canonical": "Sonstiges",
            "count": 3,
            "share": 0.3,
            "members": [["Sägen", 2], ["Fräsen", 1]],
        },
    ]
    assert group_table_records(groups) == [
        {
            "group": "Drehen",
            "count": 7,
            "share": "70.00%",
            "values": "Drehen (4); Drehen Rohr (3)",
        },
        {
            "group": "Sonstiges",
            "count": 3,
            "share": "30.00%",
            "values": "Sägen (2); Fräsen (1)",
        },
    ]


def test_group_table_records_preserves_report_order():
    """Records keep the reported order (largest first, bucket last)."""
    groups = [
        {"canonical": "b", "count": 3, "share": 0.6, "members": [["b", 3]]},
        {"canonical": "a", "count": 2, "share": 0.4, "members": [["a", 2]]},
    ]
    assert [row["group"] for row in group_table_records(groups)] == ["b", "a"]


def test_group_table_records_empty_or_missing_groups():
    """None (missing threshold) and an empty list both yield no records."""
    assert group_table_records(None) == []
    assert group_table_records([]) == []


# ── groups cache ──────────────────────────────────────────────────────────────


_RUN_CONTEXT = {
    "identification": 3,
    "external": "Kurztext",
    "filepath": "configs/run.yml",
    "project_path": "projects/tk_uhde",
}


def test_grouping_cache_key_normalizes_run_context():
    """The key is built from identification, column, filepath and project."""
    assert _grouping_cache_key(_RUN_CONTEXT) == (
        3,
        "Kurztext",
        "configs/run.yml",
        "projects/tk_uhde",
    )


def test_grouping_cache_key_requires_identification():
    """Without a normalizable identification there is no cache key."""
    assert _grouping_cache_key({**_RUN_CONTEXT, "identification": None}) is None
    assert _grouping_cache_key(None) is None


# ── open_grouping_analysis ────────────────────────────────────────────────────


def test_open_grouping_analysis_raises_without_row_context():
    """Without a gated row context the opener stays silent (PreventUpdate).

    ``update_handling`` writes the store only for a saved row carrying a
    GROUP_VALUES* token (``identification``, ``external``, ``ts``), so the
    unarmed cases are the absent and the empty store; any dict with an
    identification is an armed context by contract.
    """
    with pytest.raises(PreventUpdate):
        open_grouping_analysis(None, None, None)
    with pytest.raises(PreventUpdate):
        open_grouping_analysis({}, None, None)


def test_open_grouping_analysis_opens_modal_and_arms_run_context():
    """The opener opens the modal with a loading hint and arms the run store."""
    (
        style,
        title,
        message,
        records,
        method_msg,
        groups_style,
        group_rows,
        eval_style,
        apply_msg,
        yml_snippet,
        run_context,
    ) = open_grouping_analysis(
        {"identification": 3, "external": "Kurztext", "ts": 2},
        "configs/run.yml",
        "projects/tk_uhde",
    )
    assert style == {"display": "block"}
    assert title == "Value grouping — Kurztext"
    assert "Loading the column values" in str(message)
    assert (records, method_msg, group_rows) == ([], "", [])
    assert (groups_style, eval_style) == ({"display": "none"}, {"display": "none"})
    assert (apply_msg, yml_snippet) == ("", "")
    assert run_context["identification"] == 3
    assert run_context["external"] == "Kurztext"
    assert run_context["filepath"] == "configs/run.yml"
    assert run_context["project_path"] == "projects/tk_uhde"
    assert run_context["n_clicks"] == 2


# ── Gold sample probe: fixtures and stub helpers ───────────────────────────────


def _entry(value, label_a=None, label_b=None, label=None):
    """One gold-sample entry with explicit labels (None = unlabelled)."""
    return GoldSampleEntry(value=value, label_a=label_a, label_b=label_b, label=label)


def _sample(*entries, annotators=()):
    """A gold sample with the given entries, drawn from the snapshot."""
    return GoldSample(
        source="snapshot.csv",
        column="Kurztext",
        annotators=list(annotators),
        entries=list(entries),
    )


def _draft_sample(*values):
    """A fully unlabelled draft sample with one entry per value."""
    return _sample(*(_entry(value) for value in values))


class _StubLabeller:
    """Stub labeller: answers the prompt by a per-value label rule.

    Parses the requested values out of the labeller prompt (the ``Werte:``
    line) and answers each with the rule's label, so the strict response
    contract of the real parser holds; ``complete_calls`` counts the LLM
    calls made through the stub.
    """

    def __init__(self, label_for):
        self.label_for = label_for
        self.complete_calls = 0

    def complete(self, messages, **kwargs):
        self.complete_calls += 1
        prompt = messages[0]["content"]
        values = json.loads(prompt.rsplit("Werte:\n", 1)[1])
        return json.dumps(
            {value: self.label_for(value) for value in values},
            ensure_ascii=False,
        )


class _ExplodingLabeller:
    """Stub labeller: any complete() call fails the test (no call expected)."""

    def complete(self, messages, **kwargs):
        raise AssertionError("llm client must not be called")


def _walk_components(node):
    """Yield every Dash component of a rendered layout tree, depth-first."""
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk_components(item)
        return
    if isinstance(node, dict):
        yield from _walk_components(node.get("children"))
        return
    if hasattr(node, "to_plotly_json"):
        yield node
        yield from _walk_components(getattr(node, "children", None))


@pytest.fixture(autouse=True)
def _isolate_gold_sample_cache():
    """Keep the module-level gold-sample cache out of neighbouring tests."""
    _GOLD_SAMPLE_CACHE.clear()
    yield
    _GOLD_SAMPLE_CACHE.clear()


@pytest.fixture
def armed_run(tmp_path):
    """Armed run context (mg-store-grouping-run data) rooted in tmp_path."""
    return {
        "identification": 3,
        "external": "Kurztext",
        "filepath": str(tmp_path / "initial.yml"),
        "project_path": "projects/tk_uhde",
        "granularity": "coarse",
    }


@pytest.fixture
def gold_env(armed_run, tmp_path):
    """Draft sample on disk plus the armed run context for it."""
    sample_path = tmp_path / "gold_sample" / "gold_sample_kurztext__coarse.yml"
    sample_path.parent.mkdir()
    save_gold_sample(_draft_sample("Drehen", "Fräsen"), sample_path)
    return armed_run, sample_path


# ── resolve_gold_sample_path ───────────────────────────────────────────────────


def test_resolve_gold_sample_path_places_sample_next_to_mapping_yml(tmp_path):
    """The sample lands in the gold_sample folder next to the mapping yml."""
    path = resolve_gold_sample_path(str(tmp_path / "initial.yml"), "KurzText")
    assert path == tmp_path / "gold_sample" / "gold_sample_kurztext__coarse.yml"


def test_resolve_gold_sample_path_falls_back_to_pipeline_config():
    """An empty mapping path mirrors the analysis fallback to the pipeline yml."""
    path = resolve_gold_sample_path(None, "Kurztext")
    expected = (Path(PIPELINE_CONFIG_PATH or ".")).parent / "gold_sample"
    assert path == expected / "gold_sample_kurztext__coarse.yml"


# ── gold_table_records ──────────────────────────────────────────────────────────


def test_gold_table_records_lists_every_entry_with_blank_null_labels():
    """All entries stay listed; None labels render as empty strings."""
    sample = _sample(
        _entry("Drehen", label="Fertigung"), _entry("Fräsen", label_a="Spanen")
    )
    assert gold_table_records(sample) == [
        {"value": "Drehen", "label_a": "", "label_b": "", "label": "Fertigung"},
        {"value": "Fräsen", "label_a": "Spanen", "label_b": "", "label": ""},
    ]


# ── apply_final_labels ──────────────────────────────────────────────────────────


def test_apply_final_labels_fills_open_entries_from_table_rows():
    """Non-blank inputs fill exactly the still-open entries; input untouched."""
    sample = _draft_sample("Drehen", "Fräsen")
    filled = apply_final_labels(
        sample,
        [{"value": "Drehen", "label_a": "", "label_b": "", "label": " Urformen "}],
    )
    assert [entry.label for entry in filled.entries] == ["Urformen", None]
    assert [entry.label for entry in sample.entries] == [None, None]


def test_apply_final_labels_overwrites_existing_final_labels():
    """The table input is authoritative and may correct existing labels."""
    sample = _sample(_entry("Drehen", label="Fertigung"), _entry("Fräsen"))
    filled = apply_final_labels(
        sample,
        [
            {"value": "Drehen", "label": "Urformen"},
            {"value": "Fräsen", "label": "Spanen"},
        ],
    )
    assert [entry.label for entry in filled.entries] == ["Urformen", "Spanen"]


def test_apply_final_labels_blank_input_clears_existing_final_label():
    """A cleared table input re-opens the entry by removing its label."""
    sample = _sample(_entry("Drehen", label="Fertigung"), _entry("Fräsen"))
    filled = apply_final_labels(
        sample,
        [
            {"value": "Drehen", "label": "   "},
            {"value": "Fräsen", "label": "Spanen"},
        ],
    )
    assert [entry.label for entry in filled.entries] == [None, "Spanen"]


def test_apply_final_labels_ignores_unknown_values():
    """Rows with unknown values (stale table state) change nothing."""
    sample = _draft_sample("Drehen", "Fräsen")
    filled = apply_final_labels(
        sample,
        [{"value": "GEZ", "label": "Bosseln"}, None],
    )
    assert [entry.label for entry in filled.entries] == [None, None]


# ── gold_stats_line ─────────────────────────────────────────────────────────────


def test_gold_stats_line_reports_counts_shares_and_auto_fill_state():
    """The line names entries, both agreement shares and the fill state."""
    sample = _sample(
        _entry("Drehen", label_a="Fertigung", label_b="Fertigung", label="Fertigung"),
        _entry("Fräsen", label_a="Fertigung", label_b="Spanen"),
        _entry("Sägen"),
    )
    assert gold_stats_line(sample) == (
        "3 entries · 2 doubly-labelled · label agreement 50.0% ·"
        " partition agreement 0.0% · 1 final-labelled (1 auto-filled, 2 open)"
    )


def test_gold_stats_line_counts_manual_final_labels_not_auto_filled():
    """A manually adjudicated label is final-labelled but never auto-filled."""
    sample = _sample(
        _entry("Drehen", label_a="Fertigung", label_b="Fertigung", label="Urformen"),
        _entry("Fräsen", label="Spanen"),
    )
    assert gold_stats_line(sample) == (
        "2 entries · 1 doubly-labelled · label agreement 100.0% ·"
        " partition agreement 0.0% · 2 final-labelled (0 auto-filled, 0 open)"
    )


# ── gold sample cache (LRU, bounded like the groups cache) ───────────────────────


def test_gold_sample_cache_roundtrip_prefers_cached_sample_over_disk(gold_env):
    """A remembered sample wins over the disk state until saved."""
    run_context, sample_path = gold_env
    labelled = _sample(
        _entry("Drehen", label_a="Fertigung"), annotators=["LLM (Pass A)"]
    )
    _gold_remember_gold_sample(run_context, labelled)
    assert _gold_current_gold_sample(run_context, sample_path) is labelled
    assert load_gold_sample(sample_path).entries[0].label_a is None


def test_gold_sample_cache_evicts_least_recently_used_run(gold_env):
    """A reading refreshes its run; the next overflow evicts the LRU neighbour."""
    run_context, sample_path = gold_env
    labelled = _sample(_entry("Drehen", label_a="Fertigung"))
    _gold_remember_gold_sample(run_context, labelled)
    for identification in range(4, 3 + _GOLD_SAMPLE_CACHE_MAX):
        _gold_remember_gold_sample(
            {**run_context, "identification": identification},
            _sample(_entry(f"run-{identification}")),
        )
    assert _gold_current_gold_sample(run_context, sample_path) is labelled
    _gold_remember_gold_sample(
        {**run_context, "identification": 3 + _GOLD_SAMPLE_CACHE_MAX},
        _sample(_entry("newest")),
    )
    assert _gold_current_gold_sample(run_context, sample_path) is labelled
    fresh = _gold_current_gold_sample({**run_context, "identification": 4}, sample_path)
    assert fresh.entries[0].value == "Drehen"


def test_gold_sample_cache_ignores_unarmed_run_contexts(gold_env):
    """Without an identification nothing is cached; reads fall back to disk."""
    _, sample_path = gold_env
    _gold_remember_gold_sample(None, _sample(_entry("Drehen")))
    _gold_remember_gold_sample({"external": "Kurztext"}, _sample(_entry("GEZ")))
    assert not _GOLD_SAMPLE_CACHE
    assert _gold_current_gold_sample(None, sample_path).entries[0].value == ("Drehen")


# ── gold pass callbacks (stubbed at the client seam) ────────────────────────────


def test_run_gold_pass_a_labels_open_entries_in_slot_a(gold_env, monkeypatch):
    """One pass labels every open entry in one LLM call; nothing is saved."""
    run_context, sample_path = gold_env
    stub = _StubLabeller(lambda value: "Fertigung")
    monkeypatch.setattr(column_callbacks, "_gold_labeller_client", lambda: stub)
    message, stats, rows = run_gold_pass_a(1, run_context, "", None)
    assert "Pass LLM (Pass A) labelled 2 of 2 entries" in str(message)
    assert stats == (
        "2 entries · 0 doubly-labelled · label agreement 0.0% ·"
        " partition agreement 0.0% · 0 final-labelled (0 auto-filled, 2 open)"
    )
    assert rows == [
        {"value": "Drehen", "label_a": "Fertigung", "label_b": "", "label": ""},
        {"value": "Fräsen", "label_a": "Fertigung", "label_b": "", "label": ""},
    ]
    assert stub.complete_calls == 1
    assert load_gold_sample(sample_path).entries[0].label_a is None


def test_run_gold_passes_stay_idle_without_click_or_run_context(monkeypatch):
    """No click or no armed run leaves both pass callbacks silent."""
    monkeypatch.setattr(
        column_callbacks, "_gold_labeller_client", lambda: _ExplodingLabeller()
    )
    with pytest.raises(PreventUpdate):
        run_gold_pass_a(0, {"identification": 3, "external": "Kurztext"}, "", None)
    with pytest.raises(PreventUpdate):
        run_gold_pass_b(1, None, "", None)


def test_table_watchdogs_stay_idle_on_a_value_less_fire():
    """A renderer page-mount fires the watchdogs with the ``None`` default.

    Only a real client-side cell edit (a numeric ``data_timestamp``) marks
    the surface dirty.
    """
    with pytest.raises(PreventUpdate):
        watch_col_surface(None, {})
    with pytest.raises(PreventUpdate):
        watch_gold_surface(None, {})
    assert watch_col_surface(1712938473.0, {}) == {"mg-btn-save-col": True}
    assert watch_gold_surface(1712938473.0, {}) == {"mg-btn-gold-save": True}


def test_run_gold_pass_without_sample_file_shows_hint(armed_run, monkeypatch):
    """A missing sample file renders the expected-path hint, no crash."""
    monkeypatch.setattr(
        column_callbacks, "_gold_labeller_client", lambda: _ExplodingLabeller()
    )
    message, stats, rows = run_gold_pass_a(1, armed_run, "", None)
    assert "gold_sample_kurztext__coarse.yml" in str(message)
    assert "No gold sample for this column yet" in str(message)
    assert (stats, rows) == ("", [])


def test_run_gold_pass_without_api_key_keeps_section_rendered(gold_env, monkeypatch):
    """A None client disables the pass but keeps sample and table rendered."""
    run_context, _ = gold_env
    monkeypatch.setattr(column_callbacks, "_gold_labeller_client", lambda: None)
    message, stats, rows = run_gold_pass_a(1, run_context, "", None)
    assert "No api key configured" in str(message)
    assert "2 open" in stats
    assert len(rows) == 2


def test_run_gold_pass_reports_labeller_contract_errors(gold_env, monkeypatch):
    """A contract-violating labeller response renders the error, no crash."""
    run_context, _ = gold_env
    stub = _StubLabeller(lambda value: 5)
    monkeypatch.setattr(column_callbacks, "_gold_labeller_client", lambda: stub)
    message, stats, rows = run_gold_pass_a(1, run_context, "", None)
    assert "non-string or blank label" in str(message)
    assert (stats, rows) == ("", [])


def test_run_gold_pass_resumes_full_slots_without_labelling_again(
    gold_env, monkeypatch
):
    """A rerun on a full slot makes no second LLM call (resume semantics)."""
    run_context, _ = gold_env
    stub = _StubLabeller(lambda value: "Fertigung")
    monkeypatch.setattr(column_callbacks, "_gold_labeller_client", lambda: stub)
    run_gold_pass_a(1, run_context, "", None)
    message, _, _ = run_gold_pass_a(1, run_context, "", None)
    assert "Pass LLM (Pass A) labelled 2 of 2 entries" in str(message)
    assert stub.complete_calls == 1


# ── apply_agreed_gold_labels ────────────────────────────────────────────────────


def test_apply_agreed_gold_labels_prefills_agreeing_pairs(gold_env, monkeypatch):
    """Both passes run, agree on one pair: fill pre-fills it, the rest stays open."""
    run_context, _ = gold_env
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(lambda value: "Fertigung"),
    )
    run_gold_pass_a(1, run_context, "", None)
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(
            lambda value: "Fertigung" if value == "Drehen" else "Spanen"
        ),
    )
    run_gold_pass_b(1, run_context, "", None)
    message, stats, rows = apply_agreed_gold_labels(1, run_context)
    assert "Pre-filled 1 agreed final label(s)." in str(message)
    assert stats == (
        "2 entries · 2 doubly-labelled · label agreement 50.0% ·"
        " partition agreement 0.0% · 1 final-labelled (1 auto-filled, 1 open)"
    )
    assert rows == [
        {
            "value": "Drehen",
            "label_a": "Fertigung",
            "label_b": "Fertigung",
            "label": "Fertigung",
        },
        {"value": "Fräsen", "label_a": "Fertigung", "label_b": "Spanen", "label": ""},
    ]


def test_apply_agreed_gold_labels_without_agreement_advises_adjudication(
    gold_env, monkeypatch
):
    """Fully disagreeing passes leave every entry open with the hint."""
    run_context, _ = gold_env
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(lambda value: "Fertigung"),
    )
    run_gold_pass_a(1, run_context, "", None)
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(lambda value: "Spanen"),
    )
    run_gold_pass_b(1, run_context, "", None)
    message, _, rows = apply_agreed_gold_labels(1, run_context)
    assert "No agreeing unlabelled pairs" in str(message)
    assert [row["value"] for row in rows] == ["Drehen", "Fräsen"]
    assert all(not row["label"] for row in rows)


def test_apply_agreed_gold_labels_without_sample_file_shows_hint(
    armed_run, monkeypatch
):
    """A missing sample file renders the same hint as the passes."""
    monkeypatch.setattr(
        column_callbacks, "_gold_labeller_client", lambda: _ExplodingLabeller()
    )
    message, stats, rows = apply_agreed_gold_labels(1, armed_run)
    assert "gold_sample_kurztext__coarse.yml" in str(message)
    assert (stats, rows) == ("", [])


# ── save_gold_section ───────────────────────────────────────────────────────────


def test_save_gold_section_persists_adjudication_only_to_sample_yml(
    gold_env, monkeypatch
):
    """Save merges the table's final labels, writes the sample yml and nothing else."""
    run_context, sample_path = gold_env
    mapping_yml = Path(run_context["filepath"])
    mapping_yml.write_text("sentinel: mapping stays read-only\n", encoding="utf-8")
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(lambda value: "Fertigung"),
    )
    run_gold_pass_a(1, run_context, "", None)
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(
            lambda value: "Fertigung" if value == "Drehen" else "Spanen"
        ),
    )
    run_gold_pass_b(1, run_context, "", None)
    apply_agreed_gold_labels(1, run_context)
    rows = [
        {
            "value": "Drehen",
            "label_a": "Fertigung",
            "label_b": "Fertigung",
            "label": "Fertigung",
        },
        {
            "value": "Fräsen",
            "label_a": "Fertigung",
            "label_b": "Spanen",
            "label": "Urformen",
        },
    ]
    message, stats, table_rows, dirty_out, request_out = save_gold_section(
        1, None, run_context, rows, {"mg-btn-gold-save": True}
    )
    assert "Gold sample saved to" in str(message)
    assert "1 newly adjudicated, 2 final-labelled, 0 remain open" in str(message)
    assert "2 final-labelled (1 auto-filled, 0 open)" in stats
    assert [row["value"] for row in table_rows] == ["Drehen", "Fräsen"]
    assert table_rows[0]["label"] == "Fertigung"
    assert table_rows[1]["label"] == "Urformen"
    # ADR 0049: the successful save leaves the gold surface clean and
    # acknowledges the (here absent) popup request
    assert dirty_out == {}
    assert request_out is None
    saved = load_gold_sample(sample_path)
    assert [(entry.value, entry.label) for entry in saved.entries] == [
        ("Drehen", "Fertigung"),
        ("Fräsen", "Urformen"),
    ]
    assert saved.annotators == ["LLM (Pass A)", "LLM (Pass B)"]
    assert mapping_yml.read_text(encoding="utf-8") == (
        "sentinel: mapping stays read-only\n"
    )


def test_save_gold_section_stays_idle_without_run_context_or_foreign_request(
    monkeypatch,
):
    """No armed run or a popup request for another surface leaves the save silent."""
    monkeypatch.setattr(
        column_callbacks, "_gold_labeller_client", lambda: _ExplodingLabeller()
    )
    with pytest.raises(PreventUpdate):
        save_gold_section(1, None, None, [], {})
    with pytest.raises(PreventUpdate):
        save_gold_section(
            1,
            {"keys": ["mg-btn-save-src"]},
            {"identification": 3, "external": "Kurztext"},
            [],
            {},
        )
    # ADR 0049: the renderer's page-mount fires save flows click-less and
    # request-less — that invocation is no user action and stays idle
    with pytest.raises(PreventUpdate):
        save_gold_section(None, None, None, [], {})


def test_save_gold_section_without_sample_file_shows_hint(armed_run, monkeypatch):
    """A missing sample file renders the same hint as the other actions."""
    monkeypatch.setattr(
        column_callbacks, "_gold_labeller_client", lambda: _ExplodingLabeller()
    )
    message, stats, rows, *_ = save_gold_section(1, None, armed_run, [], {})
    assert "gold_sample_kurztext__coarse.yml" in str(message)
    assert (stats, rows) == ("", [])


# ── load_gold_section ───────────────────────────────────────────────────────────


def test_load_gold_section_renders_open_entries_and_enables_passes(
    gold_env, monkeypatch
):
    """Loading the draft sample renders rows, stats and enables the passes."""
    run_context, sample_path = gold_env
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(lambda value: "unused"),
    )
    message, stats, rows, disabled_a, disabled_b, details_open, draw_style = (
        load_gold_section(run_context)
    )
    assert "Gold sample loaded from" in str(message)
    assert "2 open entries" in str(message)
    assert stats == (
        "2 entries · 0 doubly-labelled · label agreement 0.0% ·"
        " partition agreement 0.0% · 0 final-labelled (0 auto-filled, 2 open)"
    )
    assert rows == [
        {"value": "Drehen", "label_a": "", "label_b": "", "label": ""},
        {"value": "Fräsen", "label_a": "", "label_b": "", "label": ""},
    ]
    assert (disabled_a, disabled_b) == (False, False)
    assert _gold_current_gold_sample(run_context, sample_path).entries[0].value == (
        "Drehen"
    )


def test_load_gold_section_rereads_disk_and_overwrites_cached_passes(
    gold_env, monkeypatch
):
    """Re-arming the run drops unsaved pass labels: the disk state wins."""
    run_context, sample_path = gold_env
    _gold_remember_gold_sample(
        run_context, _sample(_entry("Drehen", label_a="unsaved pass label"))
    )
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(lambda value: "unused"),
    )
    _, _, rows, _, _, _, _ = load_gold_section(run_context)
    assert rows[0]["label_a"] == ""
    assert (
        _gold_current_gold_sample(run_context, sample_path).entries[0].label_a is None
    )


def test_load_gold_section_without_sample_file_disables_passes(armed_run, monkeypatch):
    """A missing sample file shows the hint and keeps both passes disabled."""
    monkeypatch.setattr(
        column_callbacks, "_gold_labeller_client", lambda: _ExplodingLabeller()
    )
    message, stats, rows, disabled_a, disabled_b, _, _ = load_gold_section(armed_run)
    assert "gold_sample_kurztext__coarse.yml" in str(message)
    assert (stats, rows, disabled_a, disabled_b) == ("", [], True, True)


def test_load_gold_section_with_invalid_sample_file_disables_passes(
    armed_run, tmp_path, monkeypatch
):
    """A schema-breaking sample renders the loader error, passes disabled."""
    sample_path = tmp_path / "gold_sample" / "gold_sample_kurztext__coarse.yml"
    sample_path.parent.mkdir()
    sample_path.write_text(
        "source: snapshot.csv\n"
        "column: Kurztext\n"
        "annotators: []\n"
        "entries:\n"
        "  - value: Drehen\n"
        "    label_a: 7\n"
        "    label_b: null\n"
        "    label: null\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        column_callbacks, "_gold_labeller_client", lambda: _ExplodingLabeller()
    )
    message, stats, rows, disabled_a, disabled_b, _, _ = load_gold_section(armed_run)
    assert "must be a string or null, got int" in str(message)
    assert (stats, rows, disabled_a, disabled_b) == ("", [], True, True)


def test_load_gold_section_without_api_key_renders_and_disables_passes(
    gold_env, monkeypatch
):
    """Without an api key the sample renders, both passes stay disabled."""
    run_context, _ = gold_env
    monkeypatch.setattr(column_callbacks, "_gold_labeller_client", lambda: None)
    message, stats, rows, disabled_a, disabled_b, _, _ = load_gold_section(run_context)
    assert "No api key configured" in str(message)
    assert "2 entries" in stats
    assert len(rows) == 2
    assert (disabled_a, disabled_b) == (True, True)


# ── col_mapping_panel gold section ──────────────────────────────────────────────


def test_col_mapping_panel_renders_gold_section_component_ids():
    """The panel tree carries every gold-probe component id."""
    panel = col_mapping_panel(pd.DataFrame(), pd.DataFrame())
    ids = {getattr(component, "id", None) for component in _walk_components(panel)}
    for component_id in (
        "mg-grouping-gold-section",
        "mg-gold-msg",
        "mg-gold-stats",
        "mg-btn-gold-pass-a",
        "mg-btn-gold-pass-b",
        "mg-btn-gold-fill",
        "mg-btn-gold-save",
        "mg-tbl-gold-entries",
    ):
        assert component_id in ids


def test_col_mapping_panel_gold_pass_buttons_carry_captions_and_start_disabled():
    """Both pass buttons show their German caption and start disabled."""
    panel = col_mapping_panel(pd.DataFrame(), pd.DataFrame())
    buttons = {
        component.id: component
        for component in _walk_components(panel)
        if getattr(component, "id", None)
        in ("mg-btn-gold-pass-a", "mg-btn-gold-pass-b")
    }
    assert "Annotation A (LLM)" in str(buttons["mg-btn-gold-pass-a"].children)
    assert "Annotation B (LLM)" in str(buttons["mg-btn-gold-pass-b"].children)
    assert buttons["mg-btn-gold-pass-a"].disabled is True
    assert buttons["mg-btn-gold-pass-b"].disabled is True


# ── derive_categories_from_data ──────────────────────────────────────────────────


@pytest.fixture
def derive_env(gold_env, tmp_path):
    """Labelled gold sample on disk plus an armed run context for it."""
    run_context, sample_path = gold_env
    save_gold_sample(
        _sample(
            _entry("Drehen", label="Fertigung"), _entry("Fräsen", label="Fertigung")
        ),
        sample_path,
    )
    return run_context, sample_path


def _prime_values_cache(run_context, values):
    """Store one run's column values like a finished step 1 would."""
    _grouping_values_cache_put(_grouping_cache_key(run_context), values)


def _derive_categories_artifact_path(run_context):
    """The categories artifact path resolved for the armed run context."""
    return resolve_categories_artifact_path(
        run_context["filepath"], run_context["external"]
    )


def test_resolve_categories_artifact_path_places_artifact_next_to_mapping_yml(tmp_path):
    """The artifact lands in the value_grouping folder next to the mapping yml."""
    path = resolve_categories_artifact_path(str(tmp_path / "initial.yml"), "KurzText")
    assert path == tmp_path / "value_grouping" / "categories_kurztext.yml"


def test_derive_categories_from_data_fills_field_and_saves_artifact(
    derive_env, monkeypatch
):
    """The exploration collects new categories, fills the field and saves the yml."""
    run_context, _ = derive_env
    _prime_values_cache(
        run_context, ["Drehen", "Fräsen", "Löten", "Löten", "Gießen", "Gießen"]
    )
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(
            lambda value: (
                "Fertigung"
                if value in {"Drehen", "Fräsen"}
                else {"Löten": "Fügen", "Gießen": "Guss"}[value]
            )
        ),
    )
    categories_text, message = derive_categories_from_data(
        1, run_context, None, "", [], "Other"
    )
    assert categories_text == "Fertigung\nFügen\nGuss"
    assert (
        "Derived 3 categories (2 beyond the gold labels) from 4 distinct values"
        in str(message)
    )
    artifact = _derive_categories_artifact_path(run_context)
    assert yaml.safe_load(artifact.read_text(encoding="utf-8")) == {
        "source": run_context["filepath"],
        "column": "Kurztext",
        "model": "",
        "categories": ["Fertigung", "Fügen", "Guss"],
    }


def test_derive_categories_from_data_excludes_the_other_bucket(derive_env, monkeypatch):
    """Values the exploration files under other_label leave no category behind."""
    run_context, _ = derive_env
    _prime_values_cache(run_context, ["Drehen", "Fräsen"])
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(
            lambda value: "Fertigung" if value == "Drehen" else "Other"
        ),
    )
    categories_text, _ = derive_categories_from_data(
        1, run_context, None, "", [], "Other"
    )
    assert categories_text == "Fertigung"
    artifact = yaml.safe_load(
        _derive_categories_artifact_path(run_context).read_text(encoding="utf-8")
    )
    assert artifact["categories"] == ["Fertigung"]


def test_derive_categories_from_data_overwrites_a_previous_derivation(
    derive_env, monkeypatch
):
    """A second derivation replaces the earlier artifact instead of appending."""
    run_context, _ = derive_env
    artifact = _derive_categories_artifact_path(run_context)
    artifact.parent.mkdir()
    artifact.write_text(
        yaml.safe_dump(
            {"categories": ["Röhren"], "column": "Kurztext"}, sort_keys=False
        ),
        encoding="utf-8",
    )
    _prime_values_cache(run_context, ["Drehen", "Fräsen"])
    monkeypatch.setattr(
        column_callbacks,
        "_gold_labeller_client",
        lambda: _StubLabeller(lambda value: "Fertigung"),
    )
    categories_text, _ = derive_categories_from_data(
        1, run_context, None, "", [], "Other"
    )
    assert categories_text == "Fertigung"
    assert yaml.safe_load(artifact.read_text(encoding="utf-8"))["categories"] == [
        "Fertigung"
    ]


def test_derive_categories_from_data_without_cached_values_shows_hint(derive_env):
    """Without step-1 values nothing is derived and no file is written."""
    run_context, _ = derive_env
    categories_text, message = derive_categories_from_data(
        1, run_context, None, "", [], "Other"
    )
    assert categories_text is dash.no_update
    assert "No values cached for this column" in str(message)
    assert not _derive_categories_artifact_path(run_context).exists()


def test_derive_categories_from_data_without_final_labels_makes_no_llm_call(
    gold_env, monkeypatch
):
    """A draft sample (no final labels) warns and asks for adjudication first."""
    run_context, _ = gold_env
    _prime_values_cache(run_context, ["Drehen", "Fräsen"])
    monkeypatch.setattr(column_callbacks, "_gold_labeller_client", _ExplodingLabeller())
    categories_text, message = derive_categories_from_data(
        1, run_context, None, "", [], "Other"
    )
    assert categories_text is dash.no_update
    assert "No final labels yet" in str(message)


def test_derive_categories_from_data_without_sample_file_shows_hint(armed_run):
    """A missing sample file renders the same hint as the gold actions."""
    categories_text, message = derive_categories_from_data(
        1, armed_run, None, "", [], "Other"
    )
    assert categories_text is dash.no_update
    assert "gold_sample_kurztext__coarse.yml" in str(message)


# ── update_handling: the review dialogs open without an extra save (T-0331) ──


def _unsaved_mapping(tmp_path):
    path = tmp_path / "spec.yml"
    path.write_text(yaml.safe_dump({"columns": []}))
    row = {"identification": 1, "external": "Operation", "class": "Process"}
    return str(path), [row]


def test_update_handling_saves_the_row_and_opens_the_value_extraction(tmp_path):
    path, data = _unsaved_mapping(tmp_path)

    *_, grouping_store, extraction_store = column_callbacks.update_handling(
        1, ["EXTRACT_VALUE"], 0, data, path, None
    )

    assert grouping_store is dash.no_update
    assert extraction_store["external"] == "Operation"
    saved = yaml.safe_load(Path(path).read_text())["columns"]
    assert [row["external"] for row in saved] == ["Operation"]


def test_update_handling_saves_the_token_and_opens_the_value_grouping(tmp_path):
    path, data = _unsaved_mapping(tmp_path)

    *_, grouping_store, extraction_store = column_callbacks.update_handling(
        1, [_DIFFLIB], 0, data, path, None
    )

    assert extraction_store is dash.no_update
    assert grouping_store["tokens"] == [_DIFFLIB]
    saved = yaml.safe_load(Path(path).read_text())["columns"]
    assert detect_grouping_token(saved[0]["special_handling"]) == _DIFFLIB


def _col_row(ident, cls=None, attribute=None, reference=None, source="executions"):
    return {
        "source": source,
        "external": f"column {ident}",
        "identification": ident,
        "class": cls,
        "attribute": attribute,
        "reference identification": reference,
    }


def test_proposed_rows_reference_a_main_object_mapped_by_the_user():
    anchor = _col_row(11, "PROCESS_EXECUTION")
    start = _col_row(12, attribute="EXECUTION_START_TIME")
    rows = [anchor, start]

    filled = column_callbacks.with_proposed_references(rows, "executions", [start], [])

    assert filled == 1
    assert start["reference identification"] == 11


def test_rows_of_the_user_keep_their_empty_reference():
    own = _col_row(12, attribute="EXECUTION_END_TIME")
    start = _col_row(13, attribute="EXECUTION_START_TIME")
    rows = [_col_row(11, "PROCESS_EXECUTION"), own, start]

    column_callbacks.with_proposed_references(rows, "executions", [start], [])

    assert own["reference identification"] is None


def test_rows_of_another_source_are_not_referenced():
    order = _col_row(20, "ORDER", source="orders")
    start = _col_row(12, attribute="EXECUTION_START_TIME")
    rows = [order, start]

    filled = column_callbacks.with_proposed_references(rows, "executions", [start], [])

    assert filled == 0
