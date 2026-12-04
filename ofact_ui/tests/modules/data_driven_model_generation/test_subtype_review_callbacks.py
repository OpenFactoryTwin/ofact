# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the pure row helpers of the subtype review modal (ADR 0041):
table building and diffing against the proposal, plus the app-import smoke
test (same pattern as ``test_execution_store_callbacks``).

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_subtype_review_callbacks.py
"""

from types import SimpleNamespace

from ofact.env.data_integration.preprocessing.classification.subtype_review import (
    save_subtype_overrides,
)
from ofact_ui.modules.data_driven_model_generation.callbacks import (
    subtype_review_callbacks as callbacks,
)
from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

_PROCESS = "Process'"
_VAP = "ValueAddedProcess'"


def test_rows_show_overrides_above_the_proposal():
    proposal = {"screen_printing": _VAP, "storage": _VAP}
    overrides = {"screen_printing": _PROCESS}
    rows = callbacks._rows(proposal, overrides)
    assert rows == [
        {"name": "screen_printing", "proposal": _VAP, "class": _PROCESS},
        {"name": "storage", "proposal": _VAP, "class": _VAP},
    ]


def test_overrides_from_rows_keep_only_deviations():
    rows = [
        {"name": "screen_printing", "proposal": _VAP, "class": _PROCESS},
        {"name": "storage", "proposal": _VAP, "class": _VAP},  # reverted
    ]
    assert callbacks._overrides_from_rows(rows) == {"screen_printing": _PROCESS}
    assert callbacks._overrides_from_rows(None) == {}


def test_families_come_from_proposal_and_overrides():
    review = {
        "proposal": {"process": {}, "resource": {"mover_1": "NonStationaryResource'"}},
        "overrides": {"process": {"screen_printing": _PROCESS}, "resource": {}},
    }
    assert callbacks._families(review) == {"process", "resource"}
    assert callbacks._families({"proposal": {}, "overrides": {}}) == set()


def test_callback_module_registers_without_error():
    # import-time @app.callback registration smoke test
    assert "mg-str-modal" in str(callbacks.app.callback_map)


# ── pipeline_runner glue ─────────────────────────────────────────────────────
def test_get_subtype_review_reads_the_artifact(monkeypatch, tmp_path):
    path = tmp_path / "subtype_overrides.yml"
    save_subtype_overrides(
        path,
        proposal={"resource": {"mover_1": "NonStationaryResource'"}},
        overrides={"resource": {"mover_1": "StationaryResource'"}},
        reviewed_at="2026-11-21T10:00:00",
    )
    pending = SimpleNamespace(
        subtype_overrides_path=path, status={"SubtypeReview": "review-pending"}
    )
    monkeypatch.setattr(pipeline_runner, "_executor", pending)
    review = pipeline_runner.get_subtype_review()
    assert review["status"] == "pending"
    assert review["proposal"]["resource"]["mover_1"] == "NonStationaryResource'"
    assert review["overrides"]["resource"]["mover_1"] == "StationaryResource'"

    reviewed = SimpleNamespace(subtype_overrides_path=path)
    monkeypatch.setattr(pipeline_runner, "_executor", reviewed)
    assert pipeline_runner.get_subtype_review()["status"] == "reviewed"

    monkeypatch.setattr(pipeline_runner, "_executor", None)
    assert pipeline_runner.get_subtype_review()["status"] == "error"


def test_approve_subtype_review_forwards_complete_sections(monkeypatch):
    calls = {}
    result_holder = {}

    class _Exec:
        def approve_subtype_review(self, process=None, resource=None):
            calls["process"], calls["resource"] = process, resource
            return result_holder.setdefault(
                "result", {"status": "done", "msg": "Subtype assignments approved."}
            )

    monkeypatch.setattr(pipeline_runner, "_executor", _Exec())
    result = pipeline_runner.approve_subtype_review({"screen_printing": _PROCESS}, {})
    assert result["status"] == "done"
    # {} replaces the family section; None would keep it (ADR 0041)
    assert calls == {"process": {"screen_printing": _PROCESS}, "resource": {}}

    monkeypatch.setattr(pipeline_runner, "_executor", None)
    assert pipeline_runner.approve_subtype_review()["status"] == "error"
