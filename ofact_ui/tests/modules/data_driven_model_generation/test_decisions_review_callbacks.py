# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the pure helpers of the automatic decisions review modal
(ADR 0041 subtype / ADR 0045 availability / ADR 0048 process time models):
table building, diffing against the proposals, the artifact-fed Gantt figure,
the pending-driven tab selection and the app-import smoke test
(pattern of ``test_execution_store_callbacks``).

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_decisions_review_callbacks.py
"""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml

from ofact.env.data_integration.preprocessing.classification.subtype_review import (
    save_subtype_overrides,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
    load_availability_overrides,
    save_review_state,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model_review import (
    save_model_proposals,
    save_review_state as save_process_time_model_review_state,
)
from ofact_ui.modules.data_driven_model_generation.callbacks import (
    decisions_review_callbacks as callbacks,
)
from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact_ui.modules.data_driven_model_generation.utils import pipeline_runner

_PROCESS = "Process'"
_VAP = "ValueAddedProcess'"

_PROPOSAL = {
    "agv_1": {"mode": "Week"},
    "warehouse": {"mode": "skipped"},
}
_CHARACTERISTICS = {
    "agv_1": {"observed_days": 6, "blocks": 3},
    "warehouse": {"observed_days": 1, "blocks": 9},
}
_BLOCKS = {
    "agv_1": [
        {"start": "2026-01-05T08:00:00", "end": "2026-01-05T12:00:00", "operations": 8}
    ]
}


# ── subtype helpers (Classification tab) ──────────────────────────────────────


def test_subtype_rows_show_overrides_above_the_proposal():
    proposal = {"screen_printing": _VAP, "storage": _VAP}
    overrides = {"screen_printing": _PROCESS}
    rows = callbacks._subtype_rows(proposal, overrides)
    assert rows == [
        {"name": "screen_printing", "proposal": _VAP, "class": _PROCESS},
        {"name": "storage", "proposal": _VAP, "class": _VAP},
    ]


def test_subtype_overrides_from_rows_keep_only_deviations():
    rows = [
        {"name": "screen_printing", "proposal": _VAP, "class": _PROCESS},
        {"name": "storage", "proposal": _VAP, "class": _VAP},  # reverted
    ]
    assert callbacks._subtype_overrides_from_rows(rows) == {"screen_printing": _PROCESS}
    assert callbacks._subtype_overrides_from_rows(None) == {}


def test_subtype_families_come_from_proposal_and_overrides():
    review = {
        "proposal": {"process": {}, "resource": {"mover_1": "NonStationaryResource'"}},
        "overrides": {"process": {"screen_printing": _PROCESS}, "resource": {}},
    }
    assert callbacks._subtype_families(review) == {"process", "resource"}
    assert callbacks._subtype_families({"proposal": {}, "overrides": {}}) == set()


# ── availability helpers (Resource Models tab) ────────────────────────────────


def test_availability_rows_show_evidence_proposal_and_overrides():
    review = {
        "proposal": dict(_PROPOSAL),
        "overrides": {"agv_1": "Single"},
        "characteristics": dict(_CHARACTERISTICS),
    }
    rows = callbacks._availability_rows(review)
    assert rows == [
        {
            "name": "agv_1",
            "observed_days": 6,
            "proposal": "Week",
            "mode": "Single",
        },
        {
            "name": "warehouse",
            "observed_days": 1,
            "proposal": "skipped",
            "mode": "skipped",
        },
    ]


def test_availability_overrides_from_rows_keep_only_deviations():
    rows = [
        {"name": "agv_1", "proposal": "Week", "mode": "Single"},
        {"name": "warehouse", "proposal": "skipped", "mode": "skipped"},  # reverted
    ]
    assert callbacks._availability_overrides_from_rows(rows) == {"agv_1": "Single"}
    assert callbacks._availability_overrides_from_rows(None) == {}


def test_gantt_figure_is_fed_by_serialized_blocks_only():
    figure = callbacks._gantt_figure(_BLOCKS)
    trace = figure.data[0]
    assert list(trace.y) == ["agv_1"]  # one resource row
    # px.timeline bars: base = block start, x = duration in milliseconds
    block_start = pd.Timestamp(trace.base[0])
    block_end = block_start + pd.to_timedelta(trace.x[0], unit="ms")
    assert block_start == pd.Timestamp("2026-01-05 08:00:00")
    assert block_end == pd.Timestamp("2026-01-05 12:00:00")


def test_gantt_figure_without_blocks_stays_empty():
    figure = callbacks._gantt_figure({})
    assert not figure.data
    assert "No availability blocks" in figure.layout.annotations[0].text


# ── process time model helpers (Process Models tab) ───────────────────────────


def test_ptm_rows_show_evidence_proposal_and_overrides():
    review = {
        "proposal": dict(_PTM_PROPOSAL),
        "overrides": {
            "screen_printing": {"model_type": "NormalDistribution"},
        },
    }
    rows = callbacks._ptm_rows(review)
    assert rows == [
        {
            "name": "dtg_printing",
            "executions": 42,
            "mean": 60.0,
            "std": 4.3,
            "proposal": "NormalDistribution",
            "model_type": "NormalDistribution",
            "proposal_parameters": {"mue": 60.0, "sigma": 4.0},
            "value": "",
            "mue": 60.0,
            "sigma": 4.0,
        },
        {
            "name": "screen_printing",
            "executions": 6,
            "mean": 20.333,
            "std": 1.5,
            "proposal": "SingleValue",
            "model_type": "NormalDistribution",
            "proposal_parameters": {"value": 20.333333},
            "value": 20.333333,
            "mue": "",
            "sigma": "",
        },
    ]


def test_ptm_overrides_from_rows_keep_only_deviations():
    rows = [
        # model type changed, parameter cells keep the fitted value column
        {
            "name": "screen_printing",
            "proposal": "SingleValue",
            "model_type": "NormalDistribution",
            "proposal_parameters": {"value": 20.333333},
            "value": 20.333333,
            "mue": "",
            "sigma": "",
        },
        # parameter deviation only (same model type)
        {
            "name": "dtg_printing",
            "proposal": "NormalDistribution",
            "model_type": "NormalDistribution",
            "proposal_parameters": {"mue": 60.0, "sigma": 4.0},
            "value": "",
            "mue": 55.0,
            "sigma": 4.0,  # sigma untouched: no deviation
        },
        # reverted back to the proposal: no override
        {
            "name": "label_attacher",
            "proposal": "SingleValue",
            "model_type": "SingleValue",
            "proposal_parameters": {"value": 30.0},
            "value": 30.0,
        },
    ]
    assert callbacks._ptm_overrides_from_rows(rows) == {
        "screen_printing": {"model_type": "NormalDistribution"},
        "dtg_printing": {
            "model_type": "NormalDistribution",
            "parameters": {"mue": 55.0},
        },
    }
    assert callbacks._ptm_overrides_from_rows(None) == {}


def test_ptm_overrides_parameters_only_keep_the_proposed_type():
    rows = [
        {
            "name": "screen_printing",
            "proposal": "SingleValue",
            "model_type": "SingleValue",
            "proposal_parameters": {"value": 20.333333},
            "value": 25.0,
        }
    ]
    assert callbacks._ptm_overrides_from_rows(rows) == {
        "screen_printing": {"model_type": "SingleValue", "parameters": {"value": 25.0}}
    }


# ── open payload: pending review wins the tab ─────────────────────────────────


def _availability_review_dict(status="reviewed"):
    return {
        "status": status,
        "reviewed_at": None,
        "proposal": _PROPOSAL,
        "overrides": {},
        "characteristics": _CHARACTERISTICS,
        "blocks": _BLOCKS,
    }


_PTM_PROPOSAL = {
    "screen_printing": {
        "model_type": "SingleValue",
        "parameters": {"value": 20.333333},
        "evidence": {"executions": 6, "mean": 20.333, "std": 1.5},
    },
    "dtg_printing": {
        "model_type": "NormalDistribution",
        "parameters": {"mue": 60.0, "sigma": 4.0},
        "evidence": {"executions": 42, "mean": 60.0, "std": 4.3},
    },
}


def _ptm_review_dict(status="reviewed"):
    return {
        "status": status,
        "reviewed_at": None,
        "proposal": _PTM_PROPOSAL,
        "overrides": {},
    }


def test_open_response_opens_on_classification_when_subtype_pending():
    response = callbacks._open_response(
        {
            "status": "pending",
            "proposal": {"process": {"screen_printing": _VAP}, "resource": {}},
            "overrides": {},
        },
        _availability_review_dict(),
        _ptm_review_dict(),
        from_button=False,
    )
    assert response[0] == {"display": "block"}
    assert response[1] == "classification"
    # both tabs are filled: subtype tables carry the proposal
    assert response[3] == [{"name": "screen_printing", "proposal": _VAP, "class": _VAP}]


def test_open_response_opens_on_resource_models_when_availability_pending():
    response = callbacks._open_response(
        {"status": "reviewed", "proposal": {}, "overrides": {}},
        _availability_review_dict(status="pending"),
        _ptm_review_dict(),
        from_button=False,
    )
    assert response[1] == "resource-models"
    assert response[6] is not None  # availability message
    assert response[7][0]["name"] == "agv_1"  # availability table rows


def test_open_response_opens_on_process_models_when_ptm_pending():
    response = callbacks._open_response(
        {"status": "reviewed", "proposal": {}, "overrides": {}},
        _availability_review_dict(),
        _ptm_review_dict(status="pending"),
        from_button=False,
    )
    assert response[1] == "process-models"
    assert response[9] is not None  # process time model message
    assert response[10][0]["name"] == "dtg_printing"  # table rows (sorted)


def test_open_response_stays_closed_without_pending_and_without_button():
    assert (
        callbacks._open_response(
            {"status": "reviewed", "proposal": {}, "overrides": {}},
            _availability_review_dict(),
            _ptm_review_dict(),
            from_button=False,
        )
        is None
    )


def test_open_response_via_button_opens_classification_without_pending():
    response = callbacks._open_response(
        {"status": "reviewed", "proposal": {}, "overrides": {}},
        _availability_review_dict(),
        _ptm_review_dict(),
        from_button=True,
    )
    assert response is not None
    assert response[0] == {"display": "block"}
    assert response[1] == "classification"


# ── registration smoke + pipeline_runner glue ────────────────────────────────


def test_callback_module_registers_without_error():
    # import-time @app.callback registration smoke test
    assert "mg-adr-modal" in str(callbacks.app.callback_map)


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

    class _Exec:
        def approve_subtype_review(self, process=None, resource=None):
            calls["process"], calls["resource"] = process, resource
            return {"status": "done", "msg": "Subtype assignments approved."}

    monkeypatch.setattr(pipeline_runner, "_executor", _Exec())
    result = pipeline_runner.approve_subtype_review({"screen_printing": _PROCESS}, {})
    assert result["status"] == "done"
    # {} replaces the family section; None would keep it (ADR 0041)
    assert calls == {"process": {"screen_printing": _PROCESS}, "resource": {}}

    monkeypatch.setattr(pipeline_runner, "_executor", None)
    assert pipeline_runner.approve_subtype_review()["status"] == "error"


def test_get_availability_review_reads_the_artifact(monkeypatch, tmp_path):
    path = tmp_path / "availability_overrides.yml"
    save_review_state(path, overrides={"agv_1": "Single"}, reviewed_at=None)
    raw = load_availability_overrides(path)
    raw["proposal"] = dict(_PROPOSAL)
    raw["characteristics"] = dict(_CHARACTERISTICS)
    raw["blocks"] = dict(_BLOCKS)
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))

    pending = SimpleNamespace(
        availability_overrides_path=path,
        status={"AvailabilityReview": "review-pending"},
    )
    monkeypatch.setattr(pipeline_runner, "_executor", pending)
    review = pipeline_runner.get_availability_review()
    assert review["status"] == "pending"
    assert review["overrides"] == {"agv_1": "Single"}
    assert review["blocks"]["agv_1"] == _BLOCKS["agv_1"]

    reviewed = SimpleNamespace(availability_overrides_path=path, status={})
    monkeypatch.setattr(pipeline_runner, "_executor", reviewed)
    assert pipeline_runner.get_availability_review()["status"] == "reviewed"

    monkeypatch.setattr(pipeline_runner, "_executor", None)
    assert pipeline_runner.get_availability_review()["status"] == "error"


def test_approve_availability_review_forwards_complete_section(monkeypatch):
    calls = {}

    class _Exec:
        def approve_availability_review(self, resources=None):
            calls["resources"] = resources
            return {"status": "done", "msg": "Availability modes approved."}

    monkeypatch.setattr(pipeline_runner, "_executor", _Exec())
    result = pipeline_runner.approve_availability_review({"agv_1": "Single"})
    assert result["status"] == "done"
    assert calls == {"resources": {"agv_1": "Single"}}

    monkeypatch.setattr(pipeline_runner, "_executor", None)
    assert pipeline_runner.approve_availability_review()["status"] == "error"


def test_get_process_time_model_review_reads_the_artifact(monkeypatch, tmp_path):
    path = tmp_path / "process_time_model_overrides.yml"
    save_model_proposals(path, dict(_PTM_PROPOSAL))
    save_process_time_model_review_state(
        path,
        overrides={"screen_printing": {"model_type": "NormalDistribution"}},
        reviewed_at="2026-11-27T10:00:00",
    )

    pending = SimpleNamespace(
        process_time_model_review_path=path,
        status={"ProcessTimeModelReview": "review-pending"},
    )
    monkeypatch.setattr(pipeline_runner, "_executor", pending)
    review = pipeline_runner.get_process_time_model_review()
    assert review["status"] == "pending"
    assert review["overrides"]["screen_printing"] == {
        "model_type": "NormalDistribution"
    }

    reviewed = SimpleNamespace(process_time_model_review_path=path, status={})
    monkeypatch.setattr(pipeline_runner, "_executor", reviewed)
    assert pipeline_runner.get_process_time_model_review()["status"] == "reviewed"

    monkeypatch.setattr(pipeline_runner, "_executor", None)
    assert pipeline_runner.get_process_time_model_review()["status"] == "error"


def test_approve_process_time_model_review_forwards_complete_section(monkeypatch):
    calls = {}

    class _Exec:
        def approve_process_time_model_review(self, processes=None):
            calls["processes"] = processes
            return {"status": "done", "msg": "Process time models approved."}

    monkeypatch.setattr(pipeline_runner, "_executor", _Exec())
    result = pipeline_runner.approve_process_time_model_review(
        {"screen_printing": {"model_type": "NormalDistribution"}}
    )
    assert result["status"] == "done"
    assert calls == {
        "processes": {"screen_printing": {"model_type": "NormalDistribution"}}
    }

    monkeypatch.setattr(pipeline_runner, "_executor", None)
    assert pipeline_runner.approve_process_time_model_review()["status"] == "error"


# ── Digital Twin Objects tab (E-031 T-0332) ──────────────────────────────────

_PLAN_ONLY_MODEL = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "test_data"
    / "generated_model.pkl"
)


def test_digital_twin_objects_wait_for_the_state_model():
    payload = callbacks._digital_twin_objects_payload(None)

    assert "State Model Creation" in payload[0].children
    assert payload[1:] == (
        "Resources", [], [], "Parts", [], [], "Processes", [], [], "Orders", [], []
    )


def test_digital_twin_objects_list_the_four_groups():
    state_model = deserialize_state_model(_PLAN_ONLY_MODEL, dynamics=True)

    msg, *groups = callbacks._digital_twin_objects_payload(state_model)
    heads, rows = groups[0::3], dict(zip(["r", "pa", "pr", "o"], groups[1::3]))

    assert msg == ""
    assert heads[0] == f"Resources ({len(state_model.get_all_resources())})"
    assert heads[2] == f"Processes ({len(state_model.get_all_processes())})"
    assert heads[3] == f"Orders ({len(state_model.get_orders())})"
    assert len(rows["o"]) == len(state_model.get_orders())


def test_created_state_model_only_after_the_creation_step(monkeypatch):
    state_model = object()
    running = SimpleNamespace(
        status={"StateModelCreation": "running"}, state_model=state_model
    )
    monkeypatch.setattr(pipeline_runner, "_executor", running)
    assert pipeline_runner.get_created_state_model() is None

    done = SimpleNamespace(
        status={"StateModelCreation": "done"}, state_model=state_model
    )
    monkeypatch.setattr(pipeline_runner, "_executor", done)
    assert pipeline_runner.get_created_state_model() is state_model
