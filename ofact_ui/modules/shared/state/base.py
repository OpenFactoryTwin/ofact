# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Shared state base — pipeline state shape (ADR 0006).

This file defines the shared state shape that every per-pipeline state
variant must preserve. It is a plain dict (JSON-serialisable for
``dcc.Store``). Per-pipeline variants (``state_generation`` for MG,
``state_adaption`` for MAD) may add fields but must preserve the base fields
so shared callbacks (e.g. status display) work across pipelines. The variants
are created in T-0034.

Usage example:
    from ofact_ui.modules.shared.state.base import PipelineState

    state: PipelineState = {
        "step_status": {},
        "pipeline_ready": False,
        "executor_ref": None,
        "results": None,
    }
"""

from __future__ import annotations

from typing import Any, TypedDict


class PipelineState(TypedDict):
    """Single source of truth for the active pipeline (ADR 0006).

    A plain dict, JSON-serialisable for ``dcc.Store``. Per-pipeline variants
    may add fields but must preserve the base fields so shared callbacks
    (e.g. status display) work across pipelines.

    Attributes:
        step_status: Step->status map (``idle``/``running``/``done``/``error``).
        pipeline_ready: Whether ``init`` completed successfully.
        executor_ref: Active executor/runner reference. ``None`` in the
            serialised ``dcc.Store`` form; the in-memory instance is held by
            the ``control`` object.
        results: Last run results dict, or ``None`` if no run completed.
    """

    step_status: dict[str, str]
    pipeline_ready: bool
    executor_ref: Any | None
    results: dict | None
