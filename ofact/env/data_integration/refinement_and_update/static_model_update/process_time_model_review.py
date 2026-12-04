# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the persistence helper for the process time model review (ADR 0048).

The Process Time Model update freezes the automatically selected model per
``Process`` — model type, fitted parameters and evidence — into one project-side
artifact beside the pipeline spec
(``process_time_model_review/process_time_model_overrides.yml``). The review
step compares that proposal with the last reviewed state; reviewed overrides
(model type and/or parameters) win over the computed proposal (ADR 0041
mechanics). The update consumes the artifact read-only; approvals and
corrections are written by the review caller (UI or test).

Usage example:
    from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model_review import (
        load_process_time_model_overrides,
        save_review_state,
    )
    save_review_state(path,
                      overrides={"screen_printing": {"model_type": "SingleValue"}},
                      reviewed_at="2026-11-27T12:00:00")
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import yaml

PROCESS_TIME_MODEL_OVERRIDES_FILE_NAME = "process_time_model_overrides.yml"

# folder beside the pipeline spec that hosts the review artifacts (ADR 0041)
PROCESS_TIME_MODEL_REVIEW_DIRECTORY = "process_time_model_review"


def default_process_time_model_overrides_path(spec_path: Union[str, Path]) -> Path:
    """Artifact path in the review folder beside the pipeline spec."""
    spec_path = Path(spec_path)
    base = spec_path if spec_path.is_dir() else spec_path.parent
    return (
        base
        / PROCESS_TIME_MODEL_REVIEW_DIRECTORY
        / (PROCESS_TIME_MODEL_OVERRIDES_FILE_NAME)
    )


def load_process_time_model_overrides(path: Union[str, Path]) -> dict:
    """Load the process time model artifact; an empty dict if it does not exist.

    Args:
        path: Artifact path; a falsy path behaves like a missing file.

    Returns:
        The artifact mapping (``reviewed_at`` / ``proposal`` / ``overrides``)
        or ``{}`` when the file does not exist.
    """
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    with open(path) as file:
        return yaml.safe_load(file) or {}


def save_model_proposals(
    path: Union[str, Path],
    proposals_by_process: dict[str, dict],
) -> None:
    """Upsert the model proposals of one or more processes into the artifact.

    Each proposal entry holds the selected ``model_type``, the fitted
    ``parameters`` and the ``evidence`` (executions, mean, std, min, max,
    outlier ratio) of the Process Time Model derivation. Proposals of other
    processes and other artifact sections (e.g. reviewed overrides) are
    preserved untouched (ADR 0041 mechanics).
    """
    path = Path(path)
    artifact = load_process_time_model_overrides(path)
    artifact.setdefault("proposal", {}).update(proposals_by_process)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        yaml.safe_dump(artifact, file, sort_keys=False, allow_unicode=True)


_UNSET = object()  # separates "not given" from "explicitly None" for reviewed_at


def save_review_state(
    path: Union[str, Path],
    overrides: Union[dict, None, object] = _UNSET,
    reviewed_at: Union[str, None, object] = _UNSET,
) -> None:
    """Upsert the review state of the process time model artifact (ADR 0048).

    Args:
        path: Artifact path.
        overrides: Complete reviewed overrides mapping
            (``{process: {"model_type": ..., "parameters": {...}}}``) that
            replaces the section; ``_UNSET`` (default) keeps the stored one.
        reviewed_at: The review timestamp; ``None`` clears the reviewed marker
            (review pending), a string sets it (approved). ``_UNSET`` keeps it.

    Other artifact sections (proposal) are preserved.
    """
    path = Path(path)
    artifact = load_process_time_model_overrides(path)
    if overrides is not _UNSET:
        artifact["overrides"] = dict(overrides)
    if reviewed_at is not _UNSET:
        artifact["reviewed_at"] = reviewed_at
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        yaml.safe_dump(artifact, file, sort_keys=False, allow_unicode=True)
