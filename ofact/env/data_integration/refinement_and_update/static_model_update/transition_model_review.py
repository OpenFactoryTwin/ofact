# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the persistence helper for the transition model review (ADR 0058).

The Transition Model update freezes the derived possible origins and
destinations per ``Process`` (``Resource`` names) into one project-side artifact
beside the pipeline spec (``transition_model_review/transition_model_overrides.yml``).
The review step compares that proposal with the last reviewed one; reviewed
overrides replace the proposal of their ``Process`` (ADR 0041 / 0048 mechanics).
The update consumes the artifact read-only; approvals are written by the
``PipelineRun`` approve method.

Usage example:
    from ofact.env.data_integration.refinement_and_update.static_model_update.transition_model_review import (
        save_review_state,
    )
    save_review_state(path,
                      overrides={"transport": {"origins": ["Main Warehouse"],
                                               "destinations": ["Screen Printer"]}},
                      reviewed_at="2026-12-14T12:00:00")
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import yaml

TRANSITION_MODEL_OVERRIDES_FILE_NAME = "transition_model_overrides.yml"

# folder beside the pipeline spec that hosts the review artifact (ADR 0058)
TRANSITION_MODEL_REVIEW_DIRECTORY = "transition_model_review"

TRANSITION_KEYS = ("origins", "destinations")


def default_transition_model_overrides_path(spec_path: Union[str, Path]) -> Path:
    """Artifact path in the review folder beside the pipeline spec.

    Args:
        spec_path: The pipeline spec file (or its directory).

    Returns:
        The artifact path.
    """
    spec_path = Path(spec_path)
    base = spec_path if spec_path.is_dir() else spec_path.parent
    return (
        base / TRANSITION_MODEL_REVIEW_DIRECTORY / TRANSITION_MODEL_OVERRIDES_FILE_NAME
    )


def load_transition_model_overrides(path: Union[str, Path, None]) -> dict:
    """Load the transition model artifact.

    Args:
        path: Artifact path; a falsy path behaves like a missing file.

    Returns:
        The artifact mapping (``reviewed_at`` / ``proposal`` / ``overrides``) or
        ``{}`` when the file does not exist.
    """
    if not path or not Path(path).exists():
        return {}
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _write(path: Path, artifact: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(artifact, file, sort_keys=False, allow_unicode=True)


def save_transition_proposals(
    path: Union[str, Path], proposals_by_process: dict[str, dict]
) -> None:
    """Upsert the transition proposals of one or more processes into the artifact.

    Args:
        path: Artifact path.
        proposals_by_process: ``{process: {"origins": [...], "destinations": [...]}}``.

    Proposals of other processes and the review state are preserved.
    """
    path = Path(path)
    artifact = load_transition_model_overrides(path)
    artifact.setdefault("proposal", {}).update(proposals_by_process)
    _write(path, artifact)


_UNSET = object()  # separates "not given" from "explicitly None" for reviewed_at


def save_review_state(
    path: Union[str, Path],
    overrides: Union[dict, None, object] = _UNSET,
    reviewed_at: Union[str, None, object] = _UNSET,
) -> None:
    """Upsert the review state of the transition model artifact.

    Args:
        path: Artifact path.
        overrides: Complete reviewed overrides that replace the section;
            ``_UNSET`` (default) keeps the stored one.
        reviewed_at: Review timestamp; ``None`` marks the review pending, a
            string marks it approved, ``_UNSET`` keeps it.
    """
    path = Path(path)
    artifact = load_transition_model_overrides(path)
    if overrides is not _UNSET:
        artifact["overrides"] = dict(overrides)
    if reviewed_at is not _UNSET:
        artifact["reviewed_at"] = reviewed_at
    _write(path, artifact)
