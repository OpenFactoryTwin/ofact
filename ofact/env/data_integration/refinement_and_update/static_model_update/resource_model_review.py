# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the persistence helper for the resource model review (ADR 0058).

The Resource Model update freezes the derived ``Resource Group``s per ``Process``
into one project-side artifact beside the pipeline spec
(``resource_model_review/resource_model_overrides.yml``). A ``Resource Group``
holds ``Entity Type``s, so a group is stored as
``{resources: [Entity Type names], main_resources: [Entity Type names]}``.
Reviewed overrides replace all groups of their ``Process`` (ADR 0041 / 0048
mechanics). The update consumes the artifact read-only; approvals are written by
the ``PipelineRun`` approve method.

Usage example:
    from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model_review import (
        save_review_state,
    )
    save_review_state(path,
                      overrides={"screen printing": [
                          {"resources": ["screen printer", "worker"],
                           "main_resources": ["screen printer"]}]},
                      reviewed_at="2026-12-14T12:00:00")
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import yaml

RESOURCE_MODEL_OVERRIDES_FILE_NAME = "resource_model_overrides.yml"

# folder beside the pipeline spec that hosts the review artifact (ADR 0058)
RESOURCE_MODEL_REVIEW_DIRECTORY = "resource_model_review"

GROUP_KEYS = ("resources", "main_resources")


def default_resource_model_overrides_path(spec_path: Union[str, Path]) -> Path:
    """Artifact path in the review folder beside the pipeline spec.

    Args:
        spec_path: The pipeline spec file (or its directory).

    Returns:
        The artifact path.
    """
    spec_path = Path(spec_path)
    base = spec_path if spec_path.is_dir() else spec_path.parent
    return base / RESOURCE_MODEL_REVIEW_DIRECTORY / RESOURCE_MODEL_OVERRIDES_FILE_NAME


def load_resource_model_overrides(path: Union[str, Path, None]) -> dict:
    """Load the resource model artifact.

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


def comparable_groups(groups: list[dict] | None) -> frozenset:
    """The groups of one Process as a set, independent of the order of names."""
    return frozenset(
        tuple(tuple(sorted(group.get(key) or [])) for key in GROUP_KEYS)
        for group in groups or []
    )


def _write(path: Path, artifact: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(artifact, file, sort_keys=False, allow_unicode=True)


def save_resource_model_proposals(
    path: Union[str, Path], proposals_by_process: dict[str, list[dict]]
) -> None:
    """Upsert the resource group proposals of one or more processes.

    Args:
        path: Artifact path.
        proposals_by_process: ``{process: [{"resources": [...], "main_resources": [...]}]}``.

    Proposals of other processes and the review state are preserved.
    """
    path = Path(path)
    artifact = load_resource_model_overrides(path)
    artifact.setdefault("proposal", {}).update(proposals_by_process)
    _write(path, artifact)


_UNSET = object()  # separates "not given" from "explicitly None" for reviewed_at


def save_review_state(
    path: Union[str, Path],
    overrides: Union[dict, None, object] = _UNSET,
    reviewed_at: Union[str, None, object] = _UNSET,
) -> None:
    """Upsert the review state of the resource model artifact.

    Args:
        path: Artifact path.
        overrides: Complete reviewed overrides that replace the section;
            ``_UNSET`` (default) keeps the stored one.
        reviewed_at: Review timestamp; ``None`` marks the review pending, a
            string marks it approved, ``_UNSET`` keeps it.
    """
    path = Path(path)
    artifact = load_resource_model_overrides(path)
    if overrides is not _UNSET:
        artifact["overrides"] = dict(overrides)
    if reviewed_at is not _UNSET:
        artifact["reviewed_at"] = reviewed_at
    _write(path, artifact)
