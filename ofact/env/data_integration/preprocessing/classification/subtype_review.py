# This file was developed with AI assistance.
"""This file is the persistence helper for the subtype classification review (ADR 0041).

The subtype review step writes the computed subtype proposal and the reviewed
overrides into one project-side artifact (``subtype_overrides.yml`` beside the
pipeline spec). The pipeline consumes it read-only through the overrides;
approval and corrections are written by the review caller (UI or test).

Usage example:
    from ofact.env.data_integration.preprocessing.classification.subtype_review import (
        default_subtype_overrides_path,
        load_subtype_overrides,
        save_subtype_overrides,
    )
    save_subtype_overrides(tmp_path / "subtype_overrides.yml",
                           proposal={"process": {"p": "Process'"}},
                           overrides={"process": {}, "resource": {}},
                           reviewed_at="2026-11-20T16:00:00")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

SUBTYPE_OVERRIDES_FILE_NAME = "subtype_overrides.yml"

# folder beside the pipeline spec that hosts the review artifacts (ADR 0041)
SUBTYPE_REVIEW_DIRECTORY = "subtype_review"

# parameters the CLASSIFY_SUBTYPE token accepts (ADR 0041); the mapper-load
# validation mirrors this vocabulary (mapper_initialization)
SUBTYPE_CLASSIFICATION_PARAMETERS = ("interactive",)

_FAMILIES = ("process", "resource")


def default_subtype_overrides_path(spec_path: str | Path) -> Path:
    """Artifact path in the review folder beside the pipeline spec."""
    spec_path = Path(spec_path)
    base = spec_path if spec_path.is_dir() else spec_path.parent
    return base / SUBTYPE_REVIEW_DIRECTORY / SUBTYPE_OVERRIDES_FILE_NAME


def family_overrides(artifact: dict | None) -> dict:
    """The overrides section of an artifact (never ``None``, always both families)."""
    if not artifact:
        return {family: {} for family in _FAMILIES}
    overrides = artifact.get("overrides") or {}
    return {family: dict(overrides.get(family) or {}) for family in _FAMILIES}


def save_subtype_overrides(
    path: str | Path,
    *,
    proposal: dict,
    overrides: dict,
    reviewed_at: str | None,
) -> Path:
    """Write the subtype review artifact to its project yml file.

    Args:
        path: Target yml path.
        proposal: ``{family: {name: class string}}`` with the families
            ``process`` / ``resource`` as computed by the classification.
        overrides: ``{family: {name: class string}}`` with the reviewed
            corrections; empty sections mean "proposal accepted as-is".
        reviewed_at: ISO timestamp of the approval; ``None`` marks a
            pending review (proposal written, not yet approved).

    Returns:
        The path the artifact was written to.

    Raises:
        ValueError: If the proposal or overrides are malformed.
        OSError: If the target path cannot be written.
    """
    proposal = _checked_family_mapping(proposal, "proposal")
    overrides = _checked_family_mapping(overrides, "overrides")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    content = {
        "reviewed_at": reviewed_at,
        "proposal": {
            family: dict(sorted(proposal[family].items())) for family in _FAMILIES
        },
        "overrides": {
            family: dict(sorted(overrides[family].items())) for family in _FAMILIES
        },
    }
    with path.open("w", encoding="utf-8") as file:
        file.write("# This file was developed with AI assistance.\n")
        yaml.safe_dump(content, file, allow_unicode=True, sort_keys=False)

    return path


def load_subtype_overrides(path: str | Path | None) -> dict | None:
    """Load the subtype review artifact.

    Args:
        path: Artifact path; a falsy path behaves like a missing file.

    Returns:
        The artifact mapping (``reviewed_at`` / ``proposal`` / ``overrides``)
        or ``None`` when the file does not exist.
    """
    if not path:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as file:
        artifact = yaml.safe_load(file)
    if not isinstance(artifact, dict):
        raise ValueError(f"Subtype review artifact must be a mapping: {path}")
    return artifact


def proposals_equal(proposal: dict | None, other: dict | None) -> bool:
    """True when two subtype proposals name the same classes for the same names."""
    return _canonical(proposal) == _canonical(other)


def _canonical(proposal: dict | None) -> str:
    if not proposal:
        return _canonical({family: {} for family in _FAMILIES})
    checked = _checked_family_mapping(proposal, "proposal")
    return json.dumps(
        {family: dict(sorted(checked[family].items())) for family in _FAMILIES},
        sort_keys=True,
    )


def _checked_family_mapping(mapping: dict, name: str) -> dict:
    if not isinstance(mapping, dict):
        raise ValueError(f"subtype review {name} must be a mapping")
    return {family: dict(mapping.get(family) or {}) for family in _FAMILIES}
