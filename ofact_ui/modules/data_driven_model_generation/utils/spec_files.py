# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file lists the pipeline specs of a project for the config dropdown (E-023 T-0196).

Specs are the YAML files directly in ``models/generation/`` and one
``<data set>/pipeline_spec.yaml`` per sub folder (own folder per data set: the subtype
review artifact lives beside its spec). Other YAML files in sub folders (e.g.
``subtype_review/subtype_overrides.yml``) are no specs.

Usage example:
    options = spec_options(Path(project) / "models" / "generation")
"""

from __future__ import annotations

from pathlib import Path


def pipeline_spec_files(generation_dir: Path) -> list[Path]:
    """Pipeline specs of a ``models/generation`` folder, top-level first, then per data set.

    Args:
        generation_dir: The ``models/generation`` folder of a project.

    Returns:
        Sorted spec paths; empty if the folder does not exist.
    """
    if not generation_dir.is_dir():
        return []
    top = sorted(
        list(generation_dir.glob("*.yaml")) + list(generation_dir.glob("*.yml"))
    )
    per_data_set = sorted(
        list(generation_dir.glob("*/pipeline_spec.yaml"))
        + list(generation_dir.glob("*/pipeline_spec.yml"))
    )
    return top + per_data_set


def spec_options(generation_dir: Path) -> list[dict]:
    """Dropdown options of the specs; the label is the path below ``generation_dir``."""
    return [
        {"label": f.relative_to(generation_dir).as_posix(), "value": str(f)}
        for f in pipeline_spec_files(generation_dir)
    ]
