# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the file handling of the per-project Scenario Analytics configs.

Project configs live in ``<project>/models/scenario_analytics/*.yaml``; the active
one is remembered in the same folder (``.active``) and applies to all active
scenarios of the project. Their content (version 2, Use Case Templates) is defined
in ``use_case_config.py`` (ADR 0038).

Usage example:
    from ofact_ui.modules.scenario_analytics.config.project_config import (
        get_active, list_configs, set_active,
    )

    path = get_active(project_path) or list_configs(project_path)[0]
    set_active(project_path, path)
"""

from __future__ import annotations

from pathlib import Path

SUBDIR = Path("models") / "scenario_analytics"
_ACTIVE_FILE = ".active"


def config_dir(project_path: str | Path) -> Path:
    """Folder of the project configs.

    Args:
        project_path: Scenario folder of the project.

    Returns:
        ``<project_path>/models/scenario_analytics``.
    """
    return Path(project_path) / SUBDIR


def list_configs(project_path: str | Path) -> list[Path]:
    """Project config files, sorted.

    Args:
        project_path: Scenario folder of the project.

    Returns:
        The ``*.yaml`` / ``*.yml`` files of the config folder.
    """
    d = config_dir(project_path)
    if not d.is_dir():
        return []
    return sorted([*d.glob("*.yaml"), *d.glob("*.yml")])


def get_active(project_path: str | Path) -> Path | None:
    """Return the active config, falling back to the first file found.

    Args:
        project_path: Scenario folder of the project.

    Returns:
        The active config file, or None if there is none.
    """
    marker = config_dir(project_path) / _ACTIVE_FILE
    if marker.exists():
        candidate = config_dir(project_path) / marker.read_text().strip()
        if candidate.exists():
            return candidate
    files = list_configs(project_path)
    return files[0] if files else None


def set_active(project_path: str | Path, path: str | Path) -> None:
    """Remember *path* as the project's active config.

    Args:
        project_path: Scenario folder of the project.
        path: The config file.
    """
    marker = config_dir(project_path) / _ACTIVE_FILE
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(Path(path).name)
