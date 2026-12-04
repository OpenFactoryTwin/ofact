"""Project and scenario discovery for the combined project-scenario dropdown.

Shared by all three ofact_ui apps (sidebar, scenario analytics, model generation).
This module has no dependency on any callbacks package, so it can be imported
safely from layout modules without triggering callback registration.

Example::

    from ofact_ui.modules.shared.project_discovery import (
        find_projects_base, scan_project_options,
    )
    options = scan_project_options(find_projects_base())
"""

from __future__ import annotations

from pathlib import Path

# sentinel dropdown entry that opens the "New project…" panel of the sidebar
# (index.py); never a real project value
NEW_PROJECT_VALUE = "__new_project__"
NEW_PROJECT_OPTION = {"label": "🆕  New project…", "value": NEW_PROJECT_VALUE}

# folder skeleton every new project gets (mirrors ``projects/template``);
# ``models/generation`` hosts the pipeline configs, ``models/state`` the
# generated StateModel serializations, ``data`` the raw integration data
_MANDATORY_PROJECT_FOLDERS = (
    "data",
    "models",
    "models/agents",
    "models/generation",
    "models/state",
)

_INVALID_NAME_CHARS = set('/\\:*?"<>|')


def sanitize_project_name(raw: str) -> str:
    """Normalize a typed project label into a valid folder name.

    Args:
        raw: The user-typed name; surrounding whitespace is stripped and
            inner spaces become underscores.

    Returns:
        The sanitized folder name.

    Raises:
        ValueError: If the name is empty, starts with ``.`` or ``_`` or
            contains path-breaking characters.
    """
    name = (raw or "").strip().replace(" ", "_")
    if not name or name.startswith((".", "_")):
        raise ValueError(
            "Project name must be non-empty and not start with '.' or '_'."
        )
    if _INVALID_NAME_CHARS & set(name):
        raise ValueError('Project name must not contain any of: / \\ : * ? " < > |')
    return name


def create_project(projects_base: Path, raw_name: str) -> Path:
    """Create a new project folder with the mandatory subfolders.

    Args:
        projects_base: The workspace ``projects/`` directory.
        raw_name: The typed project name (sanitized internally).

    Returns:
        The created project directory.

    Raises:
        ValueError: If the name is invalid or the project already exists.
    """
    name = sanitize_project_name(raw_name)
    project_dir = projects_base / name
    if project_dir.exists():
        raise ValueError(f"Project '{name}' already exists.")
    for folder in _MANDATORY_PROJECT_FOLDERS:
        (project_dir / folder).mkdir(parents=True, exist_ok=True)
    return project_dir


def find_projects_base() -> Path:
    """Walk up from this file to find the workspace ``projects/`` dir.

    Returns the ``projects/`` path if found within eight parent levels,
    otherwise a best-effort ``<repo-root>/projects`` path (may not exist).
    """
    current = Path(__file__).resolve().parent
    for _ in range(8):
        candidate = current / "projects"
        if candidate.is_dir():
            return candidate
        current = current.parent
    return current / "projects"


def scan_project_options(projects_base: Path) -> list[dict]:
    """Build dropdown options listing projects and scenarios as ``project-scenario``.

    Projects that contain a ``scenarios/`` folder contribute one entry per
    scenario (e.g. ``bicycle_world-t_shirt``); projects without scenarios
    appear as a single entry (e.g. ``dbs``).
    """
    options: list[dict] = []
    if not projects_base.is_dir():
        return options
    for project_dir in sorted(projects_base.iterdir()):
        if not project_dir.is_dir():
            continue
        name = project_dir.name
        if name.startswith(".") or name.startswith("_"):
            continue
        scenarios_dir = project_dir / "scenarios"
        if scenarios_dir.is_dir():
            for scenario_dir in sorted(scenarios_dir.iterdir()):
                if not scenario_dir.is_dir():
                    continue
                sc_name = scenario_dir.name
                if sc_name.startswith(".") or sc_name.startswith("_"):
                    continue
                options.append(
                    {
                        "label": f"📁  {name}-{sc_name}",
                        "value": f"{name}/scenarios/{sc_name}",
                    }
                )
        else:
            options.append({"label": f"📁  {name}", "value": name})
    return options
