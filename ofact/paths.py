# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is a cross-cutting path provider for the OFacT repo.

It derives the stable folders (repo root, projects, logs) from the package
location instead of the working directory and offers a ``${ROOT_DIR}`` token
so configuration files can record repo-root-relative paths portably.
Usage: from ofact.paths import ROOT_DIR, expand_root_dir_token
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Package folder, derived from this file, never from the working directory.
OFACT_DIR = Path(__file__).resolve().parent

# Optional local overrides; never overwrites variables that are already set.
load_dotenv(OFACT_DIR.parent / ".env")

ROOT_DIR = Path(os.environ.get("PROJECT_ROOT", OFACT_DIR.parent))
PROJECTS_DIR = Path(os.environ.get("PROJECTS_DIR", ROOT_DIR / "projects"))
LOGS_DIR = Path(os.environ.get("LOGS_DIR", ROOT_DIR / "logs"))

LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Token that configuration files use to mark the repo root (case-sensitive).
ROOT_DIR_TOKEN = "${ROOT_DIR}"


def expand_root_dir_token(path: str | Path) -> Path:
    """Expand ``${ROOT_DIR}`` tokens in a path against :data:`ROOT_DIR`.

    Every ``${ROOT_DIR}`` occurrence is replaced with the absolute repo-root
    path, so both ``${ROOT_DIR}/ofact/env/...`` and the bare token alone
    resolve correctly. A ``None`` value stays a problem of the caller, as
    before; blank strings resolve to ``ROOT_DIR`` itself. Paths without the
    token are returned unchanged (but normalized as :class:`Path`), which
    keeps existing absolute and project-relative configuration values
    working.

    Args:
        path: Path value from a configuration file or code; may contain any
            number of ``${ROOT_DIR}`` tokens.

    Returns:
        The token-free path; identical content if no token was present.
    """
    text = str(path)
    if ROOT_DIR_TOKEN in text:
        text = text.replace(ROOT_DIR_TOKEN, str(ROOT_DIR))
    return Path(text)


def to_root_dir_token(path: str | Path) -> str:
    """Express a path under the repo root via the ``${ROOT_DIR}`` token.

    Inverse of :func:`expand_root_dir_token` for saving: an absolute path
    below :data:`ROOT_DIR` serializes as ``${ROOT_DIR}/<remainder>`` so
    written configuration stays portable across machines and checkouts.
    Values that already carry the token pass through unchanged, relative
    paths and paths outside the repo root are returned as plain strings.

    Args:
        path: Path to serialize, absolute or token-carrying.

    Returns:
        The token form when the path lives under the repo root, else the
        plain path string.
    """
    text = str(path)
    if ROOT_DIR_TOKEN in text:
        return text
    resolved = expand_root_dir_token(path)
    if not resolved.is_absolute():
        return str(resolved)
    try:
        remainder = resolved.relative_to(ROOT_DIR)
    except ValueError:
        return str(resolved)
    if str(remainder) == ".":
        return ROOT_DIR_TOKEN
    return f"{ROOT_DIR_TOKEN}/{remainder.as_posix()}"


def project_dir(name: str) -> Path:
    path = PROJECTS_DIR / name
    if not path.is_dir():
        raise FileNotFoundError(f"Project not found: {path}")
    return path
