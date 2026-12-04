# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the registry of the current StateModel shared by all ofact_ui pages.

The current StateModel is the model loaded or generated last (ADR 0026 rule 7).
The object lives here, server-side; the session store ``shared-state-model-ref``
holds only its reference. A saved model is referenced by its file name in
``models/state`` (the format the manual model generation picker already
writes); an unsaved model by ``unsaved:<label>:<n>``.

Singleton invariant (ADR 0016): import this module only under the canonical,
fully-qualified spelling ``ofact_ui.modules.shared.current_state_model``; any
other spelling instantiates it twice and splits the registry.

Usage example:
    from ofact_ui.modules.shared.current_state_model import get_current, set_current

    ref = set_current(state_model, label="t_shirt pipeline")
    assert get_current(ref) is state_model
"""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

UNSAVED_PREFIX = "unsaved:"
# dropdown value that stands for the current StateModel instead of a file
CURRENT_MODEL_OPTION = "__current_state_model__"


@dataclass(frozen=True)
class CurrentStateModelInfo:
    """Description of the current StateModel for display (e.g. a header badge).

    Attributes:
        ref: Reference held in the session store.
        label: Human-readable name.
        source_path: File the model was loaded from or saved to, if any.
        saved: Whether the in-memory model matches ``source_path``.
    """

    ref: str
    label: str
    source_path: Optional[Path]
    saved: bool


@dataclass
class _Entry:
    info: CurrentStateModelInfo
    state_model: Any


_lock = threading.Lock()
_counter = itertools.count(1)
_entry: Optional[_Entry] = None


def set_current(
    state_model: Any, label: str, source_path: Optional[str | Path] = None
) -> str:
    """Make a StateModel the current one, replacing the previous one.

    Args:
        state_model: The StateModel object.
        label: Human-readable name of the model.
        source_path: File the model was loaded from; ``None`` for an unsaved model.

    Returns:
        The reference to put into the ``shared-state-model-ref`` store.
    """
    global _entry
    path = Path(source_path) if source_path is not None else None
    with _lock:
        ref = path.name if path is not None else _unsaved_ref(label)
        info = CurrentStateModelInfo(ref, label, path, saved=path is not None)
        _entry = _Entry(info, state_model)
    return ref


def get_current(ref: Optional[str]) -> Optional[Any]:
    """Return the current StateModel if ``ref`` still refers to it.

    Args:
        ref: Reference from the ``shared-state-model-ref`` store.

    Returns:
        The StateModel, or ``None`` for an unknown or stale reference.
    """
    with _lock:
        if ref is None or _entry is None or _entry.info.ref != ref:
            return None
        return _entry.state_model


def describe(ref: Optional[str]) -> Optional[CurrentStateModelInfo]:
    """Return label, source path and saved flag of the current StateModel.

    Args:
        ref: Reference from the ``shared-state-model-ref`` store.

    Returns:
        The description, or ``None`` for an unknown or stale reference.
    """
    with _lock:
        if ref is None or _entry is None or _entry.info.ref != ref:
            return None
        return _entry.info


def get_current_ref() -> Optional[str]:
    """Return the reference of the current StateModel of this process.

    For pages without the ``shared-state-model-ref`` store (e.g. a standalone
    app); there is one current StateModel per process.

    Returns:
        The reference, or ``None`` if no StateModel is current.
    """
    with _lock:
        return None if _entry is None else _entry.info.ref


def mark_saved(ref: str, path: str | Path) -> Optional[str]:
    """Record that the current StateModel was written to ``path``.

    Args:
        ref: Reference of the current StateModel.
        path: File the model was saved to.

    Returns:
        The new reference (the file name), or ``None`` if ``ref`` is stale.
    """
    global _entry
    path = Path(path)
    with _lock:
        if _entry is None or _entry.info.ref != ref:
            return None
        info = CurrentStateModelInfo(path.name, _entry.info.label, path, saved=True)
        _entry = _Entry(info, _entry.state_model)
        return info.ref


def clear() -> None:
    """Forget the current StateModel."""
    global _entry
    with _lock:
        _entry = None


def _unsaved_ref(label: str) -> str:
    return f"{UNSAVED_PREFIX}{label}:{next(_counter)}"
