# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the registry of the current Agent Model of the session.

The Control tab of Data-Driven Model Generation derives and edits the base
Agent Model of the current StateModel; it registers the result here (on
"Derive from current model" and on "Save", T-0146 Part A). Scenario
Analytics offers it in the Agents Model dropdown as the
``CURRENT_AGENT_MODEL_OPTION`` entry, so the just-generated Agent Model
stays selectable without a file — mirroring the current StateModel option
of ``shared/current_state_model.py``.

Usage example:
    info = current_agent_model.set_current(agents, "generated_model")
    if current_agent_model.get_current():
        option = {
            "label": f"● Current Agent Model: {info.label}",
            "value": current_agent_model.CURRENT_AGENT_MODEL_OPTION,
        }
"""

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# dropdown value that stands for the current Agent Model instead of a file
CURRENT_AGENT_MODEL_OPTION = "__current_agent_model__"


@dataclass(frozen=True)
class CurrentAgentModelInfo:
    """The current Agent Model: its plain mapping plus display metadata.

    Attributes:
        label: Human-readable name (e.g. the StateModel it belongs to).
        source_path: The written ``models/agents/<name>_agents_v2.yaml``,
            if the Agent Model was saved; ``None`` when only derived.
        agents: The agents mapping (``order_pool`` + ``resource_agents``).
    """

    label: str
    source_path: Optional[Path]
    agents: dict[str, Any]


_lock = threading.Lock()
_info: Optional[CurrentAgentModelInfo] = None


def set_current(
    agents: dict, label: str, source_path: Optional[str | Path] = None
) -> CurrentAgentModelInfo:
    """Make *agents* the current Agent Model, replacing the previous one.

    Args:
        agents: The agents mapping (``order_pool`` + ``resource_agents``).
        label: Human-readable name for the dropdown entry.
        source_path: The written agent model file, if saved.

    Returns:
        The registered entry.
    """
    global _info
    path = Path(source_path) if source_path is not None else None
    with _lock:
        _info = CurrentAgentModelInfo(
            label=str(label), source_path=path, agents=dict(agents or {})
        )
        return _info


def get_current() -> Optional[CurrentAgentModelInfo]:
    """The current Agent Model, or ``None`` when none was registered."""
    with _lock:
        return _info


def clear() -> None:
    """Forget the current Agent Model (tests and manual reset)."""
    global _info
    with _lock:
        _info = None
