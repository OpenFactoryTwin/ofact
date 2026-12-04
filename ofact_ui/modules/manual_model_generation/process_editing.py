# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Pure process-model editing functions for the Manually panel (MAD).

This file is the editing core of the level 3 process model view. All
functions are pure with respect to Dash: they take a ``StateModel`` or a
``ValueAddedProcess`` and mutate only the passed domain objects — no
callbacks, no stores, no globals. The operations implement the six
context-menu actions of the plan (`mg-ma-ctx-btn` actions) and follow the
domain's own update pattern: dedicated domain methods where they exist
(``add_successor``), direct field assignment otherwise (see
``ofact/env/data_integration/refinement_and_update/static_model_update/
process_model.py``).

Per plan decision 5 there is **no implicit synchronization** between
``successors`` and ``predecessors`` — only the six explicit operations
below touch the relationships. Predecessor alternative groups use CNF
semantics (decision 1): each tuple is one alternative group, and an empty
group is valid (skipped by ``possible_to_execute``); removing the last
member keeps the (then empty) group.

Usage example:
    from ofact_ui.modules.manual_model_generation.process_editing import (
        add_successor,
        find_process,
    )

    process = find_process(state_model, "screen_printing_vap name")
    add_successor(state_model, "screen_printing_vap name", "customer_delivery_vap name")
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ofact.twin.state_model.processes import ValueAddedProcess


# ── Reading helpers ──────────────────────────────────────────────────────────


def list_state_model_files(project_path: str) -> list[str]:
    """List loadable state model files of a project's ``models/state``.

    Non-recursive scan for ``*.pkl`` and ``*.xlsx`` files (the two formats
    ``control_adaption.load_state_model`` supports). Subfolders such as
    ``archive/``, ``order/`` or ``resource/`` are not listed; legacy or
    non-StateModel xlsx stay listable — they fail at load time with a
    visible error, not at listing time.

    Args:
        project_path: Project directory containing ``models/state/``.

    Returns:
        File names (base names, not paths) sorted alphabetically; an empty
        list if the directory does not exist.
    """
    state_dir = Path(project_path) / "models" / "state"
    if not state_dir.is_dir():
        return []
    return sorted(
        entry.name
        for entry in state_dir.iterdir()
        if entry.is_file() and entry.suffix in {".pkl", ".xlsx"}
    )


def find_process(state_model, name: str) -> ValueAddedProcess | None:
    """Return the value added process with *name*, or ``None``.

    Args:
        state_model: StateModel whose processes are searched
            (``get_all_processes`` flattens the class-keyed dict).
        name: Exact process name.

    Returns:
        The matching ``ValueAddedProcess``, or ``None`` if no process
        with that name exists.
    """
    from ofact.twin.state_model.processes import ValueAddedProcess

    for process in state_model.get_all_processes():
        if isinstance(process, ValueAddedProcess) and process.name == name:
            return process
    return None


def predecessor_group_summary(process: ValueAddedProcess) -> list[str]:
    """Describe a process's predecessor alternative groups for the info area.

    Groups are rendered in CNF semantics: one line per tuple, members
    joined with "or". Empty groups show a placeholder.

    Args:
        process: The selected value added process.

    Returns:
        One string per predecessor group, in declaration order.
    """
    lines: list[str] = []
    for group in process.predecessors:
        if group:
            lines.append(" or ".join(member.name for member in group))
        else:
            lines.append("(empty group)")
    return lines


# ── Editing operations (context menu) ────────────────────────────────────────


def add_successor(
    state_model, process_name: str, successor_name: str
) -> tuple[str, bool]:
    """Add a successor to a process.

    Args:
        state_model: StateModel holding the processes.
        process_name: Name of the process that gets a new successor.
        successor_name: Name of the process that becomes the successor.

    Returns:
        ``(message, changed)`` — ``changed`` is ``False`` when the source
        or target was missing or the edge already existed; the message is
        shown via ``mg-ma-msg``.
    """
    process = find_process(state_model, process_name)
    target = find_process(state_model, successor_name)
    if process is None or target is None:
        return (f"Process not found: {process_name or successor_name}", False)
    if target in process.successors:
        return (f"{target.name} is already a successor of {process.name}", False)
    process.add_successor(target)
    return (f"Added successor {target.name} to {process.name}", True)


def delete_successor(
    state_model, process_name: str, successor_name: str
) -> tuple[str, bool]:
    """Remove a successor from a process.

    Args:
        state_model: StateModel holding the processes.
        process_name: Name of the process that loses a successor.
        successor_name: Name of the successor to remove.

    Returns:
        ``(message, changed)`` — ``changed`` is ``False`` when the source
        or target was missing or the edge did not exist.
    """
    process = find_process(state_model, process_name)
    target = find_process(state_model, successor_name)
    if process is None or target is None:
        return (f"Process not found: {process_name or successor_name}", False)
    if target not in process.successors:
        return (f"{target.name} is not a successor of {process.name}", False)
    process.successors.remove(target)
    return (f"Removed successor {target.name} from {process.name}", True)


def add_predecessor_group(
    state_model, process_name: str, member_names: list[str] | None
) -> tuple[str, bool]:
    """Add a predecessor alternative group to a process.

    An empty member list creates an empty group (plan decision 1) — valid
    and skipped by ``possible_to_execute``.

    Args:
        state_model: StateModel holding the processes.
        process_name: Name of the process that gets a new group.
        member_names: Names of the alternative predecessors; may be empty.

    Returns:
        ``(message, changed)`` — ``changed`` is ``False`` when the
        process was missing. Unknown member names are reported in the
        message and skip the operation.
    """
    process = find_process(state_model, process_name)
    if process is None:
        return (f"Process not found: {process_name}", False)

    members: list[ValueAddedProcess] = []
    for member_name in member_names or []:
        member = find_process(state_model, member_name)
        if member is None:
            return (f"Process not found: {member_name}", False)
        members.append(member)

    process.predecessors.append(tuple(members))
    group_text = " or ".join(m.name for m in members) if members else "(empty group)"
    return (f"Added predecessor group ({group_text}) to {process.name}", True)


def delete_predecessor_group(
    state_model, process_name: str, group_index: int
) -> tuple[str, bool]:
    """Remove a whole predecessor group by position.

    Args:
        state_model: StateModel holding the processes.
        process_name: Name of the process that loses a group.
        group_index: Position of the group in ``predecessors`` (0-based).

    Returns:
        ``(message, changed)`` — ``changed`` is ``False`` when the
        process or group index was invalid.
    """
    process = find_process(state_model, process_name)
    if process is None:
        return (f"Process not found: {process_name}", False)
    if not 0 <= group_index < len(process.predecessors):
        return (f"Group {group_index} not found for {process.name}", False)

    deleted = process.predecessors.pop(group_index)
    group_text = (
        " or ".join(member.name for member in deleted) if deleted else "(empty group)"
    )
    return (f"Removed predecessor group ({group_text}) from {process.name}", True)


def add_predecessor_to_group(
    state_model, process_name: str, group_index: int, member_name: str
) -> tuple[str, bool]:
    """Add one process as an alternative to an existing predecessor group.

    Adding a name that is already a member of the group is a no-op
    reported as unchanged; adding the process itself is rejected.

    Args:
        state_model: StateModel holding the processes.
        process_name: Name of the process whose group gains a member.
        group_index: Position of the target group (0-based).
        member_name: Name of the alternative predecessor to add.

    Returns:
        ``(message, changed)`` — ``changed`` is ``False`` when the
        process, group or member was missing or invalid.
    """
    process = find_process(state_model, process_name)
    if process is None:
        return (f"Process not found: {process_name}", False)
    if not 0 <= group_index < len(process.predecessors):
        return (f"Group {group_index} not found for {process.name}", False)
    member = find_process(state_model, member_name)
    if member is None:
        return (f"Process not found: {member_name}", False)
    if member is process:
        return (f"{process.name} cannot be its own predecessor", False)

    group = process.predecessors[group_index]
    if member in group:
        return (f"{member.name} is already in group {group_index}", False)

    process.predecessors[group_index] = (*group, member)
    return (f"Added {member.name} to predecessor group {group_index}", True)


def remove_predecessor_from_group(
    state_model, process_name: str, group_index: int, member_name: str
) -> tuple[str, bool]:
    """Remove one member from a predecessor group.

    Removing the last member keeps the (then empty) group — only
    *delete predecessor group* removes a group entirely (plan decision 1).

    Args:
        state_model: StateModel holding the processes.
        process_name: Name of the process whose group loses a member.
        group_index: Position of the target group (0-based).
        member_name: Name of the member to remove.

    Returns:
        ``(message, changed)`` — ``changed`` is ``False`` when the
        process, group or member was missing or not a member.
    """
    process = find_process(state_model, process_name)
    if process is None:
        return (f"Process not found: {process_name}", False)
    if not 0 <= group_index < len(process.predecessors):
        return (f"Group {group_index} not found for {process.name}", False)
    group = process.predecessors[group_index]
    member = find_process(state_model, member_name)
    if member is None or member not in group:
        return (f"{member_name} is not in group {group_index}", False)

    process.predecessors[group_index] = tuple(m for m in group if m is not member)
    return (f"Removed {member.name} from predecessor group {group_index}", True)


CONTEXT_MENU_OPERATIONS = (
    "add_successor",
    "delete_successor",
    "add_predecessor_group",
    "delete_predecessor_group",
    "add_predecessor_to_group",
    "remove_predecessor_from_group",
)
