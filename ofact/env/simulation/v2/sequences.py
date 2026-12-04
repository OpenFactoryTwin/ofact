# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file holds the planned order per entity — the predecessor graph (ADR 0020 section 3a).

Example:
    sequences = EntitySequences()
    sequences.insert(agv, handle, priority=(planned_start, 3))
    if sequences.is_head(agv, handle):
        ...
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from typing import Callable, Hashable

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports


class EntitySequences:
    """Ordered admitted plan-PEs per entity.

    Args:
        is_started: tells whether a member already started (new members are
            never inserted before a started one).
    """

    __slots__ = ("_members", "_priority", "_is_started")

    def __init__(self, is_started: Callable[[object], bool]) -> None:
        self._members: dict[Hashable, list] = {}
        self._priority: dict[object, tuple] = {}
        self._is_started = is_started

    def insert(self, entity: Hashable, member: object, priority: tuple) -> None:
        """Insert a member by priority, behind every started member."""
        self._priority.setdefault(member, priority)
        members = self._members.setdefault(entity, [])
        position = len(members)
        for index, other in enumerate(members):
            if not self._is_started(other) and priority < self._priority[other]:
                position = index
                break
        members.insert(position, member)

    def replace(self, entity: Hashable, old: object, new: object) -> bool:
        """Let ``new`` take the position of ``old``; return False if ``old`` is absent."""
        members = self._members.get(entity, [])
        if old not in members:
            return False
        members[members.index(old)] = new
        self._priority[new] = self._priority.get(old, self._priority.get(new))
        return True

    def remove(self, entity: Hashable, member: object) -> bool:
        """Remove a member; return True if the head changed."""
        members = self._members.get(entity)
        if not members or member not in members:
            return False
        was_head = members[0] is member
        members.remove(member)
        if not members:
            del self._members[entity]
        return was_head

    def is_head(self, entity: Hashable, member: object) -> bool:
        """Return True if no other member precedes ``member`` on the entity."""
        members = self._members.get(entity)
        return bool(members) and members[0] is member

    def has_predecessor(self, entity: Hashable, member: object) -> bool:
        """Return True if another member precedes ``member`` on the entity."""
        members = self._members.get(entity)
        return bool(members) and member in members and members[0] is not member

    def members(self, entity: Hashable) -> list:
        """Return the members of the entity in order (copy)."""
        return list(self._members.get(entity, ()))

    def forget(self, member: object) -> None:
        """Drop the stored priority of a member that left all sequences."""
        self._priority.pop(member, None)
