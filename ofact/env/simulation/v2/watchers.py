# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the WatcherIndex: blocked process executions waiting on one gate each.

A blocked process execution waits on exactly the gate that blocked it; it is
looked at again only when that gate is released (no polling, ADR 0020 section 3).

Example:
    watchers = WatcherIndex()
    watchers.register(("resource", agv), process_execution, priority=(planned_start, 7))
    next_waiter = watchers.pop(("resource", agv))
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

import heapq
from itertools import count
from typing import Hashable, Optional

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports


class WatcherIndex:
    """Gate key -> priority heap of waiting process executions."""

    __slots__ = ("_heaps", "_key_of", "_sequence")

    def __init__(self) -> None:
        self._heaps: dict[Hashable, list] = {}
        self._key_of: dict[object, Hashable] = {}
        self._sequence = count()

    def register(
        self, key: Hashable, process_execution: object, priority: tuple
    ) -> None:
        """Let a process execution wait on ``key``; an earlier wait is replaced.

        Args:
            key: watch key of the blocking gate.
            process_execution: the waiting process execution.
            priority: lower is woken first, e.g. (planned start, submission sequence).
        """
        self._key_of[process_execution] = key
        entry = (priority, next(self._sequence), process_execution)
        heapq.heappush(self._heaps.setdefault(key, []), entry)

    def unregister(self, process_execution: object) -> None:
        """Stop waiting (started elsewhere, cancelled or expired); removed lazily."""
        self._key_of.pop(process_execution, None)

    def waiting_on(self, process_execution: object) -> Optional[Hashable]:
        """Return the key the process execution waits on, if any."""
        return self._key_of.get(process_execution)

    def pop(self, key: Hashable) -> Optional[object]:
        """Remove and return the highest-priority process execution waiting on ``key``."""
        heap = self._heaps.get(key)
        while heap:
            _, _, process_execution = heapq.heappop(heap)
            if self._key_of.get(process_execution) == key:
                del self._key_of[process_execution]
                return process_execution
        self._heaps.pop(key, None)
        return None

    def __len__(self) -> int:
        """Number of waiting process executions."""
        return len(self._key_of)
