"""
Fixed execution order per resource, established at plan loading time.
The order never changes once set. Only completion status is tracked.
"""

from __future__ import annotations

from bisect import bisect_left
from datetime import datetime
from typing import TYPE_CHECKING, Optional, List, Dict, Set, Tuple

if TYPE_CHECKING:
    from ofact.twin.state_model.processes import ProcessExecution


class ResourceExecutionOrder:
    """
    Maintains the fixed execution order for a single resource (or resource group
    identified by a AvailabilityPlan key).

    PEs are sorted by (plan_start_time, insertion_counter) to guarantee a stable,
    deterministic order even when multiple PEs share the same start time.
    """

    def __init__(self):
        self._ordered_plan_pes: List[ProcessExecution] = []
        self._insertion_counter: int = 0
        self._sort_keys: Dict[ProcessExecution, Tuple[datetime, int]] = {}
        self._completed: Set[ProcessExecution] = set()

    def add_plan_pe(self, process_execution: ProcessExecution, start_time: datetime):
        """
        Add a PLAN PE at the correct position based on its plan start time.
        Insertion counter serves as tiebreaker for identical start times.
        """
        if process_execution in self._sort_keys:
            return  # already registered

        sort_key = (start_time, self._insertion_counter)
        self._insertion_counter += 1
        self._sort_keys[process_execution] = sort_key

        idx = self._find_insert_position(sort_key)
        self._ordered_plan_pes.insert(idx, process_execution)

    def mark_completed(self, process_execution: ProcessExecution):
        """Mark a PLAN PE as completed (its ACTUAL has finished)."""
        self._completed.add(process_execution)

    def is_completed(self, process_execution: ProcessExecution) -> bool:
        return process_execution in self._completed

    def get_pending_predecessors(
        self, process_execution: ProcessExecution
    ) -> List[ProcessExecution]:
        """Return all PEs before this one that have NOT been completed yet."""
        try:
            idx = self._ordered_plan_pes.index(process_execution)
        except ValueError:
            return []

        pending = []
        for i in range(idx):
            pred = self._ordered_plan_pes[i]
            if pred not in self._completed:
                pending.append(pred)
        return pending

    def get_direct_predecessor(
        self, process_execution: ProcessExecution
    ) -> Optional[ProcessExecution]:
        """Return the PE directly before this one in execution order."""
        try:
            idx = self._ordered_plan_pes.index(process_execution)
            return self._ordered_plan_pes[idx - 1] if idx > 0 else None
        except ValueError:
            return None

    def get_direct_successor(
        self, process_execution: ProcessExecution
    ) -> Optional[ProcessExecution]:
        """Return the PE directly after this one in execution order."""
        try:
            idx = self._ordered_plan_pes.index(process_execution)
            return (
                self._ordered_plan_pes[idx + 1]
                if idx < len(self._ordered_plan_pes) - 1
                else None
            )
        except ValueError:
            return None

    def is_next_in_line(self, process_execution: ProcessExecution) -> bool:
        """Check if all predecessors in this resource order are completed."""
        try:
            idx = self._ordered_plan_pes.index(process_execution)
        except ValueError:
            return True

        for i in range(idx):
            if self._ordered_plan_pes[i] not in self._completed:
                return False
        return True

    def remove_pe(self, process_execution: ProcessExecution):
        """Remove PE entirely (e.g. cancelled)."""
        if process_execution in self._sort_keys:
            self._ordered_plan_pes.remove(process_execution)
            del self._sort_keys[process_execution]
            self._completed.discard(process_execution)

    def _find_insert_position(self, sort_key: Tuple[datetime, int]) -> int:
        """Binary search for insertion point."""
        keys = [self._sort_keys[pe] for pe in self._ordered_plan_pes]
        return bisect_left(keys, sort_key)

    def __repr__(self):
        lines = []
        for i, pe in enumerate(self._ordered_plan_pes):
            status = "DONE" if pe in self._completed else "PENDING"
            lines.append(
                f"  [{i}] {pe.get_process_name()} (id={pe.identification}) [{status}]"
            )
        return f"ResourceExecutionOrder(\n" + "\n".join(lines) + "\n)"
