"""
#############################################################
This program and the accompanying materials are made available under the
terms of the Apache License, Version 2.0 which is available at
https://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
License for the specific language governing permissions and limitations
under the License.

SPDX-License-Identifier: Apache-2.0
This file was developed with AI assistance.
#############################################################
"""

import logging
import warnings
from typing import Optional

import pandas as pd

from ofact.env.data_integration.refinement_and_update.static_model_update.single_model_update import (
    ProcessSubModelUpdate,
)
from ofact.twin.state_model.processes import ValueAddedProcess

logger = logging.getLogger(__name__)


def _resolve_process(process_map, key):
    """Resolve a DFG key to a Process via the state-model map; warn on miss."""
    process = process_map.get(key)
    if process is None:
        warnings.warn(
            f"Predecessor/successor '{key}' not found in the state model "
            "(left out)."
        )
    return process


def _rename_repeated_activities(df: "pd.DataFrame") -> "pd.DataFrame":
    """Suffix repeated activities within a case: second run "a" -> "a_1".

    A repeated execution of the same Process in one case is a loop iteration;
    without the suffix its DFG edges merge with the first run's edges and can
    build cycles. The first execution keeps its name so it still resolves to
    the Process; the suffixed keys are left out (with a warning) later.

    Args:
        df: Frame with the columns "case_id" and "activity", one row per
            event, already in case order (not yet time-sorted).

    Returns:
        A copy with suffixed "activity" values, sorted stable per case.
    """

    def _suffix_case(group: "pd.Series") -> "pd.Series":
        seen: dict[str, int] = {}
        labels = []
        for activity in group:
            if activity in seen:
                seen[activity] += 1
                labels.append(f"{activity}_{seen[activity]}")
            else:
                seen[activity] = 0
                labels.append(activity)
        return pd.Series(labels, index=group.index)

    df = df.sort_values(["case_id", "timestamp"], kind="stable")
    renamed = df.groupby("case_id", group_keys=False)["activity"].apply(_suffix_case)
    df = df.copy()
    df["activity"] = renamed.sort_index()
    return df


def _find_cycle(
    edges: dict[tuple[str, str], int],
) -> Optional[list[tuple[str, str]]]:
    """Find one cycle in the graph, as a list of its edges.

    Args:
        edges: {(source, target): count} of the transition graph.

    Returns:
        The edges of one cycle, or None if the graph is acyclic.
    """

    adjacency: dict[str, list[str]] = {}
    for source, target in edges:
        adjacency.setdefault(source, []).append(target)

    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {}
    stack: list[str] = []
    on_stack: dict[str, int] = {}

    def visit(node: str) -> Optional[list[tuple[str, str]]]:
        color[node] = GRAY
        on_stack[node] = len(stack)
        stack.append(node)
        for neighbor in adjacency.get(node, []):
            state = color.get(neighbor, WHITE)
            if state == GRAY:
                start = on_stack[neighbor]
                path = stack[start:]
                return [(path[i], path[i + 1]) for i in range(len(path) - 1)] + [
                    (path[-1], path[0])
                ]
            if state == WHITE:
                cycle = visit(neighbor)
                if cycle is not None:
                    return cycle
        stack.pop()
        on_stack.pop(node, None)
        color[node] = BLACK
        return None

    for node in list(adjacency):
        if color.get(node, 0) == WHITE:
            cycle = visit(node)
            if cycle is not None:
                return cycle
    return None


def _break_cycles(
    edges: dict[tuple[str, str], int],
    first_activities: Optional[dict[str, int]] = None,
) -> dict[tuple[str, str], int]:
    """Break every cycle by removing its weakest edge, and log each removal.

    A cycle means the cases disagree on the order of its processes (often
    parallel work serialized by timestamps). Each removal drops the least
    supported transition of the cycle; ties are broken for the edge whose
    source starts fewer cases.

    Args:
        edges: {(source, target): count} of the transition graph; not mutated.
        first_activities: {activity: case start count}, for the tie-break;
            None disables it.

    Returns:
        The cleaned edges.
    """
    first_activities = first_activities or {}
    edges = dict(edges)
    while True:
        cycle = _find_cycle(edges)
        if cycle is None:
            return edges

        def rank(edge: tuple[str, str]) -> tuple[int, int]:
            source, target = edge
            # tie-break as the pair filter above: the transition whose source
            # starts fewer cases than its target is the spurious one
            return (
                edges[edge],
                first_activities.get(source, 0) - first_activities.get(target, 0),
            )

        weakest = min(cycle, key=rank)
        count = edges.pop(weakest)
        source, target = weakest
        logger.info(
            "Process cycle %s: transition '%s' -> '%s' removed "
            "(%s case transition(s), weakest of the cycle)",
            " -> ".join(source for source, _ in cycle) + f" -> {source}",
            source,
            target,
            count,
        )


class ProcessModelUpdate(ProcessSubModelUpdate):
    def __init__(self, object_cache):
        self._object_cache = object_cache

    def _build_dfg(self, df_pairs):
        """
        Variant 1: Simple Directly Follows Graph (DFG) – count all direct transitions.
        Returns: dict { (source, target): count }
        """
        dfg = (
            df_pairs.groupby(["activity", "next_activity"])
            .size()
            .reset_index(name="count")
        )
        return {
            (row["activity"], row["next_activity"]): row["count"]
            for _, row in dfg.iterrows()
        }

    def _discover_predecessor_successor_map(
        self, process_executions_plan, use_simple_dfg=False
    ):
        # Build DataFrame from process executions
        if not process_executions_plan:
            return {}

        df = pd.DataFrame(
            [
                {
                    "case_id": pe.order.identification,
                    "activity": pe.process.get_static_model_id()[1:],
                    "timestamp": pe.executed_start_time,
                }
                for pe in process_executions_plan
            ]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        # df.to_excel("check.xlsx", index=False)

        # repeated executions of one Process in a case get a suffix (_1, _2, ...)
        # so their DFG edges cannot merge with the first run's edges into a cycle
        df = _rename_repeated_activities(df)

        # Sort by case and time, then shift to get next activity
        df = df.sort_values(["case_id", "timestamp"])
        df["next_activity"] = df.groupby("case_id")["activity"].shift(-1)

        # Drop last event per case (no successor)
        df_pairs = df.dropna(subset=["next_activity"])

        # Remove self-transitions
        df_pairs = df_pairs[df_pairs["activity"] != df_pairs["next_activity"]]

        # --- Variantenauswahl ---
        if use_simple_dfg:
            # Variante 1: Einfacher DFG ohne Artefakt-Filterung
            dfg = self._build_dfg(df_pairs)
            dfg = _break_cycles(dfg)
            predecessor_successor_map = {}
            for source, target in dfg:
                predecessor_successor_map.setdefault(
                    source, {"predecessors": set(), "successors": set()}
                )
                predecessor_successor_map.setdefault(
                    target, {"predecessors": set(), "successors": set()}
                )
                predecessor_successor_map[source]["successors"].add(target)
                if source != target:
                    predecessor_successor_map[target]["predecessors"].add(source)
            return predecessor_successor_map

        # Variante 2: Erweiterter DFG mit Artefakt-Filterung (deine Logik)
        first_activities = (
            df.groupby("case_id")["activity"].first().value_counts().to_dict()
        )

        transition_counts = (
            df_pairs.groupby(["activity", "next_activity"])
            .size()
            .reset_index(name="count")
        )

        pairs_to_remove = set()
        for _, row in transition_counts.iterrows():
            source, target, count_fwd = (
                row["activity"],
                row["next_activity"],
                row["count"],
            )

            reverse = transition_counts[
                (transition_counts["activity"] == target)
                & (transition_counts["next_activity"] == source)
            ]

            if not reverse.empty:
                count_bwd = reverse.iloc[0]["count"]

                if count_fwd < count_bwd:
                    pairs_to_remove.add((source, target))
                elif count_fwd == count_bwd:
                    start_count_source = first_activities.get(source, 0)
                    start_count_target = first_activities.get(target, 0)
                    if start_count_source < start_count_target:
                        pairs_to_remove.add((source, target))

        df_pairs = df_pairs[
            ~df_pairs.apply(
                lambda r: (r["activity"], r["next_activity"]) in pairs_to_remove, axis=1
            )
        ]

        transition_edges = (
            df_pairs.groupby(["activity", "next_activity"]).size().to_dict()
        )
        transition_edges = _break_cycles(transition_edges, first_activities)

        predecessor_successor_map = {}
        for (source, target), _count in transition_edges.items():
            predecessor_successor_map.setdefault(
                source, {"predecessors": set(), "successors": set()}
            )
            predecessor_successor_map.setdefault(
                target, {"predecessors": set(), "successors": set()}
            )
            predecessor_successor_map[source]["successors"].add(target)
            if source != target:
                predecessor_successor_map[target]["predecessors"].add(source)

        return predecessor_successor_map

    def create_model(self, process_executions_plan, state_model, use_simple_dfg=False):

        predecessor_successor_map = self._discover_predecessor_successor_map(
            list(set(process_executions_plan)), use_simple_dfg=use_simple_dfg
        )

        all_processes = state_model.get_all_processes()

        process_map = {
            process.get_static_model_id()[1:]: process for process in all_processes
        }

        for process in all_processes:
            if not isinstance(process, ValueAddedProcess):
                continue
            if process.get_static_model_id()[1:] not in predecessor_successor_map:
                continue

            relations = predecessor_successor_map[process.get_static_model_id()[1:]]

            # keys without a Process (e.g. repeated runs "a_1") are left out
            predecessors = [
                _resolve_process(process_map, predecessor)
                for predecessor in relations["predecessors"]
            ]
            successors = [
                _resolve_process(process_map, successor)
                for successor in relations["successors"]
            ]
            process.predecessors = [(p,) for p in predecessors if p is not None]
            process.successors = [s for s in successors if s is not None]

    def update_model(self, process_executions_plan, state_model):
        pass
