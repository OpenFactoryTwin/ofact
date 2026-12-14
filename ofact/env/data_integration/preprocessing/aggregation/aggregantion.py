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
#############################################################

Aggregator Module
=================

Post-Preprocessing aggregation step between Preprocessing and
Generation / Integration.

Pipeline:  Preprocessing  →  Aggregator  →  Generation / Integration

Steps
-----
1. check_execution_columns
       Which sources carry EXECUTION-class (``ProcessExecution'``) columns?

2. check_identification_overlaps
       Detect cross-source links: source A has a mapping with
       ``identification = X``; source B has ``reference_identification = X``.
       Only explicitly configured ``reference_identification`` values are
       examined to avoid accidental matches with auto-incremented IDs.

3. aggregate
       Build JoinPlans from detected links and execute them.
       Each "referencing" (fact) source is enriched with columns from the
       "referenced" (dimension) source via pandas merge.

Design decisions — configurable at construction time
-----------------------------------------------------
how : {"left", "inner", "outer", "right"}   default "left"
    ┌──────────┬──────────────────────────────────────────────────────────────┐
    │ "left"   │ Keep ALL fact rows; unmatched rows receive NaN for dimension │
    │          │ columns.  Recommended — no execution events are lost.        │
    ├──────────┼──────────────────────────────────────────────────────────────┤
    │ "inner"  │ Keep only rows that have a match in BOTH sources.            │
    │          │ Use when every fact row is guaranteed to have a reference.   │
    ├──────────┼──────────────────────────────────────────────────────────────┤
    │ "outer"  │ Keep all rows from both sources (full outer join).           │
    ├──────────┼──────────────────────────────────────────────────────────────┤
    │ "right"  │ Keep all rows from the dimension source.                     │
    └──────────┴──────────────────────────────────────────────────────────────┘

conflict_resolution : {"right_wins", "left_wins"}   default "right_wins"
    When both DataFrames share a column name:
    • "right_wins" → fact source value is kept; dimension copy gets "_ref".
    • "left_wins"  → dimension value is kept; fact copy gets "_ref".

drop_redundant_key : bool   default True
    After the merge, the dimension join-key column is identical to the fact
    join-key column.  If True, it is dropped from the result.

deduplicate_on_right_key : bool   default False
    If the dimension source has duplicate key values, the merge fans out rows.
    True  → deduplicate the dimension side before merging (keep first match).
    False → keep all matches (row count may grow).
"""

# This file was developed with AI assistance.

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import pandas as pd

from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardClasses,
)

if TYPE_CHECKING:
    from ofact.env.data_integration.preprocessing.data_entry_mapping import (
        DataEntryMapping,
    )
    from ofact.env.data_integration.preprocessing.main import SourceDataProcessing

logger = logging.getLogger(__name__)

# ── EXECUTION-class marker ────────────────────────────────────────────────────
_EXECUTION_CLASS: str = (
    EventLogStandardClasses.PROCESS_EXECUTION.string
)  # "ProcessExecution'"


def _is_execution_mapping(mapping: DataEntryMapping) -> bool:
    """Return True if *mapping* belongs to the EXECUTION class (ProcessExecution')."""
    return mapping.state_model_class == _EXECUTION_CLASS


# ── Join plan data class ──────────────────────────────────────────────────────


@dataclass
class JoinPlan:
    """
    Describes one pandas merge operation between two sources.

    Convention
    ----------
    LEFT  = the "dimension" (referenced) source that owns ``identification = X``.
    RIGHT = the "fact" (referencing) source whose mapping carries
            ``reference_identification = X``.

    Attributes
    ----------
    left_source :
        SourceDataProcessing of the dimension side.
    right_source :
        SourceDataProcessing of the fact side.
    left_col :
        Column name in the left DataFrame used as the join key.
    right_col :
        Column name in the right DataFrame used as the join key.
    shared_id :
        The ``identification`` / ``reference_identification`` integer that
        links both mappings in the configuration.
    """

    left_source: "SourceDataProcessing"
    right_source: "SourceDataProcessing"
    left_col: str
    right_col: str
    shared_id: int

    def __str__(self) -> str:
        return (
            f"'{self.left_source.source_name}'.{self.left_col}"
            f" ←[id={self.shared_id}]→ "
            f"'{self.right_source.source_name}'.{self.right_col}"
        )


# ── Aggregator ────────────────────────────────────────────────────────────────


class Aggregator:
    """
    Post-Preprocessing Aggregator for multiple event-log sources.

    See module docstring for a full description of all design decisions.
    """

    def __init__(
        self,
        source_specific_modules: list["SourceDataProcessing"],
        how: Literal["left", "inner", "outer", "right"] = "left",
        conflict_resolution: Literal["right_wins", "left_wins"] = "right_wins",
        drop_redundant_key: bool = True,
        deduplicate_on_right_key: bool = False,
    ) -> None:
        self._source_modules = source_specific_modules
        self.how = how
        self.conflict_resolution = conflict_resolution
        self.drop_redundant_key = drop_redundant_key
        self.deduplicate_on_right_key = deduplicate_on_right_key

    # ── Step 1: EXECUTION columns ─────────────────────────────────────────────

    def check_execution_columns(
        self,
        sources_preprocessed_event_logs: dict["SourceDataProcessing", pd.DataFrame],
    ) -> dict[str, list[str]]:
        """
        Returns ``{source_name: [exec_col, ...]}`` for every source that
        contains at least one EXECUTION-class column in its preprocessed DataFrame.

        A column qualifies when its DataEntryMapping.state_model_class equals
        ``"ProcessExecution'"`` and the column is present in the DataFrame.
        """
        report: dict[str, list[str]] = {}

        for module, df in sources_preprocessed_event_logs.items():
            exec_cols = [
                m.get_new_column_name()
                for m in (module.data_entry_mapper or [])
                if _is_execution_mapping(m) and m.get_new_column_name() in df.columns
            ]
            if exec_cols:
                report[module.source_name] = exec_cols
                logger.info(
                    "[Aggregator] '%s': %d EXECUTION column(s) → %s",
                    module.source_name,
                    len(exec_cols),
                    exec_cols,
                )
            else:
                logger.info(
                    "[Aggregator] '%s': no EXECUTION columns found.",
                    module.source_name,
                )

        return report

    # ── Step 2: Identification overlaps ──────────────────────────────────────

    def check_identification_overlaps(self) -> dict[tuple[str, str], list[int]]:
        """
        Returns ``{(source_a, source_b): [shared_id, ...]}`` for every
        cross-source identification ↔ reference_identification link.

        Only explicitly set ``reference_identification`` values are processed.
        The ``identification`` side is pre-filtered to the same set to prevent
        false positives from auto-incremented IDs that happen to collide with
        an explicit reference value.
        """
        # Pre-compute the set of IDs that are actually referenced anywhere
        referenced_ids: set[int] = {
            int(m.reference_identification)
            for module in self._source_modules
            for m in (module.data_entry_mapper or [])
            if m.reference_identification is not None
        }

        id_to_sources: dict[int, set[str]] = {}
        ref_to_sources: dict[int, set[str]] = {}

        for module in self._source_modules:
            name = module.source_name
            for m in module.data_entry_mapper or []:
                id_val = m.identification
                if id_val is not None and int(id_val) in referenced_ids:
                    id_to_sources.setdefault(int(id_val), set()).add(name)
                if m.reference_identification is not None:
                    ref_to_sources.setdefault(
                        int(m.reference_identification), set()
                    ).add(name)

        overlaps: dict[tuple[str, str], list[int]] = {}
        for id_val, id_sources in id_to_sources.items():
            if id_val not in ref_to_sources:
                continue
            for src_a in id_sources:
                for src_b in ref_to_sources[id_val]:
                    if src_a == src_b:
                        continue  # intra-source reference → skip
                    key: tuple[str, str] = tuple(sorted([src_a, src_b]))
                    overlaps.setdefault(key, []).append(id_val)

        overlaps = {k: sorted(set(v)) for k, v in overlaps.items()}

        for (src_a, src_b), ids in overlaps.items():
            logger.info(
                "[Aggregator] Overlap '%s' ↔ '%s': shared ID(s) = %s",
                src_a,
                src_b,
                ids,
            )
        if not overlaps:
            logger.info("[Aggregator] No cross-source identification overlaps found.")

        return overlaps

    # ── Step 3: Aggregate ─────────────────────────────────────────────────────

    def aggregate(
        self,
        sources_preprocessed_event_logs: dict["SourceDataProcessing", pd.DataFrame],
    ) -> dict["SourceDataProcessing", pd.DataFrame]:
        """
        Full aggregation pipeline (Steps 1 → 3).

        Steps 1 and 2 run for logging / reporting even when no merge is required.
        The returned dict keeps the same structure as the input: the fact source's
        DataFrame is replaced by the enriched version; the dimension source's
        DataFrame is not modified.
        """
        self.check_execution_columns(sources_preprocessed_event_logs)
        overlaps = self.check_identification_overlaps()

        if not overlaps:
            logger.info("[Aggregator] No merges required — returning input unchanged.")
            return sources_preprocessed_event_logs

        join_plans = self._build_join_plan()
        if not join_plans:
            logger.info(
                "[Aggregator] No executable join plans found — returning input unchanged."
            )
            return sources_preprocessed_event_logs

        return self._perform_merges(sources_preprocessed_event_logs, join_plans)

    # ── Internal: build join plans ────────────────────────────────────────────

    def _build_join_plan(self) -> list[JoinPlan]:
        """
        Creates a JoinPlan for every cross-source identification ↔
        reference_identification pair across all source modules.

        Column names are obtained from DataEntryMapping.get_new_column_name().
        Intra-source references (both sides in the same module) are skipped.

        Multiple plans may target the same (left, right) pair when several
        columns link the same two sources; they are applied sequentially in
        _perform_merges so enrichments accumulate.
        """
        # Only track identification values that are explicitly referenced
        referenced_ids: set[int] = {
            int(m.reference_identification)
            for module in self._source_modules
            for m in (module.data_entry_mapper or [])
            if m.reference_identification is not None
        }

        # identification_value → [(module, mapping), ...]
        id_registry: dict[int, list[tuple]] = {}
        # reference_identification_value → [(module, mapping), ...]
        ref_registry: dict[int, list[tuple]] = {}

        for module in self._source_modules:
            for mapping in module.data_entry_mapper or []:
                id_val = mapping.identification
                if id_val is not None and int(id_val) in referenced_ids:
                    id_registry.setdefault(int(id_val), []).append((module, mapping))
                ref_val = mapping.reference_identification
                if ref_val is not None:
                    ref_registry.setdefault(int(ref_val), []).append((module, mapping))

        plans: list[JoinPlan] = []

        for ref_val, ref_entries in ref_registry.items():
            if ref_val not in id_registry:
                logger.warning(
                    "[Aggregator] reference_identification=%d found in config but no "
                    "matching identification exists in any source — plan skipped.",
                    ref_val,
                )
                continue

            for left_module, left_mapping in id_registry[ref_val]:
                for right_module, right_mapping in ref_entries:
                    if left_module is right_module:
                        continue  # intra-source reference

                    plan = JoinPlan(
                        left_source=left_module,
                        right_source=right_module,
                        left_col=left_mapping.get_new_column_name(),
                        right_col=right_mapping.get_new_column_name(),
                        shared_id=ref_val,
                    )
                    plans.append(plan)
                    logger.debug("[Aggregator] JoinPlan created: %s", plan)

        logger.info("[Aggregator] %d join plan(s) ready for execution.", len(plans))
        return plans

    # ── Internal: merge execution ─────────────────────────────────────────────

    def _perform_merges(
        self,
        sources_preprocessed_event_logs: dict["SourceDataProcessing", pd.DataFrame],
        join_plans: list[JoinPlan],
    ) -> dict["SourceDataProcessing", pd.DataFrame]:
        """
        Applies all JoinPlans sequentially.

        The RIGHT (fact) source's DataFrame is replaced by the enriched result.
        Enrichments accumulate: if multiple plans target the same right source,
        each plan operates on the already-enriched DataFrame from the previous step.
        The LEFT (dimension) source is always read from the current result dict,
        supporting enrichment chains (e.g. C enriches A, then A enriches B).
        """
        result: dict["SourceDataProcessing", pd.DataFrame] = dict(
            sources_preprocessed_event_logs
        )

        for plan in join_plans:
            df_left = result.get(plan.left_source)
            df_right = result.get(plan.right_source)

            # Guard: sources must be present in the event log dict
            if df_left is None:
                logger.warning(
                    "[Aggregator] Left source '%s' not found — skipping: %s",
                    plan.left_source.source_name,
                    plan,
                )
                continue
            if df_right is None:
                logger.warning(
                    "[Aggregator] Right source '%s' not found — skipping: %s",
                    plan.right_source.source_name,
                    plan,
                )
                continue

            # Guard: join-key columns must exist in their respective DataFrames
            if plan.left_col not in df_left.columns:
                logger.warning(
                    "[Aggregator] Left join key '%s' missing in '%s' — skipping: %s",
                    plan.left_col,
                    plan.left_source.source_name,
                    plan,
                )
                continue
            if plan.right_col not in df_right.columns:
                logger.warning(
                    "[Aggregator] Right join key '%s' missing in '%s' — skipping: %s",
                    plan.right_col,
                    plan.right_source.source_name,
                    plan,
                )
                continue

            rows_before = len(df_right)
            cols_before = len(df_right.columns)

            enriched = self._merge_pair(
                df_left, df_right, plan.left_col, plan.right_col
            )
            result[plan.right_source] = enriched

            logger.info(
                "[Aggregator] %s | rows: %d → %d | cols: %d → %d",
                plan,
                rows_before,
                len(enriched),
                cols_before,
                len(enriched.columns),
            )

        return result

    def _merge_pair(
        self,
        df_left: pd.DataFrame,
        df_right: pd.DataFrame,
        left_col: str,
        right_col: str,
    ) -> pd.DataFrame:
        """
        Enriches ``df_right`` (fact) with columns from ``df_left`` (dimension).

        Only columns absent from ``df_right`` are pulled in from ``df_left``
        (plus the join key, which is needed for the merge call and then
        optionally dropped).  Any remaining name collisions are resolved via
        the ``conflict_resolution`` suffix strategy passed to ``pd.merge``.

        Parameters
        ----------
        df_left : pd.DataFrame
            Dimension (referenced) DataFrame.
        df_right : pd.DataFrame
            Fact (referencing) DataFrame — enriched by this call.
        left_col : str
            Join-key column name in ``df_left``.
        right_col : str
            Join-key column name in ``df_right``.

        Returns
        -------
        pd.DataFrame
            Enriched fact DataFrame with a clean integer index.
        """
        # Pandas suffix strategy driven by conflict_resolution setting
        if self.conflict_resolution == "right_wins":
            suffixes = ("_ref", "")  # dimension copy gets "_ref" on name collision
        else:
            suffixes = ("", "_ref")  # fact copy gets "_ref" on name collision

        # Only import columns that are not already present in df_right.
        # The join key is always included so pd.merge can align the rows.
        cols_from_left = [
            c for c in df_left.columns if c not in df_right.columns or c == left_col
        ]
        df_left_slim = df_left[cols_from_left]

        # Optional: prevent row fan-out caused by duplicate dimension-side keys
        if self.deduplicate_on_right_key:
            original_len = len(df_left_slim)
            df_left_slim = df_left_slim.drop_duplicates(subset=[left_col])
            if len(df_left_slim) < original_len:
                logger.debug(
                    "[Aggregator] Deduplicated dimension key '%s': %d → %d rows",
                    left_col,
                    original_len,
                    len(df_left_slim),
                )

        merged = pd.merge(
            df_right,
            df_left_slim,
            left_on=right_col,
            right_on=left_col,
            how=self.how,
            suffixes=suffixes,
        )

        # Drop the redundant dimension join-key column (mirrors the fact key)
        if (
            self.drop_redundant_key
            and left_col != right_col
            and left_col in merged.columns
        ):
            merged = merged.drop(columns=[left_col])

        return merged.reset_index(drop=True)
