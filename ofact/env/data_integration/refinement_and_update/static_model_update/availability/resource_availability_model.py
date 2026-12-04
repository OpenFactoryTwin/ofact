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

This file is the resource availability model update of the data integration pipeline.

Block-merging mirrors the notebook logic (Arbeitsplan (1).ipynb):
    sort by start
    prev_end  = df["end"].shift()
    new_block = prev_end.isna() | (start - prev_end > gap)
    block_id  = new_block.cumsum()
    agg: start=min, end=max, operations=size

Usage example:
    update = ResourceAvailabilityModelUpdate(availability_overrides_path=artifact_path)
    for resource, process_executions in resource_process_executions.items():
        update.create_model(resource, process_executions, state_model)
"""

# This file was developed with AI assistance.

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import pandas as pd

from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
    characterize_availability,
    load_availability_overrides,
    save_blocks,
    save_characteristics,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.mode import (
    AvailabilityModeDecision,
    MODE_SINGLE,
    MODE_SKIPPED,
    MODE_WEEK,
    save_mode_proposals,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.schedule_export import (
    derive_single_slots,
    derive_weekday_slots,
    export_schedule_file,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.single_model_update import (
    StaticModelUpdate,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.processes import ProcessExecution
    from ofact.twin.state_model.model import StateModel


def _merge_availability_blocks(
    df: pd.DataFrame, max_gap_minutes: int = 5
) -> list[dict]:
    """
    Merges consecutive process execution intervals into availability blocks.

    A new block starts on the first entry, or when the idle gap to the
    previous end exceeds max_gap_minutes.
    """
    if df.empty:
        return []

    gap = pd.Timedelta(minutes=max_gap_minutes)
    df = df.sort_values("start").reset_index(drop=True)

    prev_end = df["end"].shift()
    new_block = prev_end.isna() | ((df["start"] - prev_end) > gap)
    df["_block_id"] = new_block.cumsum()

    return sorted(
        [
            {
                "start": group["start"].min(),
                "end": group["end"].max(),
                "operations": len(group),
            }
            for _bid, group in df.groupby("_block_id", sort=False)
        ],
        key=lambda b: b["start"],
    )


class ResourceAvailabilityModelUpdate(StaticModelUpdate):
    """
    Derives shift-like availability blocks for resources that work in blocks.

    The decision whether a resource is "planned" is made *locally* from its own
    execution data via a density heuristic – no type checks, no external filter,
    no main_resource. An availability plan is only meaningful for resources that
    execute many processes back-to-back; passive resources such as storage places
    fragment into isolated single-operation blocks and are skipped. The caller
    simply loops over all resources.

    create_model computes the blocks and records their characteristics and the
    derived availability mode in the review artifact (when a path is configured,
    ADR 0045). It does not write availability itself yet — the schedule export of
    ADR 0045 (E-026, T-0246) is the write path.

    Parameters
    ----------
    max_gap_minutes : int
        Idle gap threshold in minutes before opening a new block. Default: 5
        (mirrors the notebook's max_gap_min).
    min_process_executions : int
        Minimum number of valid executions required to infer shifts at all.
        Default: 5.
    min_operations_per_block : float
        Average operations per merged block required to treat the resource as
        schedulable. Resources that mostly produce isolated single-operation
        blocks (e.g. storage places) fall below this and are skipped.
        Default: 2.0.
    availability_overrides_path : Path, optional
        Artifact path beside the pipeline spec. When set, the characteristics and the
        derived mode of every characterized resource are persisted there; reviewed
        overrides win over the computed proposal. None keeps the pipeline behaviour
        unchanged.
    schedule_export_path : Path, optional
        Path of the derived schedule file (ADR 0045, `schedule_derived_from_executions.xlsx`
        in the project's resource-model directory). When set, create_model collects the
        decided availability per resource and `export_derived_schedule()` — called once by
        the orchestrator after all resources — writes the file in the `schedule_s1` layout.
        None keeps the pipeline behaviour unchanged.
    slot_minutes : int
        Slot grid of the schedule export. Default: 15 (schedule file convention).
    availability_mode_decision : AvailabilityModeDecision, optional
        The mode decision with its thresholds (ADR 0045). Defaults to a new instance
        of the class attribute `availability_mode_decision_class`.
    """

    availability_mode_decision_class = AvailabilityModeDecision

    def __init__(
        self,
        max_gap_minutes: int = 5,
        min_process_executions: int = 5,
        min_operations_per_block: float = 2.0,
        availability_overrides_path: Optional[Path] = None,
        schedule_export_path: Optional[Path] = None,
        slot_minutes: int = 15,
        availability_mode_decision: AvailabilityModeDecision = None,
    ):
        self.max_gap_minutes = max_gap_minutes
        self.min_process_executions = min_process_executions
        self.min_operations_per_block = min_operations_per_block
        self.availability_overrides_path = availability_overrides_path
        self.schedule_export_path = schedule_export_path
        self.slot_minutes = slot_minutes
        self.availability_mode_decision = (
            availability_mode_decision or type(self).availability_mode_decision_class()
        )
        self._schedule_entries: dict[str, tuple] = {}

    def _is_schedulable(self, blocks: list[dict]) -> bool:
        """
        Data-driven schedulability check based on block density.

        Planned resources bundle many operations into few coherent blocks
        (high operations/block). Passive resources scatter into many
        singleton blocks (low operations/block).

        Override this method to plug in a different heuristic (or a
        type-/marker-based rule) without touching create_model().
        """
        total_operations = sum(b["operations"] for b in blocks)
        if total_operations < self.min_process_executions:
            return False

        avg_operations_per_block = total_operations / len(blocks)
        return avg_operations_per_block >= self.min_operations_per_block

    def create_model(
        self,
        resource,
        process_executions: list[ProcessExecution],
        state_model: StateModel,
    ):
        """
        Merges the executed intervals of one resource into availability blocks.

        The merged blocks and their characteristics are recorded in the review
        artifact and the decided availability is collected for the derived
        schedule file (both when the respective path is configured, ADR 0045).
        No availability is written to the StateModel — the simulation consumes
        the exported schedule file through the existing apply chain. Resources
        without coherent blocks according to _is_schedulable() – e.g. storage
        places – receive no availability plan.

        Block structure:
            {"start": datetime, "end": datetime, "operations": int}
        """
        records = [
            {"start": pe.executed_start_time, "end": pe.executed_end_time}
            for pe in process_executions
            if pe.executed_start_time is not None and pe.executed_end_time is not None
        ]

        if not records:
            return

        df = pd.DataFrame(records)
        df["start"] = pd.to_datetime(df["start"])
        df["end"] = pd.to_datetime(df["end"])

        blocks = _merge_availability_blocks(df, self.max_gap_minutes)
        schedulable = self._is_schedulable(blocks)

        if (
            self.availability_overrides_path is None
            and self.schedule_export_path is None
        ):
            return  # legacy behaviour: nothing configured, nothing recorded

        characteristics = characterize_availability(blocks)

        if self.availability_overrides_path is not None:
            save_characteristics(
                self.availability_overrides_path, {resource.name: characteristics}
            )
            # serialized blocks feed the review panel's Gantt view (ADR 0045)
            save_blocks(self.availability_overrides_path, {resource.name: blocks})

        # precedence (ADR 0045): a reviewed override wins over everything —
        # including the density floor (the user decided to trust the mode);
        # without a review, the density floor skips passive resources
        override = None
        if self.availability_overrides_path is not None:
            artifact = load_availability_overrides(self.availability_overrides_path)
            overrides = artifact.get("overrides") or {}
            override = overrides.get(resource.name)

        if override in (MODE_WEEK, MODE_SINGLE, MODE_SKIPPED):
            mode = override
        else:
            mode = (
                MODE_SKIPPED
                if not schedulable
                else self.availability_mode_decision.decide(characteristics)
            )

        if self.availability_overrides_path is not None:
            save_mode_proposals(
                self.availability_overrides_path,
                {resource.name: {"mode": mode}},
            )

        # collect the decided availability for the schedule export; skipped
        # resources (decided or reviewed) stay without an entry (ADR 0045: no
        # fallback write)
        if (
            self.schedule_export_path is not None
            and schedulable
            and mode != MODE_SKIPPED
        ):
            if mode == MODE_WEEK:
                payload = derive_weekday_slots(blocks, self.slot_minutes)
            elif mode == MODE_SINGLE:
                payload = derive_single_slots(blocks, self.slot_minutes)
            else:
                payload = None
            if payload:
                self._schedule_entries[resource.name] = (mode, payload)

    def export_derived_schedule(self) -> Optional[Path]:
        """Write the collected availability as the derived schedule file (ADR 0045).

        Called once by the orchestrator after all resources were processed.
        Returns the written path or None when nothing is exportable.
        """
        if self.schedule_export_path is None or not self._schedule_entries:
            return None
        path = export_schedule_file(
            self.schedule_export_path,
            self._schedule_entries,
            slot_minutes=self.slot_minutes,
        )
        self._schedule_entries = {}
        return path

    def update_model(self, resource, process_executions, state_model):
        raise NotImplementedError
