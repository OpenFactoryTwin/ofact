# data_integration/pipeline/run.py
# This file was developed with AI assistance.
"""PipelineRun — the single orchestrator: steps, status, interim, resume.

Example: run = create_pipeline_run(mapper, project, PipelineType.MODEL_GENERATION)
         run.load_interim(InterimStage.STANDARDIZATION); run.run_preprocessing_step()
"""

from __future__ import annotations

import logging
import traceback
import warnings
from datetime import datetime
from typing import TYPE_CHECKING, Optional

from ofact.env.data_integration.interim import (
    InterimResultReader,
    InterimResultsConfig,
    InterimResultWriter,
    InterimStage,
    mapper_fingerprint,
    stages_after,
    stages_upto,
)
from ofact.env.data_integration.pipeline_type import PipelineType
from ofact.env.data_integration.preprocessing.classification.subtype_classification import (
    SubtypeClassification,
)
from ofact.env.data_integration.preprocessing.classification.subtype_review import (
    family_overrides,
    load_subtype_overrides,
    proposals_equal,
    save_subtype_overrides,
)
from ofact.env.data_integration.preprocessing.preprocessing.raw_preprocessing import (
    AdapterToRawPreprocessorMapper,
)
from ofact.env.data_integration.refinement_and_update.handling_places import (
    handling_at_other_places,
    warning_text,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
    load_availability_overrides,
    save_review_state,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model import (
    ProcessTimeModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model_review import (
    load_process_time_model_overrides,
    save_review_state as save_process_time_model_review_state,
)
from ofact.env.data_integration.errors import PipelineDataError
from ofact.env.data_integration.preprocessing.standardization.standardization import (
    spec_columns_missing_in_source,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model import (
    entity_types_by_name,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model_review import (
    GROUP_KEYS,
    comparable_groups,
    load_resource_model_overrides,
    save_review_state as save_resource_model_review_state,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.transition_model_review import (
    TRANSITION_KEYS,
    load_transition_model_overrides,
    save_review_state as save_transition_model_review_state,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel

logger = logging.getLogger(__name__)


class StepStatus:
    IDLE = "idle"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"
    SKIPPED = "skipped"
    LOADED = "loaded"  # restored from interim results, not executed
    REVIEW_PENDING = "review-pending"  # subtype review paused the pipeline (ADR 0041)

    # A step in one of these states holds a valid result for downstream steps.
    COMPLETED = (DONE, SKIPPED, LOADED)


class PipelineRun:
    """Step-by-step pipeline execution with status tracking and resume."""

    STEPS = [
        "Adapter",
        "RawPreprocessing",
        "Standardization",
        "Preprocessing",
        "Aggregation",
        "SubtypeReview",
        "ObjectsCollection",
        "StateModelCreation",
        "ProcessModelUpdate",
        "StateModelRefinement",
        "AvailabilityReview",
        "ProcessTimeModelReview",
        "TransitionModelReview",
        "ResourceModelReview",
        "ControlModelCreation",
        "ControlModelUpdate",
        "ValidationAndVerification",
    ]

    # Single source of truth for reset (downstream) and load_interim (upstream).
    _STAGE_BINDING: dict = {
        InterimStage.ADAPTER: ("Adapter", "_raw_event_logs"),
        InterimStage.RAW_PREPROCESSING: (
            "RawPreprocessing",
            "_raw_preprocessed_event_logs",
        ),
        InterimStage.STANDARDIZATION: ("Standardization", "_standardized_event_logs"),
        InterimStage.PREPROCESSING: ("Preprocessing", "_preprocessed_event_logs"),
        InterimStage.AGGREGATION: ("Aggregation", "_aggregated_event_logs"),
    }

    def __init__(
        self,
        pipeline_modules,
        pipeline_type,
        storage_paths: dict | None = None,
        interim_results: InterimResultsConfig | bool = False,
        subtype_overrides_path=None,
        availability_overrides_path=None,
        availability_review_mode=None,
        process_time_model_review_path=None,
        process_time_model_review_mode=None,
        transition_model_review_path=None,
        transition_model_review_mode=None,
        resource_model_review_path=None,
        resource_model_review_mode=None,
    ):
        self.modules = pipeline_modules
        self.pipeline_type = pipeline_type
        self.storage_paths = storage_paths or {}

        # subtype review artifact (ADR 0041); None disables the review step
        self.subtype_overrides_path = subtype_overrides_path

        # availability review artifact + mode (ADR 0045); the mode mirrors the
        # 'Availability Review' key of the pipeline spec: "interactive" pauses
        # the pipeline on a pending review, "auto" approves without pausing,
        # None disables the step
        self.availability_overrides_path = availability_overrides_path
        self.availability_review_mode = availability_review_mode
        # taken before each model update: the review step must be able to tell
        # "changed since the last review" even though the update just rewrote
        # the proposal section of the artifact
        self._availability_reviewed_proposal = None
        self.handling_place_findings: list[dict] = []

        # process time model review artifact + mode (ADR 0048); same mechanics
        # as the availability review ('Process Time Model Review' spec key)
        self.process_time_model_review_path = process_time_model_review_path
        self.process_time_model_review_mode = process_time_model_review_mode
        # taken before each model update, like the availability snapshot above
        self._process_time_model_reviewed_proposal = None

        # transition model review artifact + mode (ADR 0058); same mechanics
        # ('Transition Model Review' spec key)
        self.transition_model_review_path = transition_model_review_path
        self.transition_model_review_mode = transition_model_review_mode
        self._transition_model_reviewed_proposal = None

        # resource model review artifact + mode (ADR 0058), same mechanics
        self.resource_model_review_path = resource_model_review_path
        self.resource_model_review_mode = resource_model_review_mode
        self._resource_model_reviewed_proposal = None

        # mapped spec columns missing in the source data, per source (ADR 0059)
        self._missing_spec_columns: dict[str, tuple[list, list]] = {}

        self.interim_writer = InterimResultWriter(interim_results)
        preprocessing_module = pipeline_modules.get_preprocessing_module()
        if preprocessing_module is not None:
            preprocessing_module.set_interim_writer(self.interim_writer)
            self.interim_writer.set_run_context(
                pipeline_type=getattr(pipeline_type, "name", str(pipeline_type)),
                mapper_fingerprint=mapper_fingerprint(
                    preprocessing_module.source_specific_modules
                ),
            )

        generation_or_integration_module = (
            pipeline_modules.get_generation_or_integration_module()
        )
        if generation_or_integration_module is not None:
            generation_or_integration_module.set_interim_writer(self.interim_writer)

        self._start_datetime = None
        self._end_datetime = None

        self._raw_event_logs: dict | None = None
        self._raw_preprocessed_event_logs: dict | None = None
        self._standardized_event_logs: dict | None = None  # {src: (df, static_refs)}
        self._preprocessed_event_logs: dict | None = None
        self._aggregated_event_logs: dict | None = None
        self._state_model: Optional["StateModel"] = None

        self._status: dict[str, str] = {step: StepStatus.IDLE for step in self.STEPS}
        self._errors: dict[str, str] = {}

    # ── status ────────────────────────────────────────────────────────────────
    @property
    def status(self) -> dict[str, str]:
        return dict(self._status)

    @property
    def state_model(self):
        return self._state_model

    def get_error(self, step: str) -> str | None:
        return self._errors.get(step)

    def reset(self, from_step: str | None = None) -> None:
        """Invalidate `from_step` and everything downstream."""
        index = (
            0
            if from_step is None
            else (self.STEPS.index(from_step) if from_step in self.STEPS else 0)
        )

        for step in self.STEPS[index:]:
            self._status[step] = StepStatus.IDLE
            self._errors.pop(step, None)

        # Cascade-invalidate caches via the shared binding table
        for step, attribute in self._STAGE_BINDING.values():
            if self.STEPS.index(step) >= index:
                setattr(self, attribute, None)

        if index <= self.STEPS.index("StateModelCreation"):
            self._state_model = None

    def _invalidate_downstream(self, completed_step: str) -> None:
        for step in self.STEPS[self.STEPS.index(completed_step) + 1 :]:
            if self._status[step] in StepStatus.COMPLETED:
                self._status[step] = StepStatus.IDLE

    # ── steps ─────────────────────────────────────────────────────────────────
    def _apply_store_flag(self, store_interim_results: bool) -> None:
        """Only enable — never rebuild the writer (keeps run_dir + manifest)."""
        if store_interim_results:
            self.interim_writer.enable(True)

    def run_adapter(
        self,
        start_datetime=None,
        end_datetime=None,
        store_interim_results: bool = False,
    ) -> dict:
        """1/5 – Load raw data from each source adapter."""
        step = "Adapter"
        self._start_datetime = start_datetime
        self._end_datetime = end_datetime
        self.interim_writer.set_run_context(
            start_datetime=start_datetime, end_datetime=end_datetime
        )
        self._status[step] = StepStatus.RUNNING
        try:
            preprocessing = self.modules.get_preprocessing_module()
            self._raw_event_logs = {
                source: preprocessing.sources_adapters[source].get_data(
                    start_datetime, end_datetime
                )
                for source in preprocessing.source_specific_modules
            }
            self._apply_store_flag(store_interim_results)
            self.interim_writer.write_many(
                InterimStage.ADAPTER,
                {source.source_name: df for source, df in self._raw_event_logs.items()},
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(step, f"Loaded {len(self._raw_event_logs)} source(s).")
        except Exception as exc:
            return self._handle_exc(step, exc)

    def run_raw_preprocessing(
        self,
        start_datetime=None,
        end_datetime=None,
        store_interim_results: bool = False,
    ) -> dict:
        """2/5 – Source-specific transforms + datetime row filter."""
        if self._raw_event_logs is None:
            return self._prereq_error("RawPreprocessing", "Adapter")
        step = "RawPreprocessing"
        start = start_datetime or self._start_datetime
        end = end_datetime or self._end_datetime
        self._status[step] = StepStatus.RUNNING
        try:
            preprocessing = self.modules.get_preprocessing_module()
            self._raw_preprocessed_event_logs = {}
            for source, raw_df in self._raw_event_logs.items():
                adapter = preprocessing.sources_adapters[source]
                raw_preprocessor = AdapterToRawPreprocessorMapper.get_preprocessor(
                    adapter
                )
                self._raw_preprocessed_event_logs[source] = raw_preprocessor.preprocess(
                    raw_df=raw_df, start_datetime=start, end_datetime=end
                )
            self._apply_store_flag(store_interim_results)
            self.interim_writer.write_many(
                InterimStage.RAW_PREPROCESSING,
                {
                    source.source_name: df
                    for source, df in self._raw_preprocessed_event_logs.items()
                },
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step,
                f"Raw-preprocessed {len(self._raw_preprocessed_event_logs)} source(s).",
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

    def run_standardization(self, store_interim_results: bool = False) -> dict:
        """3/5 – Rename columns to the internal event-log schema."""
        if self._raw_preprocessed_event_logs is None:
            return self._prereq_error("Standardization", "RawPreprocessing")
        step = "Standardization"
        self._status[step] = StepStatus.RUNNING
        try:
            self._apply_store_flag(store_interim_results)
            self._standardized_event_logs = {}
            self._missing_spec_columns = {}
            for source, df in self._raw_preprocessed_event_logs.items():
                missing, unmapped = spec_columns_missing_in_source(
                    source.data_entry_mapper, df.columns
                )
                if missing:
                    self._missing_spec_columns[source.source_name] = (missing, unmapped)
                # SourceDataProcessing writes the STANDARDIZATION stage itself
                # (incl. static_refinements meta, required for resume).
                self._standardized_event_logs[source] = (
                    source._get_standardized_event_log(event_log_df=df)
                )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            msg = f"Standardized {len(self._standardized_event_logs)} source(s)."
            hint = self._missing_spec_columns_hint()
            return self._result(step, f"{msg} ⚠️ {hint}" if hint else msg)
        except Exception as exc:
            return self._handle_exc(step, exc)

    def run_preprocessing_step(self, store_interim_results: bool = False) -> dict:
        """4/5 – Clean, filter, merge; apply static refinements + datetime cast."""
        if self._standardized_event_logs is None:
            return self._prereq_error("Preprocessing", "Standardization")
        step = "Preprocessing"
        self._status[step] = StepStatus.RUNNING
        try:
            self._apply_store_flag(store_interim_results)
            self._preprocessed_event_logs = {}
            for source, (std_df, static_refs) in self._standardized_event_logs.items():
                pre_df = source._get_preprocessed_event_log(
                    standardized_event_log=std_df
                )
                self._preprocessed_event_logs[source] = source._apply_post_processing(
                    pre_df, static_refs
                )
            self.interim_writer.write_many(
                InterimStage.PREPROCESSING,
                {
                    source.source_name: df
                    for source, df in self._preprocessed_event_logs.items()
                },
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step, f"Preprocessed {len(self._preprocessed_event_logs)} source(s)."
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

    def run_aggregation(self, store_interim_results: bool = False) -> dict:
        """5/5 – Merge related sources via identification links."""
        if self._preprocessed_event_logs is None:
            return self._prereq_error("Aggregation", "Preprocessing")
        step = "Aggregation"
        self._status[step] = StepStatus.RUNNING
        try:
            aggregator = self.modules.get_preprocessing_module()._aggregator
            self._aggregated_event_logs = aggregator.aggregate(
                self._preprocessed_event_logs
            )
            self._apply_store_flag(store_interim_results)
            self.interim_writer.write_many(
                InterimStage.AGGREGATION,
                {
                    source.source_name: df
                    for source, df in self._aggregated_event_logs.items()
                },
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step, f"Aggregated {len(self._aggregated_event_logs)} source(s)."
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

    def run_subtype_review(self) -> dict:
        """Pause point of the subtype classification review (ADR 0041).

        Computes the subtype proposals (process / resource) on the aggregated
        event logs and compares them with the reviewed artifact beside the
        pipeline spec:

          * artifact reviewed and proposal unchanged -> ``done``, no
            interaction ("only when changed");
          * proposal changed and interactive -> ``review-pending``:
            ``run_all`` pauses here, approval happens via
            :meth:`approve_subtype_review` (UI or programmatic caller);
          * proposal changed and not interactive (bare token or
            ``interactive: false``) -> the proposal is auto-approved and the
            artifact updated.

        Skipped when no mapper carries CLASSIFY_SUBTYPE at all.
        """
        if self._aggregated_event_logs is None:
            return self._prereq_error("SubtypeReview", "Aggregation")
        step = "SubtypeReview"
        self._status[step] = StepStatus.RUNNING
        try:
            sources = self.modules.get_preprocessing_module().source_specific_modules
            classifications = [
                (source, SubtypeClassification(source.data_entry_mapper))
                for source in sources
            ]
            if not any(
                classification.requested_families()
                for _, classification in classifications
            ):
                self._status[step] = StepStatus.SKIPPED
                return self._result(
                    step, "No CLASSIFY_SUBTYPE mapper — subtype review skipped."
                )

            proposal: dict[str, dict[str, str]] = {"process": {}, "resource": {}}
            interactive = any(
                classification.is_interactive() for _, classification in classifications
            )
            for source, classification in classifications:
                df = self._aggregated_event_logs.get(source)
                if df is None:
                    continue
                for family in classification.requested_families():
                    classify = (
                        classification.classify_process_subtypes
                        if family == "process"
                        else classification.classify_resource_subtypes
                    )
                    for name, class_string in classify(df).items():
                        conflicting = proposal[family].get(name)
                        if conflicting not in (None, class_string):
                            logger.warning(
                                "Conflicting subtype proposals for %s '%s' "
                                "across sources — keeping '%s'.",
                                family,
                                name,
                                conflicting,
                            )
                            continue
                        proposal[family][name] = class_string

            artifact = load_subtype_overrides(self.subtype_overrides_path)
            reviewed = bool(artifact and artifact.get("reviewed_at"))
            if reviewed and proposals_equal(artifact.get("proposal"), proposal):
                self._status[step] = StepStatus.DONE
                return self._result(
                    step, "Subtype proposals unchanged — reviewed classes kept."
                )

            overrides = family_overrides(artifact)
            if interactive and self.subtype_overrides_path:
                save_subtype_overrides(
                    self.subtype_overrides_path,
                    proposal=proposal,
                    overrides=overrides,
                    reviewed_at=None,
                )
                self._status[step] = StepStatus.REVIEW_PENDING
                self._invalidate_downstream(step)
                return self._result(
                    step,
                    "Subtype proposals changed — review pending "
                    "(approve_subtype_review).",
                )

            if self.subtype_overrides_path:
                save_subtype_overrides(
                    self.subtype_overrides_path,
                    proposal=proposal,
                    overrides=overrides,
                    reviewed_at=datetime.now().isoformat(timespec="seconds"),
                )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step, "Subtype proposals auto-approved (interactive review off)."
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

    def approve_subtype_review(
        self, process: dict | None = None, resource: dict | None = None
    ) -> dict:
        """Approve a pending subtype review (ADR 0041) and persist the result.

        Args:
            process: Complete reviewed class overrides of the process family
                (``{name: class string}``); the section replaces the previous
                one, so reverted entries disappear. ``None`` keeps the
                section; an empty mapping accepts the proposal as-is.
            resource: The same for the resource family.

        Returns:
            The step result; without a pending review the call is a no-op.
        """
        step = "SubtypeReview"
        if self._status.get(step) != StepStatus.REVIEW_PENDING:
            return self._result(step, "No subtype review pending.")
        try:
            artifact = load_subtype_overrides(self.subtype_overrides_path) or {}
            overrides = family_overrides(artifact)
            if process is not None:
                overrides["process"] = dict(process)
            if resource is not None:
                overrides["resource"] = dict(resource)
            save_subtype_overrides(
                self.subtype_overrides_path,
                proposal=artifact.get("proposal"),
                overrides=overrides,
                reviewed_at=datetime.now().isoformat(timespec="seconds"),
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(step, "Subtype assignments approved.")
        except Exception as exc:
            return self._handle_exc(step, exc)

    @staticmethod
    def _proposal_modes(proposal_section: dict) -> dict:
        """Flatten the artifact proposal section ({resource: {"mode": m}})."""
        return {
            resource_name: (
                (entry or {}).get("mode") if isinstance(entry, dict) else entry
            )
            for resource_name, entry in (proposal_section or {}).items()
        }

    def run_availability_review(self) -> dict:
        """Pause point of the availability mode review (ADR 0045, ADR 0041 mechanics).

        The model update (ProcessModelUpdate) derives the availability modes
        per resource and writes them into the artifact beside the pipeline
        spec. This step reviews exactly that artifact — it never recomputes
        blocks or modes:

          * step disabled (no ``Availability Review`` key) -> ``skipped``;
          * no artifact or no proposals -> ``skipped``;
          * artifact reviewed and modes unchanged -> ``done``, no interaction
            ("only when changed", ADR 0041);
          * modes changed and interactive -> ``review-pending``:
            ``run_all`` pauses here, approval happens via
            :meth:`approve_availability_review`;
          * modes changed and ``auto`` -> the proposal is approved and the
            ``reviewed_at`` timestamp is set without pausing.

        A mode counts as unchanged when it equals the mode of the last
        reviewed artifact — with the reviewed overrides applied (the user
        decision outranks the re-derived proposal, ADR 0045 precedence).
        """
        step = "AvailabilityReview"
        if not self.availability_review_mode:
            self._status[step] = StepStatus.SKIPPED
            return self._result(
                step,
                "Availability review off — set 'Availability Review: "
                "interactive' in the general section of the pipeline spec.",
            )
        if self._status.get("ProcessModelUpdate") not in StepStatus.COMPLETED:
            return self._prereq_error(step, "ProcessModelUpdate")

        self._status[step] = StepStatus.RUNNING
        try:
            artifact = load_availability_overrides(self.availability_overrides_path)
            current = artifact.get("proposal") or {}
            if not current:
                self._status[step] = StepStatus.SKIPPED
                return self._result(
                    step, "No availability proposal in the artifact — skipped."
                )

            snapshot = self._availability_reviewed_proposal
            if snapshot is not None:
                reviewed_modes = self._proposal_modes(snapshot)
                # reviewed overrides outrank the snapshot proposal, but a
                # dangling override (resource without proposal) is ignored —
                # otherwise it would block the pipeline forever
                for name, mode in (artifact.get("overrides") or {}).items():
                    if name in reviewed_modes:
                        reviewed_modes[name] = mode
                if reviewed_modes == self._proposal_modes(current):
                    self._status[step] = StepStatus.DONE
                    return self._result(
                        step,
                        "Availability modes unchanged — reviewed modes kept.",
                    )

            if self.availability_review_mode == "interactive":
                # clear the reviewed marker: the artifact is in review again
                save_review_state(self.availability_overrides_path, reviewed_at=None)
                self._status[step] = StepStatus.REVIEW_PENDING
                self._invalidate_downstream(step)
                return self._result(
                    step,
                    "Availability modes changed — review pending "
                    "(approve_availability_review).",
                )

            save_review_state(
                self.availability_overrides_path,
                reviewed_at=datetime.now().isoformat(timespec="seconds"),
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step, "Availability modes auto-approved (review mode 'auto')."
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

    def approve_availability_review(self, resources: dict | None = None) -> dict:
        """Approve a pending availability review (ADR 0045) and persist the result.

        Args:
            resources: Complete reviewed mode overrides (``{resource: mode}``);
                the section replaces the previous one, so an entry set back to
                the proposed mode disappears again (ADR 0041 semantics).
                ``None`` accepts the proposal as-is.

        Returns:
            The step result; without a pending review the call is a no-op.
        """
        step = "AvailabilityReview"
        if self._status.get(step) != StepStatus.REVIEW_PENDING:
            return self._result(step, "No availability review pending.")
        try:
            artifact = (
                load_availability_overrides(self.availability_overrides_path) or {}
            )
            if resources is not None:
                unknown = set(resources) - set(artifact.get("proposal") or {})
                if unknown:
                    # keep the review pending — the caller can retry
                    return self._result(
                        step,
                        "Unknown resource(s) in the reviewed modes: "
                        + ", ".join(sorted(unknown))
                        + " — no resource of that name in the proposal.",
                    )
                overrides = dict(resources)
            else:
                overrides = artifact.get("overrides") or {}
            save_review_state(
                self.availability_overrides_path,
                overrides=overrides,
                reviewed_at=datetime.now().isoformat(timespec="seconds"),
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(step, "Availability modes approved.")
        except Exception as exc:
            return self._handle_exc(step, exc)

    @staticmethod
    def _proposal_types(proposal_section: dict) -> dict:
        """Flatten a proposal/override section ({process: {"model_type": m}})."""
        flattened = {}
        for name, entry in (proposal_section or {}).items():
            if isinstance(entry, dict):
                flattened[name] = entry.get("model_type")
            else:
                flattened[name] = entry
        return flattened

    def run_process_time_model_review(self) -> dict:
        """Pause point of the process time model review (ADR 0048, ADR 0041 mechanics).

        The model update (ProcessModelUpdate) selects the process time model
        (model type and fitted parameters) per Process and freezes it into the
        artifact beside the pipeline spec. This step reviews exactly that
        artifact — it never recomputes a model or parameters:

          * step disabled (no ``Process Time Model Review`` key) -> ``skipped``;
          * no artifact or no proposals -> ``skipped``;
          * artifact reviewed and model types unchanged -> ``done``, no
            interaction ("only when changed", ADR 0041);
          * model types changed and interactive -> ``review-pending``:
            ``run_all`` pauses here, approval happens via
            :meth:`approve_process_time_model_review`;
          * model types changed and ``auto`` -> the proposal is approved and
            the ``reviewed_at`` timestamp is set without pausing.

        A model type counts as unchanged when it equals the model type of the
        last reviewed artifact — with the reviewed overrides applied (the user
        decision outranks the re-derived proposal, ADR 0048 precedence).
        Refitted parameters do not re-open the review: only the model type
        comparison decides whether the review is due again.
        """
        step = "ProcessTimeModelReview"
        if not self.process_time_model_review_mode:
            self._status[step] = StepStatus.SKIPPED
            return self._result(
                step,
                "Process time model review off — set 'Process Time Model "
                "Review: interactive' in the general section of the "
                "pipeline spec.",
            )
        if self._status.get("ProcessModelUpdate") not in StepStatus.COMPLETED:
            return self._prereq_error(step, "ProcessModelUpdate")

        self._status[step] = StepStatus.RUNNING
        try:
            artifact = load_process_time_model_overrides(
                self.process_time_model_review_path
            )
            current = artifact.get("proposal") or {}
            if not current:
                self._status[step] = StepStatus.SKIPPED
                return self._result(
                    step, "No process time model proposal in the artifact — skipped."
                )

            snapshot = self._process_time_model_reviewed_proposal
            if snapshot is not None:
                reviewed_types = self._proposal_types(snapshot)
                # reviewed overrides outrank the snapshot proposal, but a
                # dangling override (process without proposal) is ignored —
                # otherwise it would block the pipeline forever
                for name, override in (artifact.get("overrides") or {}).items():
                    if name in reviewed_types:
                        override_type = self._proposal_types({name: override})[name]
                        if override_type:
                            reviewed_types[name] = override_type
                if reviewed_types == self._proposal_types(current):
                    self._status[step] = StepStatus.DONE
                    return self._result(
                        step,
                        "Process time model types unchanged — reviewed models kept.",
                    )

            if self.process_time_model_review_mode == "interactive":
                # clear the reviewed marker: the artifact is in review again
                save_process_time_model_review_state(
                    self.process_time_model_review_path, reviewed_at=None
                )
                self._status[step] = StepStatus.REVIEW_PENDING
                self._invalidate_downstream(step)
                return self._result(
                    step,
                    "Process time models changed — review pending "
                    "(approve_process_time_model_review).",
                )

            save_process_time_model_review_state(
                self.process_time_model_review_path,
                reviewed_at=datetime.now().isoformat(timespec="seconds"),
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step, "Process time models auto-approved (review mode 'auto')."
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

    def approve_process_time_model_review(self, processes: dict | None = None) -> dict:
        """Approve a pending process time model review (ADR 0048) and persist it.

        Args:
            processes: Complete reviewed model overrides
                (``{process: {"model_type": ..., "parameters": {...}}}``);
                the section replaces the previous one, so an entry set back
                to the proposal disappears again (ADR 0041 semantics).
                A plain string entry is accepted as the reviewed model type.
                ``parameters`` values must be numbers; missing keys fall back
                to the fitted values. ``None`` accepts the proposal as-is:
                previous overrides are dropped (a kept override would
                re-open the review on every following run, because the
                override outranks the re-derived proposal, ADR 0048).

        Returns:
            The step result; without a pending review the call is a no-op.
        """
        step = "ProcessTimeModelReview"
        if self._status.get(step) != StepStatus.REVIEW_PENDING:
            return self._result(step, "No process time model review pending.")
        try:
            artifact = (
                load_process_time_model_overrides(self.process_time_model_review_path)
                or {}
            )
            if processes is not None:
                unknown = set(processes) - set(artifact.get("proposal") or {})
                if unknown:
                    # keep the review pending — the caller can retry
                    return self._result(
                        step,
                        "Unknown process(es) in the reviewed models: "
                        + ", ".join(sorted(unknown))
                        + " — no process of that name in the proposal.",
                    )
                overrides = self._checked_model_overrides(processes)
                if isinstance(overrides, str):
                    # keep the review pending — the caller can retry
                    return self._result(step, overrides)
            else:
                # None accepts the proposal as-is: previous overrides are
                # dropped, otherwise an override would outrank the next
                # re-derived proposal and re-open the review forever
                overrides = {}
            save_process_time_model_review_state(
                self.process_time_model_review_path,
                overrides=overrides,
                reviewed_at=datetime.now().isoformat(timespec="seconds"),
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(step, "Process time models approved.")
        except Exception as exc:
            return self._handle_exc(step, exc)

    @staticmethod
    def _checked_model_overrides(processes: dict) -> dict | str:
        """Validated reviewed model overrides; an error message instead of them.

        Model types must be one of the ProcessTimeModelUpdate distribution
        types and parameter values must be numbers.
        """
        valid_types = ProcessTimeModelUpdate.DISTRIBUTION_TYPES
        checked = {}
        for name, entry in (processes or {}).items():
            if isinstance(entry, str):
                entry = {"model_type": entry}
            if not isinstance(entry, dict):
                return (
                    f"Invalid reviewed model for process '{name}': expected a mapping."
                )
            entry = dict(entry)
            model_type = entry.get("model_type")
            if model_type is not None and model_type not in valid_types:
                return (
                    f"Invalid reviewed model type '{model_type}' for process "
                    f"'{name}': expected one of {', '.join(valid_types)}."
                )
            parameters = entry.get("parameters")
            if parameters is not None:
                if not isinstance(parameters, dict) or not all(
                    isinstance(value, (int, float)) and not isinstance(value, bool)
                    for value in parameters.values()
                ):
                    return (
                        f"Invalid reviewed parameters for process '{name}': "
                        "expected a mapping of numbers."
                    )
                entry["parameters"] = dict(parameters)
            checked[name] = entry
        return checked

    def run_preprocessing(
        self,
        start_datetime=None,
        end_datetime=None,
        store_interim_results: bool = False,
    ) -> dict:
        """Convenience wrapper: chains all five sub-steps; stops on first error."""
        for runner in (
            lambda: self.run_adapter(
                start_datetime,
                end_datetime,
                store_interim_results=store_interim_results,
            ),
            lambda: self.run_raw_preprocessing(
                store_interim_results=store_interim_results
            ),
            lambda: self.run_standardization(store_interim_results),
            lambda: self.run_preprocessing_step(store_interim_results),
            lambda: self.run_aggregation(store_interim_results),
        ):
            result = runner()
            if result["status"] == StepStatus.ERROR:
                return result
        logs = self._aggregated_event_logs or self._preprocessed_event_logs
        return self._result(
            "Aggregation", f"Preprocessing complete ({len(logs)} source(s))."
        )

    @staticmethod
    def _transition_sets(proposal: dict) -> dict:
        """Comparable origins / destinations per Process of a transition proposal."""
        return {
            name: tuple(frozenset(entry.get(key) or []) for key in TRANSITION_KEYS)
            for name, entry in (proposal or {}).items()
        }

    def run_transition_model_review(self) -> dict:
        """Pause point of the transition model review (ADR 0058, ADR 0048 mechanics).

        Reviews the origins / destinations per Process that the model update
        froze into the artifact; it never recomputes them:

          * step disabled (no ``Transition Model Review`` key) -> ``skipped``;
          * no proposal in the artifact -> ``skipped``;
          * reviewed and the derived proposal unchanged -> ``done``;
          * changed and ``interactive`` -> ``review-pending`` (``run_all``
            pauses, approval via :meth:`approve_transition_model_review`);
          * changed and ``auto`` -> approved without pausing.

        "Changed" compares the derived proposal with the proposal of the last
        reviewed artifact; reviewed overrides do not take part, so a kept
        correction does not re-open the review on every run.
        """
        step = "TransitionModelReview"
        if not self.transition_model_review_mode:
            self._status[step] = StepStatus.SKIPPED
            return self._result(
                step,
                "Transition model review off — set 'Transition Model Review: "
                "interactive' in the general section of the pipeline spec.",
            )
        if self._status.get("ProcessModelUpdate") not in StepStatus.COMPLETED:
            return self._prereq_error(step, "ProcessModelUpdate")

        self._status[step] = StepStatus.RUNNING
        try:
            artifact = load_transition_model_overrides(
                self.transition_model_review_path
            )
            current = artifact.get("proposal") or {}
            if not current:
                self._status[step] = StepStatus.SKIPPED
                return self._result(
                    step, "No transition model proposal in the artifact — skipped."
                )
            snapshot = self._transition_model_reviewed_proposal
            if snapshot is not None and self._transition_sets(
                snapshot
            ) == self._transition_sets(current):
                self._status[step] = StepStatus.DONE
                return self._result(
                    step, "Transition models unchanged — reviewed models kept."
                )

            if self.transition_model_review_mode == "interactive":
                save_transition_model_review_state(
                    self.transition_model_review_path, reviewed_at=None
                )
                self._status[step] = StepStatus.REVIEW_PENDING
                self._invalidate_downstream(step)
                return self._result(
                    step,
                    "Transition models changed — review pending "
                    "(approve_transition_model_review).",
                )

            save_transition_model_review_state(
                self.transition_model_review_path,
                reviewed_at=datetime.now().isoformat(timespec="seconds"),
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step, "Transition models auto-approved (review mode 'auto')."
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

    def approve_transition_model_review(self, processes: dict | None = None) -> dict:
        """Approve a pending transition model review (ADR 0058) and persist it.

        Args:
            processes: Complete reviewed overrides
                (``{process: {"origins": [...], "destinations": [...]}}``,
                ``Resource`` names); the section replaces the previous one.
                ``None`` accepts the proposal as-is and drops old overrides.

        Returns:
            The step result; unknown processes or resources keep the review
            pending, without a pending review the call is a no-op.
        """
        step = "TransitionModelReview"
        if self._status.get(step) != StepStatus.REVIEW_PENDING:
            return self._result(step, "No transition model review pending.")
        try:
            overrides = {}
            if processes is not None:
                overrides = self._checked_transition_overrides(processes)
                if isinstance(overrides, str):
                    return self._result(step, overrides)  # stays pending
            save_transition_model_review_state(
                self.transition_model_review_path,
                overrides=overrides,
                reviewed_at=datetime.now().isoformat(timespec="seconds"),
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(step, "Transition models approved.")
        except Exception as exc:
            return self._handle_exc(step, exc)

    def _checked_transition_overrides(self, processes: dict) -> dict | str:
        """Validated transition overrides; an error message instead of them."""
        proposal = (
            load_transition_model_overrides(self.transition_model_review_path).get(
                "proposal"
            )
            or {}
        )
        unknown_processes = sorted(set(processes) - set(proposal))
        if unknown_processes:
            return (
                "Unknown process(es) in the reviewed transition models: "
                + ", ".join(unknown_processes)
            )
        resource_names = (
            {resource.name for resource in self._state_model.get_all_resources()}
            if self._state_model is not None
            else set()
        )
        checked = {}
        for name, entry in processes.items():
            if not isinstance(entry, dict) or not set(entry) <= set(TRANSITION_KEYS):
                return (
                    f"Invalid reviewed transition model for process '{name}': "
                    f"expected a mapping with {' / '.join(TRANSITION_KEYS)}."
                )
            for key, names in entry.items():
                unknown = sorted(set(names or []) - resource_names)
                if unknown:
                    return (
                        f"Unknown resource(s) in the {key} of process '{name}': "
                        + ", ".join(unknown)
                    )
            checked[name] = {key: list(names or []) for key, names in entry.items()}
        return checked

    def run_resource_model_review(self) -> dict:
        """Pause point of the resource model review (ADR 0058).

        Same mechanics as :meth:`run_transition_model_review`; "changed"
        compares the sets of Resource Groups per Process of the derived
        proposal with the proposal of the last reviewed artifact.
        """
        step = "ResourceModelReview"
        if not self.resource_model_review_mode:
            self._status[step] = StepStatus.SKIPPED
            return self._result(
                step,
                "Resource model review off — set 'Resource Model Review: "
                "interactive' in the general section of the pipeline spec.",
            )
        if self._status.get("ProcessModelUpdate") not in StepStatus.COMPLETED:
            return self._prereq_error(step, "ProcessModelUpdate")

        self._status[step] = StepStatus.RUNNING
        try:
            artifact = load_resource_model_overrides(self.resource_model_review_path)
            current = artifact.get("proposal") or {}
            if not current:
                self._status[step] = StepStatus.SKIPPED
                return self._result(
                    step, "No resource model proposal in the artifact — skipped."
                )
            snapshot = self._resource_model_reviewed_proposal
            if snapshot is not None and {
                name: comparable_groups(groups) for name, groups in snapshot.items()
            } == {name: comparable_groups(groups) for name, groups in current.items()}:
                self._status[step] = StepStatus.DONE
                return self._result(
                    step, "Resource models unchanged — reviewed models kept."
                )

            if self.resource_model_review_mode == "interactive":
                save_resource_model_review_state(
                    self.resource_model_review_path, reviewed_at=None
                )
                self._status[step] = StepStatus.REVIEW_PENDING
                self._invalidate_downstream(step)
                return self._result(
                    step,
                    "Resource models changed — review pending "
                    "(approve_resource_model_review).",
                )

            save_resource_model_review_state(
                self.resource_model_review_path,
                reviewed_at=datetime.now().isoformat(timespec="seconds"),
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step, "Resource models auto-approved (review mode 'auto')."
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

    def approve_resource_model_review(self, processes: dict | None = None) -> dict:
        """Approve a pending resource model review (ADR 0058) and persist it.

        Args:
            processes: Complete reviewed overrides
                (``{process: [{"resources": [...], "main_resources": [...]}]}``,
                ``Entity Type`` names); the section replaces the previous one.
                ``None`` accepts the proposal as-is and drops old overrides.

        Returns:
            The step result; unknown processes or Entity Types, or a main
            resource outside its group keep the review pending.
        """
        step = "ResourceModelReview"
        if self._status.get(step) != StepStatus.REVIEW_PENDING:
            return self._result(step, "No resource model review pending.")
        try:
            overrides = {}
            if processes is not None:
                overrides = self._checked_resource_group_overrides(processes)
                if isinstance(overrides, str):
                    return self._result(step, overrides)  # stays pending
            save_resource_model_review_state(
                self.resource_model_review_path,
                overrides=overrides,
                reviewed_at=datetime.now().isoformat(timespec="seconds"),
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(step, "Resource models approved.")
        except Exception as exc:
            return self._handle_exc(step, exc)

    def _checked_resource_group_overrides(self, processes: dict) -> dict | str:
        """Validated Resource Group overrides; an error message instead of them."""
        proposal = (
            load_resource_model_overrides(self.resource_model_review_path).get(
                "proposal"
            )
            or {}
        )
        unknown_processes = sorted(set(processes) - set(proposal))
        if unknown_processes:
            return "Unknown process(es) in the reviewed resource models: " + ", ".join(
                unknown_processes
            )
        known = (
            set(entity_types_by_name(self._state_model))
            if self._state_model is not None
            else set()
        )
        checked = {}
        for name, groups in processes.items():
            if not isinstance(groups, list) or not all(
                isinstance(group, dict) and set(group) <= set(GROUP_KEYS)
                for group in groups
            ):
                return (
                    f"Invalid reviewed resource model for process '{name}': "
                    f"expected a list of groups with {' / '.join(GROUP_KEYS)}."
                )
            for group in groups:
                resources = list(group.get("resources") or [])
                main_resources = list(group.get("main_resources") or [])
                unknown = sorted(set(resources + main_resources) - known)
                if unknown:
                    return (
                        f"Unknown entity type(s) in a resource group of process "
                        f"'{name}': " + ", ".join(unknown)
                    )
                outside = sorted(set(main_resources) - set(resources))
                if outside:
                    return (
                        f"Main resource(s) not part of their resource group of "
                        f"process '{name}': " + ", ".join(outside)
                    )
            checked[name] = [
                {key: list(group.get(key) or []) for key in GROUP_KEYS}
                for group in groups
            ]
        return checked

    def run_generation_or_integration(self, state_model=None) -> dict:
        """Event logs → state model objects; aggregated result preferred."""
        event_logs = self._aggregated_event_logs or self._preprocessed_event_logs
        if event_logs is None:
            return self._prereq_error("StateModelCreation", "Aggregation")
        if not event_logs:
            # Empty dict is falsy but not None — would silently produce no model.
            return self._fail(
                "StateModelCreation",
                "No event logs available — all sources empty or filtered out.",
            )
        if self._status.get("SubtypeReview") == StepStatus.REVIEW_PENDING:
            return self._fail(
                "StateModelCreation",
                "Subtype review pending — approve the subtype assignments "
                "first (approve_subtype_review).",
            )

        step = "StateModelCreation"
        self._status["ObjectsCollection"] = StepStatus.RUNNING
        self._status[step] = StepStatus.RUNNING
        try:
            module = self.modules.get_generation_or_integration_module()
            if self.pipeline_type == PipelineType.MODEL_GENERATION:
                self._state_model = module.get_state_model(
                    sources_preprocessed_event_logs=event_logs
                )
            elif self.pipeline_type == PipelineType.DATA_INTEGRATION:
                self._state_model = module.update_state_model(
                    sources_preprocessed_event_logs=event_logs
                )
            else:
                raise ValueError(f"Unknown pipeline_type: {self.pipeline_type}")

            if self._state_model is None:
                # Fail here, not two steps later with a misleading prerequisite error.
                raise ValueError(
                    f"{type(module).__name__} returned no state model "
                    f"({len(event_logs)} source(s), "
                    f"rows={[len(df) for df in event_logs.values()]})."
                )

            self._status["ObjectsCollection"] = StepStatus.DONE
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(step, "State model created/updated.")
        except Exception as exc:
            self._status["ObjectsCollection"] = StepStatus.ERROR
            return self._handle_exc(step, exc)

    def run_refinement_and_update(self) -> dict:
        """Data-driven static-model updates + refinement."""
        if self._state_model is None:
            return self._prereq_error("ProcessModelUpdate", "StateModelCreation")
        self._status["ProcessModelUpdate"] = StepStatus.RUNNING
        self._status["StateModelRefinement"] = StepStatus.RUNNING
        try:
            # availability review snapshot (ADR 0045): remember the proposal of
            # the last reviewed artifact before this update rewrites it
            self._availability_reviewed_proposal = None
            if self.availability_overrides_path:
                artifact = load_availability_overrides(self.availability_overrides_path)
                if artifact.get("reviewed_at"):
                    self._availability_reviewed_proposal = artifact.get("proposal")
            # process time model review snapshot (ADR 0048), same mechanics
            self._process_time_model_reviewed_proposal = None
            if self.process_time_model_review_path:
                ptm_artifact = load_process_time_model_overrides(
                    self.process_time_model_review_path
                )
                if ptm_artifact.get("reviewed_at"):
                    self._process_time_model_reviewed_proposal = ptm_artifact.get(
                        "proposal"
                    )
            # transition model review snapshot (ADR 0058), same mechanics
            self._transition_model_reviewed_proposal = None
            if self.transition_model_review_path:
                tm_artifact = load_transition_model_overrides(
                    self.transition_model_review_path
                )
                if tm_artifact.get("reviewed_at"):
                    self._transition_model_reviewed_proposal = tm_artifact.get(
                        "proposal"
                    )
            # resource model review snapshot (ADR 0058), same mechanics
            self._resource_model_reviewed_proposal = None
            if self.resource_model_review_path:
                rm_artifact = load_resource_model_overrides(
                    self.resource_model_review_path
                )
                if rm_artifact.get("reviewed_at"):
                    self._resource_model_reviewed_proposal = rm_artifact.get("proposal")
            module = self.modules.get_refinement_and_update_module()
            self._state_model = module.get_refined_and_updated_state_model(
                state_model=self._state_model, pipeline_type=self.pipeline_type
            )
            # handling only where the moving resource is (T-0310): report, add nothing
            self.handling_place_findings = handling_at_other_places(self._state_model)
            message = warning_text(self.handling_place_findings)
            if message:
                warnings.warn(message)
            self._status["ProcessModelUpdate"] = StepStatus.DONE
            self._status["StateModelRefinement"] = StepStatus.DONE
            self._invalidate_downstream("StateModelRefinement")
            return self._result("StateModelRefinement", "Refinement complete.")
        except Exception as exc:
            self._status["ProcessModelUpdate"] = StepStatus.ERROR
            self._status["StateModelRefinement"] = StepStatus.ERROR
            return self._handle_exc("StateModelRefinement", exc)

    def run_control_model(self) -> dict:
        """Not yet implemented — reported as SKIPPED."""
        if self._state_model is None:
            return self._prereq_error("ControlModelCreation", "StateModelRefinement")
        self._status["ControlModelCreation"] = StepStatus.SKIPPED
        self._status["ControlModelUpdate"] = StepStatus.SKIPPED
        return self._result(
            "ControlModelCreation", "Control model not yet implemented."
        )

    def run_validation(self) -> dict:
        step = "ValidationAndVerification"
        if self._state_model is None:
            return self._prereq_error(step, "StateModelRefinement")
        self._status[step] = StepStatus.RUNNING
        try:
            module = self.modules.get_validation_module()
            if module is None:
                self._status[step] = StepStatus.SKIPPED
                return self._result(step, "No validation module configured.")
            module.validate(state_model=self._state_model)
            self._status[step] = StepStatus.DONE
            return self._result(step, "Validation passed.")
        except Exception as exc:
            return self._handle_exc(step, exc)

    def run_all(
        self,
        state_model=None,
        start_datetime=None,
        end_datetime=None,
        store_interim_results=False,
    ):
        """Full run. Aggregation is part of run_preprocessing — not run twice.

        Pauses (returns ``None``) when the subtype, availability or process
        time model review is pending (ADR 0041 / ADR 0045 / ADR 0048): the
        caller approves via ``approve_subtype_review`` /
        ``approve_availability_review`` / ``approve_process_time_model_review``
        and calls ``run_all`` again.
        """
        for runner in (
            lambda: self.run_preprocessing(
                start_datetime, end_datetime, store_interim_results
            ),
            self.run_subtype_review,
            lambda: self.run_generation_or_integration(state_model),
            self.run_refinement_and_update,
            self.run_availability_review,
            self.run_process_time_model_review,
            self.run_transition_model_review,
            self.run_resource_model_review,
        ):
            result = runner()
            if result["status"] == StepStatus.REVIEW_PENDING:
                logger.info(
                    "run_all paused: subtype review pending "
                    "(%s) — approve and run again.",
                    result["msg"],
                )
                return None
            if result["status"] == StepStatus.ERROR:
                raise RuntimeError(f"[{result['step']}] {result['msg']}")
        self.run_validation()
        return self._state_model

    # ── resume ────────────────────────────────────────────────────────────────
    def _sources_by_name(self) -> dict:
        """Map source_name → SourceDataProcessing; names must be unique."""
        modules = self.modules.get_preprocessing_module().source_specific_modules
        mapping = {source.source_name: source for source in modules}
        if len(mapping) != len(modules):
            raise ValueError(
                "Duplicate source_name values — interim results cannot "
                "be mapped back unambiguously."
            )
        return mapping

    def load_interim(
        self,
        stage: InterimStage,
        run_dir=None,
        load_upstream: bool = True,
        strict: bool = True,
    ) -> dict:
        """Reset, then restore all stages up to `stage` and mark them LOADED."""
        step = self._STAGE_BINDING[stage][0]
        try:
            reader = (
                InterimResultReader(run_dir)
                if run_dir
                else InterimResultReader.latest(self.interim_writer.config.base_path)
            )
        except (FileNotFoundError, ValueError) as exc:
            return self._fail(step, f"Cannot load interim results: {exc}")

        current = mapper_fingerprint(
            self.modules.get_preprocessing_module().source_specific_modules
        )
        stored = reader.fingerprint
        if stored is not None and stored != current:
            message = (
                f"Mapper configuration changed (stored={stored}, current={current}) "
                f"— interim column names are incompatible."
            )
            if strict:
                return self._fail(step, message)
            logger.warning("[PipelineRun] %s", message)

        self.reset()  # ← the interlock: clean slate first
        sources_by_name = self._sources_by_name()

        loaded: list[str] = []
        for candidate in stages_upto(stage) if load_upstream else (stage,):
            dfs = reader.read_all(candidate)
            if not dfs:
                if candidate is stage:
                    return self._fail(
                        step,
                        f"No stored data for stage "
                        f"'{candidate.value}' in {reader.run_dir}.",
                    )
                continue  # upstream is best-effort
            self._restore_stage(candidate, dfs, sources_by_name, reader)
            self._status[self._STAGE_BINDING[candidate][0]] = StepStatus.LOADED
            loaded.append(candidate.value)

        self._start_datetime = reader.manifest.get("start_datetime")
        self._end_datetime = reader.manifest.get("end_datetime")
        self.interim_writer.use_run_dir(reader.run_dir)

        return self._result(step, f"Loaded {', '.join(loaded)} from {reader.run_dir}.")

    def _restore_stage(
        self,
        stage: InterimStage,
        dfs: dict,
        sources_by_name: dict,
        reader: InterimResultReader,
    ) -> None:
        restored: dict = {}
        for source_name, df in dfs.items():
            source = sources_by_name.get(source_name)
            if source is None:
                logger.warning(
                    "[PipelineRun] Unknown source '%s' in interim results — skipped.",
                    source_name,
                )
                continue
            if stage is InterimStage.STANDARDIZATION:
                # Standardization carries non-DataFrame state alongside the DF
                meta = reader.read_meta(stage, source_name) or {}
                restored[source] = (
                    df,
                    [tuple(entry) for entry in meta.get("static_refinements", [])],
                )
            else:
                restored[source] = df
        setattr(self, self._STAGE_BINDING[stage][1], restored)

    def resume_from(
        self,
        stage: InterimStage,
        run_dir=None,
        state_model=None,
        store_interim_results: bool = False,
    ):
        """Load `stage` and execute everything downstream."""
        result = self.load_interim(stage, run_dir=run_dir)
        if result["status"] == StepStatus.ERROR:
            raise RuntimeError(result["msg"])

        runners = {
            InterimStage.RAW_PREPROCESSING: lambda: self.run_raw_preprocessing(
                store_interim_results=store_interim_results
            ),
            InterimStage.STANDARDIZATION: lambda: self.run_standardization(
                store_interim_results
            ),
            InterimStage.PREPROCESSING: lambda: self.run_preprocessing_step(
                store_interim_results
            ),
            InterimStage.AGGREGATION: lambda: self.run_aggregation(
                store_interim_results
            ),
        }
        for candidate in stages_after(stage):
            runner = runners.get(candidate)
            if runner is None:
                continue
            outcome = runner()
            if outcome["status"] == StepStatus.ERROR:
                raise RuntimeError(outcome["msg"])

        for runner in (
            lambda: self.run_generation_or_integration(state_model),
            self.run_refinement_and_update,
        ):
            outcome = runner()
            if outcome["status"] == StepStatus.ERROR:
                raise RuntimeError(f"[{outcome['step']}] {outcome['msg']}")
        self.run_validation()
        return self._state_model

    # ── result helpers ────────────────────────────────────────────────────────
    def _prereq_error(self, step: str, requires: str) -> dict:
        return self._fail(step, f"Cannot run '{step}': run '{requires}' first.")

    def _missing_spec_columns_hint(self) -> str:
        """One line on mapped spec columns missing in the sources (ADR 0059)."""
        parts = []
        for source_name, (missing, unmapped) in self._missing_spec_columns.items():
            part = f"'{source_name}' lacks {', '.join(missing)}"
            if unmapped:
                part += f" (not mapped: {', '.join(unmapped)})"
            parts.append(part)
        if not parts:
            return ""
        return (
            "Columns of the pipeline spec missing in the source data: "
            + "; ".join(parts)
            + "."
        )

    def _handle_exc(self, step: str, exc: Exception) -> dict:
        if isinstance(exc, PipelineDataError):
            # readable cause first, the traceback stays behind it (ADR 0059)
            hint = self._missing_spec_columns_hint()
            first_line = f"{exc} {hint}" if hint else str(exc)
            return self._fail(step, f"{first_line}\n{traceback.format_exc()}")
        return self._fail(
            step, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        )

    def _fail(self, step: str, msg: str) -> dict:
        self._status[step] = StepStatus.ERROR
        self._errors[step] = msg
        return self._result(step, msg)

    def _result(self, step: str, msg: str) -> dict:
        return {"step": step, "status": self._status[step], "msg": msg}


# Backwards-compatible alias
StepExecutor = PipelineRun
