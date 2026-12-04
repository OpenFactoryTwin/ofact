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
"""

from __future__ import annotations

import logging
import traceback
from typing import TYPE_CHECKING, Optional
from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.preprocessing.preprocessing.raw_preprocessing import (
    AdapterToRawPreprocessorMapper,
)
from ofact.env.data_integration.interim_results import (
    InterimResultsConfig,
    InterimResultWriter,
    InterimResultReader,
    InterimStage,
    mapper_fingerprint,
    stages_upto,
    STAGE_ORDER,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel
    from ofact.env.data_integration.pipeline import PipelineModules

logger = logging.getLogger(__name__)


class StepStatus:
    IDLE = "idle"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"
    SKIPPED = "skipped"


class StepExecutor:
    """
    Step-by-step executor.
    Preprocessing is split into 4 individually runnable sub-steps:
        Adapter → RawPreprocessing → Standardization → Preprocessing
    run_preprocessing() chains all four as a convenience wrapper.
    """

    STEPS = [
        "Adapter",
        "RawPreprocessing",
        "Standardization",
        "Preprocessing",
        "Aggregation",
        "ObjectsCollection",
        "StateModelCreation",
        "ProcessModelUpdate",
        "StateModelRefinement",
        "ControlModelCreation",
        "ControlModelUpdate",
        "ValidationAndVerification",
    ]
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
    ):
        self.modules = pipeline_modules
        self.pipeline_type = pipeline_type
        self.storage_paths = storage_paths or {}

        self.interim_writer = InterimResultWriter(interim_results)
        preprocessing_module = pipeline_modules.get_preprocessing_module()
        if preprocessing_module is not None:
            preprocessing_module.interim_writer = self.interim_writer
            preprocessing_module._propagate_interim_writer()
            self.interim_writer.set_run_context(
                pipeline_type=getattr(pipeline_type, "name", str(pipeline_type)),
                mapper_fingerprint=mapper_fingerprint(
                    preprocessing_module.source_specific_modules
                ),
            )

        # stored so sub-steps can reuse without re-passing
        self._start_datetime = None
        self._end_datetime = None

        # intermediate results keyed by SourceDataProcessing instance
        self._raw_event_logs: dict | None = None
        self._raw_preprocessed_event_logs: dict | None = None
        self._standardized_event_logs: dict | None = None  # {src: (df, static_refs)}
        self._preprocessed_event_logs: dict | None = None
        self._aggregated_event_logs: dict | None = None

        self._state_model: Optional[StateModel] = None

        self._status: dict[str, str] = {s: StepStatus.IDLE for s in self.STEPS}
        self._errors: dict[str, str] = {}

    # ── Public status API ─────────────────────────────────────────────────

    @property
    def status(self) -> dict[str, str]:
        return dict(self._status)

    @property
    def state_model(self) -> "StateModel | None":
        return self._state_model

    def get_error(self, step: str) -> str | None:
        return self._errors.get(step)

    def reset(self, from_step: str | None = None):
        idx = (
            0
            if from_step is None
            else (self.STEPS.index(from_step) if from_step in self.STEPS else 0)
        )
        for step in self.STEPS[idx:]:
            self._status[step] = StepStatus.IDLE
            self._errors.pop(step, None)
        # cascade-invalidate intermediate results
        if idx <= self.STEPS.index("Adapter"):
            self._raw_event_logs = None
        if idx <= self.STEPS.index("RawPreprocessing"):
            self._raw_preprocessed_event_logs = None
        if idx <= self.STEPS.index("Standardization"):
            self._standardized_event_logs = None
        if idx <= self.STEPS.index("Preprocessing"):
            self._preprocessed_event_logs = None
        if idx <= self.STEPS.index("Aggregation"):
            self._aggregated_event_logs = None
        if idx <= self.STEPS.index("StateModelCreation"):
            self._state_model = None

    # ── Preprocessing sub-steps ───────────────────────────────────────────

    def _apply_store_flag(self, store_interim_results: bool) -> None:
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
            pm = self.modules.get_preprocessing_module()
            self._raw_event_logs = {
                src: pm.sources_adapters[src].get_data(start_datetime, end_datetime)
                for src in pm.source_specific_modules
            }
            self._apply_store_flag(store_interim_results)
            self.interim_writer.write_many(
                InterimStage.ADAPTER,
                {src.source_name: df for src, df in self._raw_event_logs.items()},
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
            pm = self.modules.get_preprocessing_module()
            self._raw_preprocessed_event_logs = {}
            for src, raw_df in self._raw_event_logs.items():
                adapter = pm.sources_adapters[src]
                preprocessor = AdapterToRawPreprocessorMapper.get_preprocessor(adapter)
                self._raw_preprocessed_event_logs[src] = preprocessor.preprocess(
                    raw_df=raw_df, start_datetime=start, end_datetime=end
                )
            self._apply_store_flag(store_interim_results)
            self.interim_writer.write_many(
                InterimStage.RAW_PREPROCESSING,
                {
                    src.source_name: df
                    for src, df in self._raw_preprocessed_event_logs.items()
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
            self._standardized_event_logs = {}
            for src, df in self._raw_preprocessed_event_logs.items():
                std_df, static_refs = src._get_standardized_event_log(
                    event_log_df=df, store_standardized_event_log=store_interim_results
                )
                self._standardized_event_logs[src] = (std_df, static_refs)
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step, f"Standardized {len(self._standardized_event_logs)} source(s)."
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

    def run_preprocessing_step(self, store_interim_results: bool = False) -> dict:
        """4/5 – Clean, filter, merge; apply static refinements + datetime cast."""
        if self._standardized_event_logs is None:
            return self._prereq_error("Preprocessing", "Standardization")
        step = "Preprocessing"
        self._status[step] = StepStatus.RUNNING
        try:
            self._preprocessed_event_logs = {}
            for src, (std_df, static_refs) in self._standardized_event_logs.items():
                pre_df = src._get_preprocessed_event_log(
                    standardized_event_log=std_df,
                    store_preprocessed_event_log=store_interim_results,
                )
                self._preprocessed_event_logs[src] = src._apply_post_processing(
                    pre_df, static_refs
                )

            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step, f"Preprocessed {len(self._preprocessed_event_logs)} source(s)."
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

    def run_aggregation(self, store_interim_results: bool = False) -> dict:
        """
        5/5 (cross-source) – Merge related sources via identification links.

        Reads the Aggregator from the Preprocessing module and applies all
        JoinPlans built from reference_identification ↔ identification config.
        The fact source's DataFrame is enriched with dimension columns;
        the dimension source's DataFrame is not modified.

        Prerequisite: run_preprocessing_step() must have completed successfully.
        """
        if self._preprocessed_event_logs is None:
            return self._prereq_error("Aggregation", "Preprocessing")

        step = "Aggregation"
        self._status[step] = StepStatus.RUNNING
        try:
            pm = self.modules.get_preprocessing_module()
            self._aggregated_event_logs = pm._aggregator.aggregate(
                self._preprocessed_event_logs
            )
            self._apply_store_flag(store_interim_results)
            self.interim_writer.write_many(
                InterimStage.AGGREGATION,
                {
                    src.source_name: df
                    for src, df in self._aggregated_event_logs.items()
                },
            )
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(
                step, f"Aggregated {len(self._aggregated_event_logs)} source(s)."
            )
        except Exception as exc:
            return self._handle_exc(step, exc)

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
            lambda: self.run_standardization(
                store_interim_results=store_interim_results
            ),
            lambda: self.run_preprocessing_step(
                store_interim_results=store_interim_results
            ),
            lambda: self.run_aggregation(store_interim_results=store_interim_results),
        ):
            result = runner()
            if result["status"] == StepStatus.ERROR:
                return result

        logs = self._aggregated_event_logs or self._preprocessed_event_logs
        return self._result(
            "Aggregation", f"Preprocessing complete ({len(logs)} source(s))."
        )

    # ── Generation / Integration (unchanged) ─────────────────────────────

    def run_generation_or_integration(self, state_model=None) -> dict:
        """
        Prefers aggregated event logs; falls back to preprocessed if aggregation
        was skipped (e.g. no cross-source links configured).
        """
        # Use aggregated result if available, otherwise fall back to preprocessed
        event_logs = self._aggregated_event_logs or self._preprocessed_event_logs
        if event_logs is None:
            return self._prereq_error("StateModelCreation", "Aggregation")

        step = "StateModelCreation"
        self._status["ObjectsCollection"] = StepStatus.RUNNING
        self._status[step] = StepStatus.RUNNING
        try:
            gen_module = self.modules.get_generation_or_integration_module()
            if self.pipeline_type == PipelineType.MODEL_GENERATION:
                self._state_model = gen_module.get_state_model(
                    sources_preprocessed_event_logs=event_logs
                )
            elif self.pipeline_type == PipelineType.DATA_INTEGRATION:
                self._state_model = gen_module.update_state_model(
                    sources_preprocessed_event_logs=event_logs
                )
            else:
                raise ValueError(f"Unknown pipeline_type: {self.pipeline_type}")
            self._status["ObjectsCollection"] = StepStatus.DONE
            self._status[step] = StepStatus.DONE
            self._invalidate_downstream(step)
            return self._result(step, "State model created/updated.")
        except Exception as exc:
            self._status["ObjectsCollection"] = StepStatus.ERROR
            return self._handle_exc(step, exc)

    def run_refinement_and_update(self) -> dict:
        if self._state_model is None:
            return self._prereq_error("ProcessModelUpdate", "StateModelCreation")
        self._status["ProcessModelUpdate"] = StepStatus.RUNNING
        self._status["StateModelRefinement"] = StepStatus.RUNNING
        try:
            refinement_module = self.modules.get_refinement_and_update_module()
            self._state_model = refinement_module.get_refined_and_updated_state_model(
                state_model=self._state_model, pipeline_type=self.pipeline_type
            )
            self._status["ProcessModelUpdate"] = StepStatus.DONE
            self._status["StateModelRefinement"] = StepStatus.DONE
            self._invalidate_downstream("StateModelRefinement")
            return self._result("StateModelRefinement", "Refinement complete.")
        except Exception as exc:
            self._status["ProcessModelUpdate"] = StepStatus.ERROR
            self._status["StateModelRefinement"] = StepStatus.ERROR
            return self._handle_exc("StateModelRefinement", exc)

    def run_control_model(self) -> dict:
        if self._state_model is None:
            return self._prereq_error("ControlModelCreation", "StateModelRefinement")
        self._status["ControlModelCreation"] = StepStatus.RUNNING
        self._status["ControlModelUpdate"] = StepStatus.RUNNING
        try:
            # TODO: wire up real control-model module once available
            self._status["ControlModelCreation"] = StepStatus.SKIPPED  # ← was DONE
            self._status["ControlModelUpdate"] = StepStatus.SKIPPED  # ← was DONE
            return self._result(
                "ControlModelCreation", "Control model not yet implemented."
            )
        except Exception as exc:
            self._status["ControlModelCreation"] = StepStatus.ERROR
            self._status["ControlModelUpdate"] = StepStatus.ERROR
            return self._handle_exc("ControlModelCreation", exc)

    def run_validation(self) -> dict:
        step = "ValidationAndVerification"
        if self._state_model is None:
            return self._prereq_error(step, "StateModelRefinement")
        self._status[step] = StepStatus.RUNNING
        try:
            validation_module = self.modules.get_validation_module()
            if validation_module is None:
                self._status[step] = StepStatus.SKIPPED  # ← was DONE
                return self._result(step, "No validation module configured.")
            validation_module.validate(state_model=self._state_model)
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
        for runner, check_step in (
            (
                lambda: self.run_preprocessing(
                    start_datetime, end_datetime, store_interim_results
                ),
                "Preprocessing",
            ),
            (self.run_aggregation, "Aggregation"),
            (
                lambda: self.run_generation_or_integration(state_model),
                "StateModelCreation",
            ),
            (self.run_refinement_and_update, "StateModelRefinement"),
        ):
            r = runner()
            if self._status[check_step] == StepStatus.ERROR:
                raise RuntimeError(r["msg"])
        self.run_validation()
        return self._state_model

    # ── Private helpers ───────────────────────────────────────────────────

    def _invalidate_downstream(self, completed_step: str):
        idx = self.STEPS.index(completed_step) + 1
        for step in self.STEPS[idx:]:
            if self._status[step] in (StepStatus.DONE, StepStatus.SKIPPED):
                self._status[step] = StepStatus.IDLE

    def _prereq_error(self, step: str, requires: str) -> dict:
        self._status[step] = StepStatus.ERROR
        msg = f"Cannot run '{step}': run '{requires}' first."
        self._errors[step] = msg
        return self._result(step, msg)

    def _handle_exc(self, step: str, exc: Exception) -> dict:
        self._status[step] = StepStatus.ERROR
        tb = traceback.format_exc()
        self._errors[step] = f"{type(exc).__name__}: {exc}\n{tb}"
        return self._result(step, self._errors[step])

    def _result(self, step: str, msg: str) -> dict:
        return {"step": step, "status": self._status[step], "msg": msg}

    # ── source lookup ─────────────────────────────────────────────────────

    def _sources_by_name(self) -> dict:
        """Map source_name → SourceDataProcessing; names must be unique."""
        modules = self.modules.get_preprocessing_module().source_specific_modules
        mapping = {src.source_name: src for src in modules}
        if len(mapping) != len(modules):
            raise ValueError(
                "Duplicate source_name values — interim results cannot "
                "be mapped back unambiguously."
            )
        return mapping

    # ── resume ────────────────────────────────────────────────────────────

    def load_interim(
        self,
        stage: InterimStage,
        run_dir=None,
        load_upstream: bool = True,
        strict: bool = True,
    ) -> dict:
        """Restore executor state from stored interim results.

        Clears everything first (reset), then fills all stages up to `stage`
        and marks them DONE, so the next run_* call continues downstream.

        Example: executor.load_interim(InterimStage.STANDARDIZATION)
                 executor.run_preprocessing_step()
        """
        step = self._STAGE_BINDING[stage][0]
        try:
            reader = (
                InterimResultReader(run_dir)
                if run_dir
                else InterimResultReader.latest(self.interim_writer.config.base_path)
            )
        except (FileNotFoundError, ValueError) as exc:
            return self._fail(step, f"Cannot load interim results: {exc}")

        # Guard: stored column names must match the current mapper configuration
        current = mapper_fingerprint(
            self.modules.get_preprocessing_module().source_specific_modules
        )
        stored = reader.fingerprint
        if stored is not None and stored != current:
            message = (
                f"Mapper configuration changed (stored={stored}, "
                f"current={current}) — interim column names are incompatible."
            )
            if strict:
                return self._fail(step, message)
            logger.warning("[StepExecutor] %s", message)

        self.reset()
        sources_by_name = self._sources_by_name()

        target_stages = stages_upto(stage) if load_upstream else (stage,)
        loaded: list[str] = []
        for candidate in target_stages:
            dfs = reader.read_all(candidate)
            if not dfs:
                if candidate is stage:
                    return self._fail(
                        step,
                        f"No stored data for stage '{candidate.value}' "
                        f"in {reader.run_dir}.",
                    )
                continue  # upstream is best-effort
            self._restore_stage(candidate, dfs, sources_by_name, reader)
            self._status[self._STAGE_BINDING[candidate][0]] = StepStatus.DONE
            loaded.append(candidate.value)

        self._start_datetime = (
            reader.manifest.get("start_datetime") or self._start_datetime
        )
        self._end_datetime = reader.manifest.get("end_datetime") or self._end_datetime
        # Keep writing into the same run directory
        self.interim_writer.config.run_dir = reader.run_dir
        self.interim_writer._run_dir = reader.run_dir

        return self._result(step, f"Loaded {', '.join(loaded)} from {reader.run_dir}.")

    def _restore_stage(
        self,
        stage: InterimStage,
        dfs: dict,
        sources_by_name: dict,
        reader: InterimResultReader,
    ) -> None:
        """Write loaded DataFrames into the matching cache attribute."""
        attribute = self._STAGE_BINDING[stage][1]
        restored: dict = {}
        for source_name, df in dfs.items():
            source = sources_by_name.get(source_name)
            if source is None:
                logger.warning(
                    "[StepExecutor] Unknown source '%s' in interim results — skipped.",
                    source_name,
                )
                continue
            if stage is InterimStage.STANDARDIZATION:
                # Standardization carries non-DataFrame state alongside the DF
                meta = reader.read_meta(stage, source_name) or {}
                static_refs = [
                    tuple(entry) for entry in meta.get("static_refinements", [])
                ]
                restored[source] = (df, static_refs)
            else:
                restored[source] = df
        setattr(self, attribute, restored)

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

        remaining = [
            (
                InterimStage.RAW_PREPROCESSING,
                lambda: self.run_raw_preprocessing(
                    store_interim_results=store_interim_results
                ),
            ),
            (
                InterimStage.STANDARDIZATION,
                lambda: self.run_standardization(store_interim_results),
            ),
            (
                InterimStage.PREPROCESSING,
                lambda: self.run_preprocessing_step(store_interim_results),
            ),
            (
                InterimStage.AGGREGATION,
                lambda: self.run_aggregation(store_interim_results),
            ),
        ]
        index = STAGE_ORDER.index(stage)
        for candidate, runner in remaining:
            if STAGE_ORDER.index(candidate) <= index:
                continue
            outcome = runner()
            if outcome["status"] == StepStatus.ERROR:
                raise RuntimeError(outcome["msg"])

        for runner, check_step in (
            (
                lambda: self.run_generation_or_integration(state_model),
                "StateModelCreation",
            ),
            (self.run_refinement_and_update, "StateModelRefinement"),
        ):
            outcome = runner()
            if self._status[check_step] == StepStatus.ERROR:
                raise RuntimeError(outcome["msg"])
        self.run_validation()
        return self._state_model

    def _fail(self, step: str, msg: str) -> dict:
        self._status[step] = StepStatus.ERROR
        self._errors[step] = msg
        return self._result(step, msg)
