# data_integration/pipeline/environment.py
# This file was developed with AI assistance.
"""Environment adapter — owns no execution order, delegates to PipelineRun.

Example: pipeline.update_state_model(state_model) -> StateModel
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from ofact.env.environment import Environment
from ofact.env.data_integration.interim import InterimResultsConfig
from ofact.env.data_integration.pipeline_type import PipelineType
from ofact.env.data_integration.pipeline.run import PipelineRun
from ofact.env.data_integration.pipeline.assembly import build_pipeline_modules
from ofact.env.data_integration.preprocessing.classification.subtype_review import (
    default_subtype_overrides_path,
)
from ofact.planning_services.model_generation.persistence import serialize_state_model


class ModelGenerationAndIntegrationPipeline:
    """Base facade for MODEL_GENERATION and DATA_INTEGRATION entry points."""

    #: Subclasses set this instead of overriding _get_pipeline_type() (both work).
    PIPELINE_TYPE: Optional[PipelineType] = None

    def __init__(
        self,
        data_source_entry_mapper_path: Path,
        project_path: Path,
        progress_tracker=None,
        state_model=None,
        change_handler=None,
        interim_results=False,
    ):
        self.progress_tracker = progress_tracker
        self._project_path = project_path
        self.pipeline_type = self._get_pipeline_type()

        modules, storage_paths = build_pipeline_modules(
            data_source_entry_mapper_path,
            project_path,
            pipeline_type=self.pipeline_type,
            state_model=state_model,
            change_handler=change_handler,
        )
        self.run = PipelineRun(
            modules,
            self.pipeline_type,
            storage_paths,
            interim_results,
            subtype_overrides_path=default_subtype_overrides_path(
                data_source_entry_mapper_path
            ),
        )

    def _get_pipeline_type(self) -> PipelineType:
        """Override in legacy subclasses, or set PIPELINE_TYPE instead."""
        if self.PIPELINE_TYPE is None:
            raise NotImplementedError(
                f"{type(self).__name__} must set PIPELINE_TYPE or override _get_pipeline_type()."
            )
        return self.PIPELINE_TYPE

    # ── backwards-compatible attribute surface ───────────────────────────────
    @property
    def executor(self):
        return self.run

    @property
    def pipeline_modules(self):
        return self.run.modules

    @property
    def storage_paths(self) -> dict:
        return self.run.storage_paths

    @property
    def _state_model(self):
        return self.run.state_model

    # ── execution ────────────────────────────────────────────────────────────
    def track_progress(self, progress_level: float) -> None:
        if self.progress_tracker is not None:
            self.progress_tracker.announce(progress_level)

    def _execute_generation_or_integration(
        self,
        state_model=None,
        start_datetime: Optional[datetime] = None,
        end_datetime: Optional[datetime] = None,
        store_interim_results: bool = False,
    ):
        return self.run.run_all(
            state_model=state_model,
            start_datetime=start_datetime,
            end_datetime=end_datetime,
            store_interim_results=store_interim_results,
        )

    def store_results(self, file_name: str = "generated_model") -> None:
        target = Path(self._project_path) / "models" / "state" / f"{file_name}.xlsx"
        serialize_state_model(
            state_model=self.run.state_model,
            target_file_path=target,
            serialization_required=True,
            dynamics=False,
        )


class DataIntegrationPipeline(Environment):
    def __init__(
        self,
        data_source_entry_mapper_path: Path,
        project_path: Path,
        progress_tracker=None,
        state_model=None,
        change_handler=None,
        start_time=None,
        interim_results: InterimResultsConfig | bool = False,
    ):
        Environment.__init__(self, change_handler=change_handler, start_time=start_time)
        from ofact.env.data_integration.pipeline import (
            create_pipeline_run,
        )  # avoid cycle

        self._project_path = project_path
        self.progress_tracker = progress_tracker
        self.pipeline_type = PipelineType.DATA_INTEGRATION
        self.run = create_pipeline_run(  # ← single construction path
            data_source_entry_mapper_path,
            project_path,
            pipeline_type=self.pipeline_type,
            state_model=state_model,
            change_handler=change_handler,
            interim_results=interim_results,  # ← was silently dropped before
        )

    # Backwards compatibility for existing callers
    @property
    def executor(self):
        return self.run

    @property
    def pipeline_modules(self):
        return self.run.modules

    def track_progress(self, progress_level: float) -> None:
        if self.progress_tracker is not None:
            self.progress_tracker.announce(progress_level)

    def add_change_handler(self, change_handler):
        super().add_change_handler(change_handler)
        for module in self.run.modules.get_all_modules():
            if hasattr(module, "add_change_handler"):
                module.add_change_handler(change_handler)

    def update_state_model(
        self,
        state_model,
        start_datetime: Optional[datetime] = None,
        end_datetime: Optional[datetime] = None,
        store_interim_results: bool = False,
    ):
        return self.run.run_all(
            state_model=state_model,
            start_datetime=start_datetime,
            end_datetime=end_datetime,
            store_interim_results=store_interim_results,
        )

    def store_results(self, file_name: str = "generated_model") -> None:
        target = Path(self._project_path) / "models" / "state" / f"{file_name}.xlsx"
        serialize_state_model(
            state_model=self.run.state_model,
            target_file_path=target,
            serialization_required=True,
            dynamics=False,
        )


class AutoModelGenerationPipeline(ModelGenerationAndIntegrationPipeline):
    """Pipeline that generates a StateModel from the data sources (ADR 0047).

    The generation counterpart of ``DataIntegrationPipeline``; moved from the former
    ``env/auto_model_generation/pipeline.py``.
    """

    def _get_pipeline_type(self):
        return PipelineType.MODEL_GENERATION

    def get_state_model(self, store_interim_results: bool = False):
        """
        Handle one to n data sources in a pipeline to get one model as output ...

        Parameters
        ----------
        store_interim_results: a boolean to indicate if the interim results should be stored
        """
        return self._execute_generation_or_integration(
            store_interim_results=store_interim_results
        )
