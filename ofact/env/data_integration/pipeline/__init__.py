# data_integration/pipeline/__init__.py
# This file was developed with AI assistance.
"""Public pipeline API.

Example: run = create_pipeline_run(mapper_path, project_path,
                                   PipelineType.MODEL_GENERATION, interim_results=True)
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ofact.env.data_integration.interim import InterimResultsConfig
from ofact.env.data_integration.pipeline.assembly import (
    PipelineModules,
    build_pipeline_modules,
    get_pipeline_modules,
)
from ofact.env.data_integration.pipeline.environment import (
    AutoModelGenerationPipeline,
    DataIntegrationPipeline,
    ModelGenerationAndIntegrationPipeline,
)
from ofact.env.data_integration.pipeline.module import PipelineModule
from ofact.env.data_integration.pipeline.run import (
    PipelineRun,
    StepExecutor,
    StepStatus,
)
from ofact.env.data_integration.pipeline_type import PipelineType
from ofact.env.data_integration.preprocessing.classification.subtype_review import (
    default_subtype_overrides_path,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
    default_availability_overrides_path,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model_review import (
    default_process_time_model_overrides_path,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model_review import (
    default_resource_model_overrides_path,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.transition_model_review import (
    default_transition_model_overrides_path,
)

_AVAILABILITY_REVIEW_MODES = ("interactive", "auto")
_PROCESS_TIME_MODEL_REVIEW_MODES = ("interactive", "auto")
_TRANSITION_MODEL_REVIEW_MODES = ("interactive", "auto")
_RESOURCE_MODEL_REVIEW_MODES = ("interactive", "auto")


def _yaml_spec(spec_path: Path) -> dict:
    """The pipeline spec as dict; empty for a missing file or an Excel spec.

    The review keys exist only in YAML specs, so an Excel data source model
    keeps all reviews disabled.
    """
    if Path(spec_path).suffix.lower() not in (".yaml", ".yml"):
        return {}
    try:
        return yaml.safe_load(Path(spec_path).read_text()) or {}
    except FileNotFoundError:
        return {}


def _availability_review_mode(spec_path: Path) -> str | None:
    """The 'Availability Review' key of the spec's general section (ADR 0045).

    "interactive" pauses the pipeline on a pending review, "auto" approves it
    without pausing, a missing or null key disables the step — so existing
    projects keep their behavior until they opt in.
    """
    spec = _yaml_spec(spec_path)
    value = (spec.get("general") or {}).get("Availability Review") or None
    if value is not None and value not in _AVAILABILITY_REVIEW_MODES:
        raise ValueError(
            f"Invalid 'Availability Review' value {value!r} in {spec_path}: "
            f"expected {' or '.join(_AVAILABILITY_REVIEW_MODES)} or null."
        )
    return value


def _process_time_model_review_mode(spec_path: Path) -> str | None:
    """The 'Process Time Model Review' key of the spec's general section (ADR 0048).

    Same mechanics as 'Availability Review': "interactive" pauses the pipeline
    on a pending review, "auto" approves without pausing, a missing or null
    key disables the step.
    """
    spec = _yaml_spec(spec_path)
    value = (spec.get("general") or {}).get("Process Time Model Review") or None
    if value is not None and value not in _PROCESS_TIME_MODEL_REVIEW_MODES:
        raise ValueError(
            f"Invalid 'Process Time Model Review' value {value!r} in "
            f"{spec_path}: expected "
            f"{' or '.join(_PROCESS_TIME_MODEL_REVIEW_MODES)} or null."
        )
    return value


def _transition_model_review_mode(spec_path: Path) -> str | None:
    """The 'Transition Model Review' key of the spec's general section (ADR 0058).

    Same mechanics as 'Process Time Model Review': "interactive" pauses the
    pipeline on a pending review, "auto" approves without pausing, a missing or
    null key disables the step.
    """
    spec = _yaml_spec(spec_path)
    value = (spec.get("general") or {}).get("Transition Model Review") or None
    if value is not None and value not in _TRANSITION_MODEL_REVIEW_MODES:
        raise ValueError(
            f"Invalid 'Transition Model Review' value {value!r} in "
            f"{spec_path}: expected "
            f"{' or '.join(_TRANSITION_MODEL_REVIEW_MODES)} or null."
        )
    return value


def _resource_model_review_mode(spec_path: Path) -> str | None:
    """The 'Resource Model Review' key of the spec's general section (ADR 0058).

    Same mechanics as 'Transition Model Review'.
    """
    spec = _yaml_spec(spec_path)
    value = (spec.get("general") or {}).get("Resource Model Review") or None
    if value is not None and value not in _RESOURCE_MODEL_REVIEW_MODES:
        raise ValueError(
            f"Invalid 'Resource Model Review' value {value!r} in "
            f"{spec_path}: expected "
            f"{' or '.join(_RESOURCE_MODEL_REVIEW_MODES)} or null."
        )
    return value


def create_pipeline_run(
    data_source_entry_mapper_path: Path,
    project_path: Path,
    pipeline_type: PipelineType,
    state_model=None,
    change_handler=None,
    interim_results: InterimResultsConfig | bool = False,
) -> PipelineRun:
    """Load config → build modules → return a runnable PipelineRun."""
    pipeline_modules, storage_paths = build_pipeline_modules(
        data_source_entry_mapper_path,
        project_path,
        pipeline_type=pipeline_type,
        state_model=state_model,
        change_handler=change_handler,
    )

    # Anchor the interim base path to the project even when export is off, so a
    # later enable(True) or load_interim() resolves the same directory.
    config = InterimResultsConfig.from_flag(
        interim_results,
        base_path=Path(project_path) / "data" / "interim",
        file_format="xlsx",
        run_subfolder=True,
        checkpoint=True,
    )

    return PipelineRun(
        pipeline_modules,
        pipeline_type,
        storage_paths,
        config,
        subtype_overrides_path=default_subtype_overrides_path(
            data_source_entry_mapper_path
        ),
        availability_overrides_path=default_availability_overrides_path(
            data_source_entry_mapper_path
        ),
        availability_review_mode=_availability_review_mode(
            data_source_entry_mapper_path
        ),
        process_time_model_review_path=default_process_time_model_overrides_path(
            data_source_entry_mapper_path
        ),
        process_time_model_review_mode=_process_time_model_review_mode(
            data_source_entry_mapper_path
        ),
        transition_model_review_path=default_transition_model_overrides_path(
            data_source_entry_mapper_path
        ),
        transition_model_review_mode=_transition_model_review_mode(
            data_source_entry_mapper_path
        ),
        resource_model_review_path=default_resource_model_overrides_path(
            data_source_entry_mapper_path
        ),
        resource_model_review_mode=_resource_model_review_mode(
            data_source_entry_mapper_path
        ),
    )


create_step_executor = create_pipeline_run  # backwards-compatible alias

__all__ = [
    "PipelineModule",
    "PipelineModules",
    "PipelineRun",
    "PipelineType",
    "StepStatus",
    "DataIntegrationPipeline",
    "AutoModelGenerationPipeline",
    "build_pipeline_modules",
    "create_pipeline_run",
    # deprecated aliases
    "StepExecutor",
    "create_step_executor",
    "get_pipeline_modules",
    "DataIntegrationPipeline",
    "ModelGenerationAndIntegrationPipeline",
]
