# data_integration/pipeline/assembly.py
# This file was developed with AI assistance.
"""Assembly: data-source configuration → wired pipeline module graph.

Stateless, runs once. Execution lives in pipeline/run.py.

Example: build_pipeline_modules(mapper_path, project, PipelineType.MODEL_GENERATION)
         -> (PipelineModules, storage_paths)
"""

from __future__ import annotations

from pathlib import Path

from ofact.env.data_integration.generation_and_integration.generation.sm_object_generation import (
    StateModelObjectGeneration,
)
from ofact.env.data_integration.generation_and_integration.generation.state_model_creation import (
    StateModelCreation,
)
from ofact.env.data_integration.cache import (
    ObjectCacheAutoModelling,
    ObjectCacheDataIntegration,
)
from ofact.env.data_integration.generation_and_integration.integration.sm_object_provision import (
    StateModelObjectProvision,
)
from ofact.env.data_integration.generation_and_integration.integration.sm_update import (
    StateModelUpdate,
)
from ofact.env.data_integration.generation_and_integration.main import (
    StateModelGenerationOrDataIntegration,
)
from ofact.env.data_integration.generation_and_integration.object_collection import (
    ObjectsCollection,
)
from ofact.env.data_integration.mapper_initialization import (
    get_data_transformation_model,
)
from ofact.env.data_integration.pipeline_type import PipelineType
from ofact.env.data_integration.preprocessing.adapter.table import DataAdapter
from ofact.env.data_integration.preprocessing.classification.subtype_review import (
    default_subtype_overrides_path,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
    default_availability_overrides_path,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.schedule_export import (
    default_schedule_export_path,
)
from ofact.env.data_integration.preprocessing.main import (
    Preprocessing,
    SourceDataProcessing,
)
from ofact.env.data_integration.refinement_and_update.main import (
    StateModelRefinementAndUpdate,
)
from ofact.env.data_integration.refinement_and_update.refinement import (
    RefinementOperator,
    RefinementOperatorOptions,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.model_update import (
    StaticModelsUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_model import (
    ProcessModelUpdate,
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


class PipelineModules:
    """Container for the four stage modules — unchanged from pipeline.py."""

    def __init__(
        self,
        preprocessing_module,
        generation_or_integration_module,
        refinement_and_update_module,
        validation_module,
    ):
        self.preprocessing_module: Preprocessing = preprocessing_module
        self.generation_or_integration_module: StateModelGenerationOrDataIntegration = (
            generation_or_integration_module
        )
        self.refinement_and_update_module: StateModelRefinementAndUpdate = (
            refinement_and_update_module
        )
        self.validation_module = validation_module

    def get_all_modules(self):
        return [
            self.preprocessing_module,
            self.generation_or_integration_module,
            self.refinement_and_update_module,
            self.validation_module,
        ]

    def get_preprocessing_module(self):
        return self.preprocessing_module

    def get_generation_or_integration_module(self):
        return self.generation_or_integration_module

    def get_refinement_and_update_module(self):
        return self.refinement_and_update_module

    def get_validation_module(self):
        return self.validation_module


def _optional_float(value) -> float | None:
    """A spec setting as float; None when not set or not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number  # NaN of an empty cell


def build_pipeline_modules(
    data_source_entry_mapper_path: Path,
    project_path: Path,
    pipeline_type: PipelineType,
    state_model=None,
    change_handler=None,
) -> tuple[PipelineModules, dict]:
    (
        sources,
        general_objects,
        storage_paths,
        aggregation_combinations_with_connection,
    ) = get_data_transformation_model(
        data_source_entry_mapper_path, project_path, pipeline_type=pipeline_type
    )

    # subtype review artifact beside the pipeline spec (ADR 0041)
    subtype_overrides_path = default_subtype_overrides_path(
        data_source_entry_mapper_path
    )

    # availability review artifact beside the pipeline spec (ADR 0045)
    availability_overrides_path = default_availability_overrides_path(
        data_source_entry_mapper_path
    )

    # process time model review artifact beside the pipeline spec (ADR 0048)
    process_time_model_review_path = default_process_time_model_overrides_path(
        data_source_entry_mapper_path
    )

    # transition model review artifact beside the pipeline spec (ADR 0058)
    transition_model_review_path = default_transition_model_overrides_path(
        data_source_entry_mapper_path
    )
    resource_model_review_path = default_resource_model_overrides_path(
        data_source_entry_mapper_path
    )

    # derived schedule file in the project's resource-model directory (ADR 0045)
    schedule_export_path = default_schedule_export_path(project_path)

    # general elements
    if pipeline_type == PipelineType.MODEL_GENERATION:
        object_cache = ObjectCacheAutoModelling()
        state_model_object_handling = StateModelObjectGeneration()
    elif pipeline_type == PipelineType.DATA_INTEGRATION:
        object_cache = ObjectCacheDataIntegration()
        state_model_object_handling = StateModelObjectProvision(
            state_model, object_cache, change_handler
        )
    else:
        raise ValueError("pipeline_type must be 'generation' or 'integration'")

    # generation_or_integration_module
    sources_adapters: dict[SourceDataProcessing, DataAdapter] = {}
    source_specific_modules: list[SourceDataProcessing] = []
    for source in sources:
        adapter = source["adapter"]
        state_model_data_processing = SourceDataProcessing(
            standardization_module=source["standardization_class"],
            preprocessing_module=source["preprocessing_class"],
            data_entry_mapper=source["data_entry_mappings"],
            source_name=source["name"],
        )

        #  sources_modules.append((source["name"],
        #                                 source["name_space"],
        #                                 adapter,
        #                                 state_model_data_processing))

        sources_adapters[state_model_data_processing] = adapter
        source_specific_modules.append(state_model_data_processing)

    source_application_name = Path(project_path).name

    objects_collections_modules: dict[set[SourceDataProcessing], ObjectsCollection] = {}
    for source_specific_module in source_specific_modules:  # ToDo: check alternatives
        objects_collection_class = general_objects["Objects Collection"]
        data_entry_mapper = source_specific_module.data_entry_mapper
        objects_collection_module = objects_collection_class(
            state_model_object_handling=state_model_object_handling,
            data_entry_mapper=data_entry_mapper,
            source_application_name=source_application_name,
            source_name=source_specific_module.source_name,
            object_cache=object_cache,
            pipeline_type=pipeline_type,
            subtype_overrides_path=subtype_overrides_path,
        )

        objects_collections_modules[frozenset([source_specific_module])] = (
            objects_collection_module
        )

    if pipeline_type == PipelineType.MODEL_GENERATION:
        state_model_generation_or_data_integration_class = general_objects[
            "State Model Creation"
        ]
        state_model_generation_or_data_integration_module: StateModelCreation = (
            state_model_generation_or_data_integration_class()
        )
    elif pipeline_type == PipelineType.DATA_INTEGRATION:
        state_model_generation_or_data_integration_class = general_objects[
            "State Model Update"
        ]

        state_model_generation_or_data_integration_module: StateModelUpdate = (
            state_model_generation_or_data_integration_class(
                object_cache=object_cache,
                change_handler=change_handler,
                state_model=state_model,
                source_application_name=source_application_name,
            )
        )

    preprocessing_module = Preprocessing(
        sources_adapters=sources_adapters,
        source_specific_modules=source_specific_modules,
    )

    generation_or_integration_module = StateModelGenerationOrDataIntegration(
        objects_collections=objects_collections_modules,
        state_model_generation_or_data_integration=state_model_generation_or_data_integration_module,
    )
    for _, objects_collections_module in objects_collections_modules.items():
        objects_collections_module.set_superior_module(generation_or_integration_module)
    state_model_generation_or_data_integration_module.set_superior_module(
        generation_or_integration_module
    )

    # refinement_and_update_module
    process_model_update_class: ProcessModelUpdate = general_objects[
        "Process Model Update"
    ]

    # Read optional Process Time Model overrides
    _dist_type = general_objects.get("process_time_distribution_type")
    _oh_raw = general_objects.get("process_time_outlier_handling")

    # Normalise outlier_handling to bool | None
    if isinstance(_oh_raw, bool):
        _outlier_handling = _oh_raw
    elif isinstance(_oh_raw, str):
        _outlier_handling = (
            True
            if _oh_raw.lower() == "true"
            else False
            if _oh_raw.lower() == "false"
            else None
        )
    else:
        _outlier_handling = None

    process_time_model_parameters = {
        "process_time_distribution_type": _dist_type,
        "process_time_outlier_handling": _outlier_handling,
        # dominant value rule (ADR 0057): band and share, None keeps the defaults
        "process_time_dominance_band": _optional_float(
            general_objects.get("process_time_dominance_band")
        ),
        "process_time_dominance_share": _optional_float(
            general_objects.get("process_time_dominance_share")
        ),
    }

    process_model_update_module: StaticModelsUpdate = process_model_update_class(
        state_model_object_handling=state_model_object_handling,
        object_cache=object_cache,
        project_path=project_path,
        process_time_model_parameters=process_time_model_parameters,
        process_time_model_review_path=process_time_model_review_path,
        transition_model_review_path=transition_model_review_path,
        resource_model_review_path=resource_model_review_path,
        availability_overrides_path=availability_overrides_path,
        schedule_export_path=schedule_export_path,
    )

    resources_refinement_operator = RefinementOperator(
        refinement_operator_option=RefinementOperatorOptions.TRANSITION
    )
    refinement_operators = [
        resources_refinement_operator
    ]  # ToDo: should be chosen elsewhere
    refinement_module = general_objects["State Model Refinement"](refinement_operators)

    refinement_and_update_module = StateModelRefinementAndUpdate(
        process_model_update_module, refinement_module
    )
    # validation_module
    validation_module = None

    pipeline_modules = PipelineModules(
        preprocessing_module,
        generation_or_integration_module,
        refinement_and_update_module,
        validation_module,
    )

    return pipeline_modules, storage_paths


# Backwards-compatible alias
get_pipeline_modules = build_pipeline_modules
