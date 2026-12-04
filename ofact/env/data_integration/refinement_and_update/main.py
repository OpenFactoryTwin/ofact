from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline_module import PipelineModule

if TYPE_CHECKING:
    from ofact.env.data_integration.refinement_and_update.static_model_update.model_update import (
        StaticModelsUpdate,
    )
    from ofact.env.data_integration.refinement_and_update.refinement import (
        StateModelRefinement,
    )
    from ofact.twin.state_model.model import StateModel


class StateModelRefinementAndUpdate(PipelineModule):
    def __init__(
        self,
        process_model_update_module: Optional[StaticModelsUpdate] = None,
        refinement_module: Optional[StateModelRefinement] = None,
    ):
        self._refinement_module: StateModelRefinement = refinement_module
        self._process_model_update_module: Optional[StaticModelsUpdate] = (
            process_model_update_module
        )

        super().__init__(sub_modules=[refinement_module, process_model_update_module])

    def get_refined_and_updated_state_model(
        self, state_model: StateModel, pipeline_type
    ):

        if (
            self._process_model_update_module is not None
            and pipeline_type == PipelineType.MODEL_GENERATION
        ):
            self._process_model_update_module.update(state_model)

        if self._refinement_module is not None:
            state_model = self._refinement_module.refine_state_model(state_model)

        return state_model
