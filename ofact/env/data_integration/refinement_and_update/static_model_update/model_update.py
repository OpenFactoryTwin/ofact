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

# This file was developed with AI assistance.

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ofact.env.data_integration.refinement_and_update.static_model_update.process_model import (
    ProcessModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model import (
    ProcessTimeModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.transition_model import (
    TransitionModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model import (
    ResourceModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.resource_availability_model import (
    ResourceAvailabilityModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_failure_model_update import (
    ResourceFailureModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.transformation_model import (
    TransformationModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.quality_model import (
    QualityModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.sales_model import (
    SalesModelUpdate,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

if TYPE_CHECKING:
    from ofact.twin.state_model.processes import ProcessExecution
    from ofact.twin.state_model.model import StateModel


class StaticModelsUpdate:  # ToDo: renaming (sales model - how to name them)
    process_model_update_class = ProcessModelUpdate
    sales_model_update_class = SalesModelUpdate
    process_time_model_update_class = ProcessTimeModelUpdate
    transition_model_update_class = TransitionModelUpdate
    resource_model_update_class = ResourceModelUpdate
    resource_failure_model_update_class = ResourceFailureModelUpdate
    resource_availability_model_update_class = ResourceAvailabilityModelUpdate
    transformation_model_update_class = TransformationModelUpdate
    quality_model_update_class = QualityModelUpdate

    def __init__(
        self,
        state_model_object_handling,
        object_cache,
        project_path: str,
        process_time_model_parameters: dict = None,
        process_time_model_review_path: Optional[Path] = None,
        transition_model_review_path: Optional[Path] = None,
        resource_model_review_path: Optional[Path] = None,
        availability_overrides_path: Optional[Path] = None,
        schedule_export_path: Optional[Path] = None,
    ):
        self.project_path = project_path
        self.availability_overrides_path = availability_overrides_path
        self.schedule_export_path = schedule_export_path

        self._process_model_update = type(self).process_model_update_class(object_cache)
        self._sales_model_update = type(self).sales_model_update_class(
            state_model_object_handling
        )

        # Only pass kwargs that are explicitly set (not None);
        # omitting them lets ProcessTimeModelUpdate use its own defaults (T-0321)
        pt_kwargs: dict = {
            keyword: process_time_model_parameters[setting]
            for setting, keyword in (
                ("process_time_distribution_type", "model_type"),
                ("process_time_outlier_handling", "outlier_handling"),
                ("process_time_dominance_band", "dominance_band"),
                ("process_time_dominance_share", "dominance_share"),
            )
            if process_time_model_parameters.get(setting) is not None
        }
        if process_time_model_review_path is not None:
            # review artifact beside the pipeline spec (ADR 0048)
            pt_kwargs["review_overrides_path"] = process_time_model_review_path
        self._process_time_model_update = type(self).process_time_model_update_class(
            **pt_kwargs
        )

        # review artifact beside the pipeline spec (ADR 0058)
        self._transition_model_update = type(self).transition_model_update_class(
            review_overrides_path=transition_model_review_path
        )
        self._resource_model_update = type(self).resource_model_update_class(
            state_model_object_handling,
            review_overrides_path=resource_model_review_path,
        )
        self._resource_availability_model_update = type(
            self
        ).resource_availability_model_update_class(
            availability_overrides_path=availability_overrides_path,
            schedule_export_path=schedule_export_path,
        )
        self._resource_failure_model_update = type(
            self
        ).resource_failure_model_update_class()
        self._transformation_model_update = type(
            self
        ).transformation_model_update_class()
        self._quality_model_update = type(self).quality_model_update_class()

    def update(self, state_model: StateModel):
        process_executions_plan = self._get_process_executions_plan(
            state_model=state_model
        )

        self._process_model_update.create_model(
            process_executions_plan, state_model=state_model
        )
        self._update_process_models(process_executions_plan, state_model=state_model)
        self._sales_model_update.create_model(
            None, process_executions_plan, state_model=state_model
        )

        self._update_resource_models(process_executions_plan, state_model=state_model)

    def _get_process_executions_plan(
        self, state_model: StateModel
    ) -> list[ProcessExecution]:
        process_executions = state_model.get_process_executions_list(
            event_type=ProcessExecutionTypes.PLAN
        )
        return [pe for pe in process_executions if pe.check_plan()]

    def _update_process_models(self, process_executions_plan, state_model: StateModel):
        # Group executions by process
        process_process_executions = {}
        for process_execution in process_executions_plan:
            process = process_execution.process
            process_process_executions.setdefault(process, []).append(process_execution)

        for process, process_executions in process_process_executions.items():
            self._process_time_model_update.create_model(
                process=process,
                process_executions=process_executions,
                state_model=state_model,
            )
            self._quality_model_update.create_model(
                process=process,
                process_executions=process_executions,
                state_model=state_model,
            )
            self._resource_model_update.create_model(
                process=process,
                process_executions=process_executions,
                state_model=state_model,
            )
            self._transition_model_update.create_model(
                process=process,
                process_executions=process_executions,
                state_model=state_model,
            )
            self._transformation_model_update.create_model(
                process=process,
                process_executions=process_executions,
                state_model=state_model,
            )

    def _update_resource_models(self, process_executions_plan, state_model: StateModel):
        resource_process_executions = {}
        for process_execution in process_executions_plan:
            resources = process_execution.get_resources()
            for resource in resources:
                resource_process_executions.setdefault(resource, []).append(
                    process_execution
                )

        for resource, process_executions in resource_process_executions.items():
            self._resource_availability_model_update.create_model(
                resource, process_executions, state_model=state_model
            )
            self._resource_failure_model_update.create_model(
                resource, process_executions, state_model=state_model
            )

        # one schedule file per run — written once after all resources (ADR 0045)
        self._resource_availability_model_update.export_derived_schedule()
