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

import logging

from ofact.env.data_integration.refinement_and_update.static_model_update.single_model_update import (
    ProcessSubModelUpdate,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.transition_model_review import (
    TRANSITION_KEYS,
    load_transition_model_overrides,
    save_transition_proposals,
)
from ofact.twin.state_model.processes import Process, ProcessExecution

logger = logging.getLogger(__name__)


class TransitionModelUpdate(ProcessSubModelUpdate):
    """Derives the possible origins and destinations of a ``Process``.

    With a review artifact path (ADR 0058) the derived origins and destinations
    are frozen into the artifact as proposal; a reviewed override of the
    ``Process`` replaces them.
    """

    def __init__(self, review_overrides_path=None) -> None:
        self.review_overrides_path = review_overrides_path

    def create_model(
        self, process: Process, process_executions: list[ProcessExecution], state_model
    ):
        origins = list(
            set(process_execution.origin for process_execution in process_executions)
        )
        destinations = list(
            set(
                process_execution.destination
                for process_execution in process_executions
            )
        )
        if not origins and not destinations:  # assumption
            origins = [process_executions[0].main_resource]  # ToDo: origin/ destination
            destinations = [process_executions[0].main_resource]

        transition_model = process.transition_controller.transition_model
        if None in origins:
            origins.remove(None)
        if None in destinations:
            destinations.remove(None)
        if self.review_overrides_path:
            origins, destinations = self._freeze_and_apply_review(
                process, origins, destinations, state_model
            )
        transition_model.possible_origins = origins
        transition_model.possible_destinations = destinations
        # origins / destinations stay in the transition model; the resource groups
        # keep the resources used (a transport needs no warehouse, T-0324)

    def update_model(
        self, process: Process, process_executions: list[ProcessExecution], state_model
    ):
        pass

    def _freeze_and_apply_review(self, process, origins, destinations, state_model):
        """Freeze the proposal of ``process``; a reviewed override replaces it."""
        save_transition_proposals(
            self.review_overrides_path,
            {
                process.name: {
                    "origins": sorted(resource.name for resource in origins),
                    "destinations": sorted(resource.name for resource in destinations),
                }
            },
        )
        override = (
            load_transition_model_overrides(self.review_overrides_path).get("overrides")
            or {}
        ).get(process.name)
        if not override:
            return origins, destinations

        resources_by_name = {
            resource.name: resource for resource in state_model.get_all_resources()
        }
        reviewed = {"origins": origins, "destinations": destinations}
        for key in TRANSITION_KEYS:
            if key not in override:
                continue
            unknown = [n for n in override[key] if n not in resources_by_name]
            if unknown:
                logger.warning(
                    "Transition model override of '%s' names unknown resources "
                    "%s — ignored.",
                    process.name,
                    unknown,
                )
            reviewed[key] = [
                resources_by_name[n] for n in override[key] if n in resources_by_name
            ]
        return reviewed["origins"], reviewed["destinations"]
