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

from ofact.twin.state_model.model import StateModel

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ofact.env.data_integration.generation_and_integration.main import (
        StateModelGenerationOrDataIntegration,
    )


class StateModelCreationAndUpdate:
    def __init__(
        self,
        generation_and_integration_module: Optional[
            StateModelGenerationOrDataIntegration
        ] = None,
    ):
        self._generation_and_integration_module: Optional[
            StateModelGenerationOrDataIntegration
        ] = generation_and_integration_module

    def set_superior_module(self, generation_and_integration_module):
        self._generation_and_integration_module = generation_and_integration_module

    def get_state_model(
        self,
        entity_types,
        plant,
        parts,
        obstacles,
        stationary_resources,
        passive_moving_resources,
        active_moving_resources,
        entity_transformation_nodes,
        processes,
        process_executions,
        order_pool,
        customer_base,
        features,
        feature_clusters,
    ) -> StateModel:
        pass

    def extend_state_model(
        self,
        state_model: StateModel,
        entity_types,
        plant,
        parts,
        obstacles,
        stationary_resources,
        passive_moving_resources,
        active_moving_resources,
        entity_transformation_nodes,
        processes,
        process_executions,
        order_pool,
        customer_base,
        features,
        feature_clusters,
    ) -> StateModel:
        pass

    #############
    #### XOR ####
    ############

    def update_state_model(self):
        pass
