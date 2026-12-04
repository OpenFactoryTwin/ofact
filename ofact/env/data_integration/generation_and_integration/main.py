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

from abc import ABCMeta
from typing import TYPE_CHECKING, Optional


from ofact.env.data_integration.pipeline_module import PipelineModule

if TYPE_CHECKING:
    import pandas as pd
    from ofact.twin.state_model.model import StateModel
    from ofact.env.data_integration.generation_and_integration.integration.sm_update import (
        StateModelUpdate,
    )
    from ofact.env.data_integration.preprocessing.main import SourceDataProcessing
    from ofact.env.data_integration.generation_and_integration.object_collection import (
        ObjectsCollection,
    )
    from ofact.env.data_integration.generation_and_integration.sm_model_creation_and_update import (
        StateModelCreationAndUpdate,
    )


class StateModelGenerationOrDataIntegration(PipelineModule, metaclass=ABCMeta):
    def __init__(
        self,
        objects_collections: dict[set[SourceDataProcessing], ObjectsCollection],
        state_model_generation_or_data_integration: StateModelCreationAndUpdate,
    ):
        """

        Parameters
        ----------
        objects_collections: dict[set[SourceDataProcessing], ObjectsCollection]
        state_model_generation_or_data_integration: StateModelCreationAndUpdate
        """
        self.objects_collection_modules: dict[
            set[SourceDataProcessing], ObjectsCollection
        ] = objects_collections
        self.state_model_generation_or_data_integration_module: StateModelCreationAndUpdate = state_model_generation_or_data_integration

        super().__init__(
            sub_modules=[
                objects_collections,
                state_model_generation_or_data_integration,
            ]
        )

    def set_interim_writer(self, writer) -> None:
        """Forward the run-owned writer to every ObjectsCollection module."""
        for objects_collection_module in self.objects_collection_modules.values():
            objects_collection_module.set_interim_writer(writer)

    def get_state_model(
        self, sources_preprocessed_event_logs: dict[SourceDataProcessing, pd.DataFrame]
    ) -> Optional[StateModel]:
        """
        (1) Collect the objects from one or more event logs and
        (2) generate the state model.

        Parameters
        ----------
        sources_preprocessed_event_logs: dict[SourceDataProcessing, PreprocessedEventLog]
        """

        # 1. Execute Object Collection
        # the object cache is a per-run scratchpad shared by the sources; a
        # re-run of the generation on the same pipeline must not mix in
        # objects of the previous run, otherwise every object appears twice
        # and the state model registers other Process objects than the ones
        # the ProcessExecutions carry
        for objects_collection_module in self.objects_collection_modules.values():
            objects_collection_module.object_cache.clear()

        state_model = None
        for phase, (
            source_specific_modules_set,
            objects_collection_module,
        ) in enumerate(self.objects_collection_modules.items()):  # ToDo: next
            if len(source_specific_modules_set) == 1:
                preprocessed_event_log = sources_preprocessed_event_logs[
                    set(source_specific_modules_set).pop()
                ]
            elif len(source_specific_modules_set) > 1:
                raise NotImplementedError("merge required")
            else:
                raise Exception("source_specific_modules_set is empty")

            if preprocessed_event_log.empty:
                continue

            objects_from_event_log = (
                objects_collection_module.get_objects_from_event_log(
                    preprocessed_event_log
                )
            )

            # 2. Execute SM Generation
            if phase == 0:
                state_model = self.state_model_generation_or_data_integration_module.get_state_model(
                    *objects_from_event_log
                )
            else:
                state_model = self.state_model_generation_or_data_integration_module.extend_state_model(
                    state_model, *objects_from_event_log
                )
            print(f"Generation Phase {phase} passed")

        return state_model

    def update_state_model(
        self, sources_preprocessed_event_logs: dict[SourceDataProcessing, pd.DataFrame]
    ) -> Optional[StateModel]:
        """
        (1) Collect the objects from one or more event logs and
        (2) update the state model.

        Parameters
        ----------
        sources_preprocessed_event_logs: dict[SourceDataProcessing, PreprocessedEventLog]
        """

        # 1. Execute Object Collection

        for phase, (
            source_specific_modules_set,
            objects_collection_module,
        ) in enumerate(self.objects_collection_modules.items()):  # ToDo: next
            if len(source_specific_modules_set) == 1:
                preprocessed_event_log = sources_preprocessed_event_logs[
                    set(source_specific_modules_set).pop()
                ]
            elif len(source_specific_modules_set) > 1:
                raise NotImplementedError("merge required")
            else:
                raise Exception("source_specific_modules_set is empty")

            if preprocessed_event_log.empty:
                continue

            objects_collection_module.get_objects_from_event_log(preprocessed_event_log)

        # 2. Data Integration
        instantiated_resources = (
            self.state_model_generation_or_data_integration_module.update_state_model()
        )
        self.state_model_generation_or_data_integration_module: StateModelUpdate
        state_model = self.state_model_generation_or_data_integration_module._change_handler._state_model

        return state_model
