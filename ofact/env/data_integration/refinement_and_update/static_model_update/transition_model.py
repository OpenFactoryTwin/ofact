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

from ofact.env.data_integration.refinement_and_update.static_model_update.single_model_update import (
    ProcessSubModelUpdate,
)
from ofact.twin.state_model.processes import Process, ProcessExecution


class TransitionModelUpdate(ProcessSubModelUpdate):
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
        transition_model.possible_origins = origins
        if None in destinations:
            destinations.remove(None)
        transition_model.possible_destinations = destinations
        # origins / destinations stay in the transition model; the resource groups
        # keep the resources used (a transport needs no warehouse, T-0324)

    def update_model(
        self, process: Process, process_executions: list[ProcessExecution], state_model
    ):
        pass
