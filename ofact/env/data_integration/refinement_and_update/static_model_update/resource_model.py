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

from ofact.env.data_integration.refinement_and_update.static_model_update.single_model_update import (
    ProcessSubModelUpdate,
)
from ofact.twin.state_model.processes import Process, ProcessExecution


class ResourceModelUpdate(ProcessSubModelUpdate):
    def __init__(self, state_model_object_handling):
        self.state_model_object_handling = state_model_object_handling

    def create_model(
        self, process: Process, process_executions: list[ProcessExecution], state_model
    ):
        def _resource_group_key(pe):
            return (
                tuple(sorted(pe.get_resources(), key=lambda r: r.name)),
                pe.main_resource,
            )

        resource_groups_list = list(
            {_resource_group_key(pe) for pe in process_executions}
        )

        resource_groups = self.state_model_object_handling.get_resource_group(
            resource_groups_list, name=process.name
        )

        resource_model = process.resource_controller.resource_model
        resource_model.resource_groups = resource_groups

    def update_model(
        self, process: Process, process_executions: list[ProcessExecution], state_model
    ):
        pass
