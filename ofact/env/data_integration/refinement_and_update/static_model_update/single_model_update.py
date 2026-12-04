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

from abc import ABC


class StaticModelUpdate(ABC):
    def create_model(self, related_entity, process_executions, state_model):
        pass

    def update_model(self, related_entity, process_executions, state_model):
        pass


class ProcessSubModelUpdate(StaticModelUpdate):
    def create_model(self, process, process_executions, state_model):
        pass

    def update_model(self, process, process_executions, state_model):
        pass


class ResourceModelUpdate(StaticModelUpdate):
    def create_model(self, resource, process_executions, state_model):
        pass

    def update_model(self, resource, process_executions, state_model):
        pass
