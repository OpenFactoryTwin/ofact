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

from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model_review import (
    GROUP_KEYS,
    load_resource_model_overrides,
    save_resource_model_proposals,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.single_model_update import (
    ProcessSubModelUpdate,
)
from ofact.twin.state_model.basic_elements import DigitalTwinObject
from ofact.twin.state_model.process_models import ResourceGroup
from ofact.twin.state_model.processes import Process, ProcessExecution

logger = logging.getLogger(__name__)


def entity_types_by_name(state_model) -> dict:
    """The Entity Types of the State Model and of its Resources by name."""
    entity_types = {
        entity_type.name: entity_type for entity_type in state_model.get_entity_types()
    }
    for resource in state_model.get_all_resources():
        entity_types.setdefault(resource.entity_type.name, resource.entity_type)
    return entity_types


class ResourceModelUpdate(ProcessSubModelUpdate):
    """Derives the Resource Groups of a ``Process``.

    With a review artifact path (ADR 0058) the derived groups are frozen into
    the artifact as proposal; a reviewed override replaces all groups of the
    ``Process``.
    """

    def __init__(self, state_model_object_handling, review_overrides_path=None):
        self.state_model_object_handling = state_model_object_handling
        self.review_overrides_path = review_overrides_path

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
        if self.review_overrides_path:
            resource_groups = self._freeze_and_apply_review(
                process, resource_groups, state_model
            )

        resource_model = process.resource_controller.resource_model
        resource_model.resource_groups = resource_groups

    def _freeze_and_apply_review(self, process, resource_groups, state_model):
        """Freeze the proposal of ``process``; a reviewed override replaces it."""
        save_resource_model_proposals(
            self.review_overrides_path,
            {
                process.name: [
                    {
                        key: [entity_type.name for entity_type in getattr(group, key)]
                        for key in GROUP_KEYS
                    }
                    for group in resource_groups
                ]
            },
        )
        override = (
            load_resource_model_overrides(self.review_overrides_path).get("overrides")
            or {}
        ).get(process.name)
        if not override:
            return resource_groups

        entity_types = entity_types_by_name(state_model)
        unknown = sorted(
            {
                name
                for group in override
                for key in GROUP_KEYS
                for name in group.get(key) or []
                if name not in entity_types
            }
        )
        if unknown:
            logger.warning(
                "Resource model override of '%s' names unknown entity types %s "
                "— ignored.",
                process.name,
                unknown,
            )
            return resource_groups
        return [
            self._resource_group(process, group, entity_types) for group in override
        ]

    @staticmethod
    def _resource_group(process, group: dict, entity_types: dict) -> ResourceGroup:
        """A Resource Group of reviewed Entity Types, named like the derived ones."""
        group_name = process.name + str(DigitalTwinObject.get_next_id())
        return ResourceGroup(
            resources=[entity_types[name] for name in group.get("resources") or []],
            main_resources=[
                entity_types[name] for name in group.get("main_resources") or []
            ],
            external_identifications={"static_model": ["_" + group_name + "_rg"]},
        )

    def update_model(
        self, process: Process, process_executions: list[ProcessExecution], state_model
    ):
        pass
