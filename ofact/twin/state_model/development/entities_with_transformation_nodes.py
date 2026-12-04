# Imports Part 1: Standard Imports
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Union, Optional, List, Dict, Tuple

# Imports Part 2: PIP Imports
import pandas as pd

# Imports Part 3: Project Imports
from ofact.twin.state_model.entities import Part, Resource, StationaryResource
from ofact.twin.state_model.helpers.helpers import convert_to_datetime
from ofact.twin.state_model.process_models import (
    ResourceModel,
    ResourceGroup,
    EntityTransformationNode,
    TransformationModel,
    EntityTransformationNodeTransformationTypes,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.process_models import DTModel

logging.debug("DigitalTwin/processes")


class EntitiesWithTransformationNodesList:
    def __init__(
        self,
        process_execution,
        entities_with_entity_transformation_node: List[Tuple],
        etn_specification=True,
    ):
        self.process_execution = process_execution
        if etn_specification:
            entities_with_entity_transformation_node = (
                self._specify_entity_transformation_nodes(
                    entities_with_entity_transformation_node
                )
            )
        entities, entity_transformation_nodes = list(
            zip(*entities_with_entity_transformation_node)
        )
        self.entities: List[Union[Part, Resource]] = list(entities)
        self.entity_transformation_nodes: List[Optional[EntityTransformationNode]] = (
            list(entity_transformation_nodes)
        )

    def _specify_entity_transformation_nodes(
        self, resources_used_or_parts_involved
    ) -> List[Tuple[Resource, Optional[EntityTransformationNode]]]:
        """Specify the entity_transformation_nodes of the resources used"""

        if resources_used_or_parts_involved is None:
            return []

        new_resources_used_or_parts_involved = []
        entity_transformation_nodes_used = []
        process = self.process_execution.process
        for resource_or_part_tuple in resources_used_or_parts_involved:
            resource_or_part_tuple = _get_resource_or_part_tuple(
                resource_or_part_tuple=resource_or_part_tuple,
                process_execution=self.process_execution,
                class_name=self.process_execution.__class__.__name__,
            )

            new_resources_parts_tuples = (
                process.get_entity_with_entity_transformation_node(
                    entity=resource_or_part_tuple[0]
                )
            )

            if resource_or_part_tuple in new_resources_parts_tuples:
                new_resources_or_parts_tuple = resource_or_part_tuple
            else:
                new_resources_or_parts_tuple = new_resources_parts_tuples[0]

            if len(new_resources_or_parts_tuple) == 2:
                if (
                    new_resources_or_parts_tuple[1] in entity_transformation_nodes_used
                    and new_resources_or_parts_tuple[1].amount == 1
                ):
                    entity_description = [
                        (entity.identification, entity.name)
                        for entity in resources_used_or_parts_involved
                    ]
                    raise NotImplementedError(
                        f"[{self.__class__.__name__}] "
                        f"Entity Transformation can only be used one time for process "
                        f"'{process.name}' with entities '{entity_description}' ... "
                        f"{self.process_execution.executed_start_time} "
                        f"{self.process_execution.executed_end_time}"
                    )

                entity_transformation_nodes_used.append(new_resources_or_parts_tuple[1])

            new_resources_used_or_parts_involved.append(
                (new_resources_or_parts_tuple[0], None)
            )

        return new_resources_used_or_parts_involved

    def get_entity_tuple_list(self):
        entities_tuple_list = [
            (entity, self.entity_transformation_nodes[index])
            if self.entity_transformation_nodes[index] is not None
            else (entity,)
            for index, entity in enumerate(self.entities)
        ]
        return entities_tuple_list

    def get_entities(self):
        return self.entities.copy()

    def update(self, entities_with_entity_transformation_node):
        # format checking
        if not isinstance(entities_with_entity_transformation_node, list):
            raise ValueError(
                f"[{self.__class__.__name__}] The resource value should have the type list, "
                f"but has the type '{type(entities_with_entity_transformation_node)}'"
            )

        if not entities_with_entity_transformation_node:
            return None

        return entities_with_entity_transformation_node

    def add(self):
        pass  # ToDo

    def remove(self):
        pass  # ToDo

    def _get_standardized_entities_with_entity_transformation_node(
        self, entities_with_entity_transformation_node, entity_class
    ):
        if (
            isinstance(entities_with_entity_transformation_node[0], tuple)
            and 1 <= len(entities_with_entity_transformation_node[0]) <= 2
        ):
            pass
        elif isinstance(entities_with_entity_transformation_node, list) and isinstance(
            entities_with_entity_transformation_node[0][0], entity_class
        ):
            entities_with_entity_transformation_node = [
                (entity,) for entity in entities_with_entity_transformation_node
            ]
        else:
            raise ValueError(
                f"[{self.__class__.__name__}] "
                f"Given part '{entities_with_entity_transformation_node}' are available "
                f"in the false format"
            )

        entities_with_entity_transformation_node_clean = _delete_doubles(
            lst_of_tuples=entities_with_entity_transformation_node
        )

        return entities_with_entity_transformation_node_clean

    def get_entities_matching_to_transformation_types(
        self,
        allowed_transformation_types: (
            List[EntityTransformationNodeTransformationTypes]
        ),
        not_allowed_transformation_types: (
            List[EntityTransformationNodeTransformationTypes]
        ),
    ) -> List[Union[Part, Resource]]:

        entities_matching_to_transformation_types: List[Union[Part, Resource]] = []
        for index, entity_transformation_node in enumerate(
            self.entity_transformation_nodes
        ):
            if entity_transformation_node is not None:
                transformation_type = entity_transformation_node.transformation_type

                if (
                    transformation_type in allowed_transformation_types
                    and transformation_type not in not_allowed_transformation_types
                ):
                    entities_matching_to_transformation_types.append(
                        self.entities[index]
                    )

        return entities_matching_to_transformation_types


class PartsWithTransformationNodesList(EntitiesWithTransformationNodesList):
    def update(self, entities_with_entity_transformation_node: List[Tuple]):
        entities_with_entity_transformation_node = super().update(
            entities_with_entity_transformation_node
        )
        if entities_with_entity_transformation_node is None:
            return

        # check only the first element of the tuple
        entities_with_entity_transformation_node_clean = (
            self._get_standardized_entities_with_entity_transformation_node(
                entities_with_entity_transformation_node, Part
            )
        )
        # ToDo: comparison with resources ...
        process = self.process_execution.process
        if self.process_execution.check_plan():
            all_parts_usable = all(
                [
                    process.check_possible_input_part(part_tuple[0])
                    for part_tuple in entities_with_entity_transformation_node_clean
                ]
            )
        elif self.process_execution.check_actual():
            all_parts_usable = all(
                [
                    process.check_possible_output_part(part_tuple[0])
                    for part_tuple in entities_with_entity_transformation_node_clean
                    if part_tuple[1].io_behaviour.name != "CREATED"
                ]
            )
            if all_parts_usable:
                all_parts_usable = all(
                    [
                        process.check_possible_input_part(part_tuple[0])
                        for part_tuple in entities_with_entity_transformation_node_clean
                        if part_tuple[1].io_behaviour.name == "CREATED"
                    ]
                )

        else:
            debug_str = (
                f"[{self.__class__.__name__}] The updating of the parts_involved attribute failed"
                f"for the process: '{process.name}' because the event_type is not usable \n"
                f"'{[part_tuple[0].name for part_tuple in entities_with_entity_transformation_node]}'"
            )
            logging.debug(debug_str)
            raise Exception(debug_str)

        if not all_parts_usable:
            entities_not_usable = [
                (part_tuple[0].name, process.check_possible_input_part(part_tuple[0]))
                for part_tuple in entities_with_entity_transformation_node_clean
                if part_tuple[1].io_behaviour.name == "CREATED"
            ]

            debug_str = (
                f"[{self.__class__.__name__}] "
                f"The updating of the part attribute failed because not all entities usable "
                f"for the process: '{process.name}' \n "
                f"'{entities_not_usable}' (Entity Name, Usability)"
            )
            logging.debug(debug_str)
            raise Exception(debug_str)

        entities_with_entity_transformation_node = (
            entities_with_entity_transformation_node_clean
        )

        raise NotImplementedError("Not implemented yet")
        self.entities
        self.entity_transformation_nodes


class ResourcesWithTransformationNodesList(EntitiesWithTransformationNodesList):
    def update(self, entities_with_entity_transformation_node: List[Tuple]):

        # check only the first element of the tuple
        resources_used_clean = (
            self._get_standardized_entities_with_entity_transformation_node(
                entities_with_entity_transformation_node, Resource
            )
        )
        process = self.process_execution.process
        all_resources_usable = all(
            [
                process.check_ability_to_perform_process_as_resource(resource_tuple[0])
                for resource_tuple in resources_used_clean
            ]
        )

        if not all_resources_usable:
            resources_not_usable = [
                (
                    resource_tuple[0].name,
                    type(resource_tuple[0]),
                    process.check_ability_to_perform_process_as_resource(
                        resource_tuple[0]
                    ),
                )
                for resource_tuple in resources_used_clean
            ]

            debug_str = (
                f"[{self.__class__.__name__}] "
                f"The updating of the resources_used attribute failed because not all resources usable "
                f"for the process: '{process.name}' \n "
                f"'{resources_not_usable}' (Resource Name, Resource Type, Usability)"
            )
            logging.debug(debug_str)
            raise Exception(debug_str)

        # update the entity_transformation_nodes for unfilled elements
        resources_used_with_etn = self._specify_entity_transformation_nodes(
            resources_used_clean
        )

        raise NotImplementedError("Not implemented yet")
        self.entities
        self.entity_transformation_nodes

        self._resources_used = resources_used_with_etn
