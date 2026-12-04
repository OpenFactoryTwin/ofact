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

from datetime import datetime
from typing import TYPE_CHECKING, Optional, Union, List, Tuple, Dict

from ofact.twin.state_model.entities import (
    WorkStation,
    ActiveMovingResource,
    PassiveMovingResource,
)
from ofact.twin.model_learning.data_processing.dt_sample_extraction import (
    DTLeadTimeSampleExtraction,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.state_model.processes import (
        ProcessExecution,
        Process,
        EntityTransformationNode,
    )
    from ofact.twin.state_model.entities import (
        Part,
        Resource,
        StationaryResource,
        Warehouse,
        ConveyorBelt,
        NonStationaryResource,
    )
    from ofact.twin.state_model.sales import Order

    resources_typing_hint = Union[
        Resource,
        StationaryResource,
        WorkStation,
        Warehouse,
        ConveyorBelt,
        NonStationaryResource,
        ActiveMovingResource,
        PassiveMovingResource,
    ]


class ControlSampleExtraction(DTLeadTimeSampleExtraction):
    def _get_unique_id(self, process_execution: ProcessExecution):
        external_identifications = (
            process_execution.get_external_identifications_name_space("static_model")
        )
        if len(external_identifications) >= 1:
            id_ = external_identifications[0]
            if len(external_identifications) > 1:
                print(
                    "Warning: The process execution contains more than one external identification. \n"
                    f"Only the first one will be used: {id_} \n"
                    f"The following are available: {external_identifications}"
                )

        else:
            raise Exception(
                "Warning: The process execution contains more no external identification."
            )

        return id_

    def _get_features(
        self,
        event_type,
        process: Process,
        origin: resources_typing_hint,
        destination: resources_typing_hint,
        resulting_quality: float,
        order: Order,
        parts_involved: list[tuple[Part, EntityTransformationNode]],
        resources_used: list[tuple[resources_typing_hint, EntityTransformationNode]],
        main_resource: resources_typing_hint,
        executed_start_time: datetime,
        executed_end_time: datetime,
        source_application: str,
        domain_specific_attributes: Dict,
    ) -> Dict[str, object]:

        features_process = self._get_feature_process(process=process)

        # origin: irrelevant for the learning task
        # destination: irrelevant for the learning task
        # resulting_quality: irrelevant for the learning task

        # order
        features_orders = self._get_feature_order(
            order=order,
            start_datetime=executed_start_time,
            end_datetime=executed_start_time,
        )

        # parts_involved
        features_parts_involved = self._get_feature_parts_involved(
            parts_involved=parts_involved
        )

        # resources_used
        features_resources_used = self._get_feature_resources_used(
            resources_used=resources_used,
            executed_start_time=executed_start_time,
            executed_end_time=executed_end_time,
            event_type=event_type,
            order=order,
            main_resource=main_resource,
        )
        feature_executed_start_time = self._get_feature_executed_start_time(
            executed_start_time=executed_start_time
        )

        # main_resource: used within resources_used
        # executed_end_time: used within executed_start_time
        # source_application: probably irrelevant
        # domain_specific_attributes: maybe later relevant

        features = (
            features_process
            | features_orders
            | features_parts_involved
            | features_resources_used
            | feature_executed_start_time
        )

        return features

    def _get_feature_process(self, process: Optional[Process]) -> dict[str, object]:
        return {}

    def _get_feature_order(
        self,
        order: Optional[Order],
        start_datetime: Optional[datetime],
        end_datetime: Optional[datetime],
    ) -> dict[str, object]:
        # get last process execution of the order

        return {}

    def _get_order_standard_features(
        self,
        order: Optional[Order],
        start_datetime: Optional[datetime],
        end_datetime: Optional[datetime],
    ):
        return {}

    def _get_feature_parts_involved(
        self, parts_involved: Optional[List[Tuple[Part, EntityTransformationNode]]]
    ) -> Dict[str, object]:
        return {}

    def _get_feature_resources_used(
        self,
        resources_used: (
            Optional[List[Tuple[resources_typing_hint, EntityTransformationNode]]]
        ),
        executed_start_time: Optional[datetime],
        executed_end_time: Optional[datetime],
        event_type: Optional,
        order: Optional[Order],
        main_resource: Optional[resources_typing_hint],
    ) -> Dict[str, object]:

        return {}

    def _get_feature_executed_start_time(
        self, executed_start_time: Optional[datetime]
    ) -> dict[str, object]:

        return {}
