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
This file was developed with AI assistance.
#############################################################

Shared hand-off state for object collection. Defines TimeExpression (how a source encodes event time) and
CollectionContext, the single object written by the table-preparation step and read by the object-level and
collection phases. It carries the event log, the detected time expression, all resolved column names,
and every artifact pre-computed in phase A (per-order frame, entity frames, execution groups) —
no logic, only shared data.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from dataclasses import dataclass, field

import pandas as pd

from ofact.twin.state_model.basic_elements import ProcessExecutionTypes


@dataclass
class ExecutionView:
    """One logical process execution table: all columns describing ONE execution id column,
    restricted to the rows of ONE event type.

    Row variant:    one execution id column; PLAN/ACTUAL separated by the EVENT_TYPE column.
    Paired variant: one execution id column per event type in the same row; the event type is a
                    static mapping value per column and both columns reference each other via
                    connected_process_execution.
    Example: dsm1 -> a single PLAN view holding the whole event log.
    """

    event_type: ProcessExecutionTypes
    execution_id_column: str
    df: pd.DataFrame
    connected_execution_id_column: Optional[str] = None
    event_time_single_column: Optional[str] = None
    event_time_trace_column: Optional[str] = None
    execution_start_time_column: Optional[str] = None
    execution_end_time_column: Optional[str] = None
    groups: list = field(default_factory=list)


class TimeExpression(Enum):
    """
    SINGLE_EVENT: Event is a single event
    START_OR_END_EVENT: Event is the start OR the end
    START_AND_END_EVENT: Event is BOTH start AND end of different executions
    (executed subsequently by the same resource)
    EXECUTION: Start and End of the Execution are in the row
    """

    SINGLE_EVENT = "Single Event"
    START_OR_END_EVENT = "Start or End Event"
    START_AND_END_EVENT = "Start and End Event"
    EXECUTION = "Execution"


class CollectionContext:
    """
    Table-level hand-off between the table-preparation step (writer) and the
    object-level phase (reader). Holds only state that is genuinely shared
    between the two sides.
    """

    def __init__(self, source_name: str):
        # shared identifier (used by table preparation for logging and by the
        # object level for the default process/execution names)
        self.source_name = source_name

        # --- populated during table preparation, read by the object level ---
        self.df: Optional[pd.DataFrame] = None
        self.time_expression: Optional[TimeExpression] = None
        self.resource_mappings: list[str] = []
        # resources built as own entities; origin/destination are only referenced by an event
        self.resource_id_columns: list[str] = []
        self.part_mappings: list[str] = []
        self.entry_mapper_dict: dict = {}
        self.attribute_columns: dict = {}

        self._col_event_time_single: Optional[str] = None
        self._col_event_time_trace: Optional[str] = None
        self._col_execution_start_time: Optional[str] = None
        self._col_execution_end_time: Optional[str] = None
        self._col_execution_id: Optional[str] = None
        self._col_event_type: Optional[str] = None
        self._execution_id_columns: list[str] = []
        self._execution_views: list[ExecutionView] = []

        self._col_customer: Optional[str] = None
        self._col_origin: Optional[str] = None
        self._col_destination: Optional[str] = None
        self._col_main_resource: Optional[str] = None
        self._col_resulting_quality: Optional[str] = None
        self._col_product_classes: Optional[str] = None
        self._order_columns: list[str] = []
        self._feature_columns: list[str] = []
        self._process_columns_all: list[str] = []
        self._number_columns: list[str] = []
        self._individual_attribute_columns: list[str] = []

        self._col_order_numbers_of_product_classes: Optional[str] = None
        self._orders: Optional[pd.DataFrame] = (
            None  # one row per order, all scalars pre-aggregated
        )
        self._order_feature_names: dict = {}
        self._order_individual_attributes: dict = {}

        # pre-computed entity tables (one row per entity id), consumed by the object level
        self._resource_entity_frames: list[pd.DataFrame] = []
        self._part_entity_frames: list[pd.DataFrame] = []
        self._origin_resource_ids: list = []
        self._destination_resource_ids: list = []
        self._main_resource_ids: list = []

        # process name -> concrete process class (Process' / ValueAddedProcess')
        self._process_class_by_name: dict = {}

        # resource name -> concrete resource class string
        # (StationaryResource' / NonStationaryResource', ADR 0040)
        self._resource_class_by_name: dict = {}
