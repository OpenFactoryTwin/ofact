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

Phases B & C of object collection plus the ObjectsCollection orchestrator. ObjectLevelPhase (phase B) instantiates
the state-model objects — resources, parts, orders, processes and process executions — from the artifacts prepared
in phase A, touching only the object cache and the state-model handler.
CollectionPhase (phase C) gathers all cached objects into the final result tuple.
ObjectsCollection wires the three phases over one shared CollectionContext and runs them in order (A → B → C).
"""

# This file was developed with AI assistance.

from __future__ import annotations

import itertools
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Optional

import pandas as pd

from ofact.env.data_integration.cache import ObjectCacheAutoModelling
from ofact.env.data_integration.generation_and_integration.helper import get_attr_value
from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.errors import PipelineDataError
from ofact.env.data_integration.interim import InterimResultWriter, InterimStage
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogProcessExecutionAttributes,
    EventLogStandardClasses,
    EventLogResourceAttributes,
)
from ofact.env.data_integration.generation_and_integration.integration.sm_object_provision import (
    set_value,
)
from ofact.twin.state_model.basic_elements import (
    SourceApplicationTypes,
    ProcessExecutionTypes,
)
from ofact.twin.state_model.model import StateModel
from ofact.twin.state_model.processes import ValueAddedProcess
from ofact.twin.state_model.entities import EntityType

from .collection_context import CollectionContext, TimeExpression, ExecutionView
from .table_preparation import (
    TablePreparation,
    _check_in_columns,
    _get_column_name,
    _coerce_attribute_value,
    _first_with_marker,
    _as_int,
    _nan_to_none,
)

if TYPE_CHECKING:
    from ofact.env.data_integration.preprocessing.data_entry_mapping import (
        DataEntryMapping,
    )
    from ofact.env.data_integration.generation_and_integration.main import (
        StateModelGenerationOrDataIntegration,
    )
    from ofact.env.data_integration.generation_and_integration.generation.sm_object_generation import (
        StateModelObjectGeneration,
    )
    from ofact.env.data_integration.generation_and_integration.integration.sm_object_provision import (
        StateModelObjectProvision,
    )
    from ofact.twin.state_model.entities import Entity
    from ofact.twin.state_model.processes import Process

# ─────────────────────────────────────────────────────────────────────────────
# Module-level column helpers
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class _OrderDatePolicy:
    """
    Pipeline-constant decision (resolved once) of WHERE each order date comes from.

    Every date field has up to two sources, exactly as in the former inline logic:
      * its dedicated attribute column (used only when the column exists AND its
        mapping is 'required' for the current pipeline), and
      * an event-time fallback (earliest / latest event, or executed start / end).

    ..._from_attribute -> read the attribute column
    ..._has_fallback   -> no attribute column at all: use the event-time fallback
    (both False        -> attribute column exists but is not required: leave unset)
    """

    order_date_from_attribute: bool  # else: earliest event time

    set_release_date_planned: bool  # only ever from the attribute column

    release_date_actual_from_attribute: bool
    release_date_actual_has_fallback: bool

    delivery_date_planned_from_attribute: bool  # else: latest event (not executed)

    delivery_date_actual_from_attribute: bool
    delivery_date_actual_has_fallback: bool


@dataclass
class _ProcessExecutionBuildContext:
    """
    Loop-invariant configuration for ONE ExecutionView (one execution id column, one event type),
    resolved once in _prepare_process_execution_context and consumed per execution group.
    """

    event_type: ProcessExecutionTypes
    execution_id_column_name: str
    connected_execution_id_column_name: Optional[str]
    part_tag_execution_id_column_name: str  # PLAN id column the parts are tagged with
    part_columns_in_execution: list
    event_time_single_column_name: Optional[str]
    event_time_trace_column_name: Optional[str]
    execution_start_time_column_name: Optional[str]
    execution_end_time_column_name: Optional[str]
    event_trace: Optional[
        pd.Series
    ]  # time-ordered trace of THIS view (START_AND_END_EVENT)
    process_id_column_names: list
    resulting_quality_column_name: Optional[str]
    origin_column_name: Optional[str]
    destination_column_name: Optional[str]
    order_id_column_name: str
    number_of_process_executions_name: Optional[str]
    times_required: bool
    resource_columns_in_execution: list
    individual_attributes_column_names: list
    individual_attribute_names: Optional[list]
    main_resource_column_name: Optional[str] = None  # ADR 0033


# ═════════════════════════════════════════════════════════════════════════════
# PHASE B — object level
# ═════════════════════════════════════════════════════════════════════════════


class ObjectLevelPhase:
    """
    PHASE B (object level, only touches the object cache / state model handler).

    Builds resources, parts, orders, processes and process executions from the
    artifacts produced in phase A.
    """

    def __init__(
        self,
        ctx: CollectionContext,
        object_cache: ObjectCacheAutoModelling,
        state_model_object_handling: "StateModelObjectGeneration | StateModelObjectProvision",
        pipeline_type: Optional[PipelineType],
        source_application_name: str,
    ):
        self.ctx = ctx
        self.object_cache = object_cache
        self.state_model_object_handling = state_model_object_handling
        self.pipeline_type = pipeline_type
        self.source_application_name = source_application_name

        # PLAN executions by external execution id, so an ACTUAL view can link its counterpart
        self._plan_executions_by_execution_id: dict[str, list] = {}

    def run(self):
        self._build_resources()
        self._build_parts()
        self._build_orders()

        if self.pipeline_type == PipelineType.MODEL_GENERATION:
            self._build_processes()
        elif self.pipeline_type == PipelineType.DATA_INTEGRATION:
            self._cache_processes()
        print("Processes created")

        self._build_process_executions()
        print("Process Executions created")

    # ── resources and parts ──────────────────────────────────────────────────

    def _build_resources(self):
        """Instantiate resources from the entity tables pre-built in phase A.

        Origin/destination resources are only *referenced* by events; they are
        added afterwards from the cache (or created as a fallback).
        """
        for entity_frame in self.ctx._resource_entity_frames:
            self._instantiate_entities("resource", entity_frame)
        self._get_origin_and_destination_resources()

    def _build_parts(self):
        """Instantiate parts from the entity tables pre-built in phase A."""
        for entity_frame in self.ctx._part_entity_frames:
            self._instantiate_entities("part", entity_frame)

    def _instantiate_entities(self, kind, entity_frame):
        """Create the domain objects from one pre-aggregated entity table.

        One table row = one physical entity id. ``number`` says how many identical
        units it stands for:
          * resources are pooled (one resource object with ``minimum_number_available``),
          * parts are individual objects, so one Part is created per counted unit,
            each tagged with the execution ids the entity took part in.
        """
        for entity in entity_frame.itertuples(index=False):
            entity_id = entity.entity_id

            # skip missing ids ("nan" string / None / float NaN)
            if entity_id == "nan" or entity_id is None or entity_id != entity_id:
                continue

            try:
                number = int(entity.number)
            except (ValueError, TypeError):
                number = 1

            if kind == "resource":
                resource_attributes = {
                    attr.string: val
                    for attr in EventLogResourceAttributes
                    if (val := getattr(entity, attr.string, None)) is not None
                }
                self._handle_resource(
                    entity_id,
                    entity.entity_type,
                    situated_in_id=entity.situated_in,
                    tags=[],
                    take_existing=True,
                    minimum_number_available=number,
                    resource_attributes=resource_attributes,
                )
            else:
                # one Part object per counted unit; execution tags ARE applied
                for _ in range(number):
                    self._handle_part(
                        entity_id,
                        entity.entity_type,
                        situated_in_id=entity.situated_in,
                        tags=entity.tags,
                        part_individual_attributes=entity.individual_attributes,
                    )

    def _get_origin_and_destination_resources(self):
        """Take origin/destination resources from the cache (created earlier if needed)."""
        ctx = self.ctx
        for stationary_resource_id in ctx._origin_resource_ids:
            self._handle_resource(stationary_resource_id, take_existing=True)
        for stationary_resource_id in ctx._destination_resource_ids:
            self._handle_resource(stationary_resource_id, take_existing=True)
        for stationary_resource_id in ctx._main_resource_ids:
            self._handle_resource(stationary_resource_id, take_existing=True)

    def _handle_resource(
        self,
        resource_id,
        resource_type_id=None,
        situated_in_id=None,
        take_existing: bool = False,
        tags=None,
        minimum_number_available: int = 1,
        resource_attributes: Optional[dict] = None,
    ):
        """Instantiate a StationaryResource or ActiveMovingResource if not
        already available for the id and take_existing True.

        The concrete class follows the bipartite mobility classification
        (ADR 0040): ids classified mobile are created as ActiveMovingResource,
        everything else as StationaryResource (legacy behavior).
        """
        resource_id = str(resource_id)
        class_name = self._resolve_resource_state_model_class(resource_id)
        create = (
            self.state_model_object_handling.get_active_moving_resource
            if class_name == "ActiveMovingResource"
            else self.state_model_object_handling.get_stationary_resource
        )

        resource_type_id = (
            resource_type_id if resource_type_id is not None else resource_id
        )
        entity_type = self.object_cache.get_object(
            class_name="EntityType", id_=resource_type_id
        )
        if entity_type is None:
            print("ResourceTypeID: ", resource_type_id)
            entity_type = self.state_model_object_handling.get_entity_type(
                name=resource_type_id
            )
            self.object_cache.cache_object(
                class_name="EntityType",
                external_id=resource_type_id,
                sm_object=entity_type,
            )

        if situated_in_id is not None:
            situated_in = self.state_model_object_handling.get_stationary_resource(
                name=situated_in_id
            )
        else:
            situated_in = None

        if not take_existing:
            resources = []
        else:
            resources = self.object_cache.get_objects(
                class_name=class_name, id_=resource_id
            )
            if resources is None:
                resources = []
        # a later source (e.g. the resource layout) sets the physical attributes
        # (position, width, length) also of resources an earlier source created (T-0310)
        for resource_object in list(resources):
            self._set_resource_attributes(resource_object, resource_attributes)

        if len(resources) < minimum_number_available:
            to_create = minimum_number_available - len(resources)
            for _ in range(to_create):
                resource_object = create(
                    name=resource_id,
                    entity_type=entity_type,
                    situated_in=situated_in,
                )
                self._set_resource_attributes(resource_object, resource_attributes)
                self.object_cache.cache_object(
                    class_name,
                    resource_id,
                    resource_object,
                    tags=tags,
                )

    def _set_resource_attributes(
        self, stationary_resource_object, resource_attributes: Optional[dict]
    ):
        """Assign the optional physical resource attributes (position, width, length) to a resource."""
        if not resource_attributes:
            return
        for attribute_name, attribute_value in resource_attributes.items():
            if attribute_value is None or attribute_value != attribute_value:
                continue
            attribute_value = _coerce_attribute_value(attribute_value)
            set_value(stationary_resource_object, attribute_name, attribute_value)

    def _handle_part(
        self,
        part_id,
        part_type_id=None,
        situated_in_id=None,
        tags: Optional[list] = None,
        part_individual_attributes: dict = None,
    ):
        """
        Instantiate one Part, resolving/caching its entity type on the fly.

        A missing part type is a hard error during generation, but tolerated
        (cached lazily) during data integration.
        """
        part_id = str(part_id)
        entity_type = self.object_cache.get_object(
            class_name="EntityType", id_=part_type_id
        )
        if entity_type is None:
            print("PartTypeID: ", part_type_id)
            if part_type_id == "nan" or part_type_id != part_type_id:
                raise Exception(part_id)
            part_et = self.state_model_object_handling.get_entity_type(
                name=part_type_id
            )
            self.object_cache.cache_object("EntityType", part_type_id, part_et)
        else:
            part_et = self.object_cache.get_object(
                class_name="EntityType", id_=part_type_id
            )

        if situated_in_id is not None:
            situated_in = self.state_model_object_handling.get_stationary_resource(
                name=situated_in_id
            )
        else:
            situated_in = None

        part_object = self.state_model_object_handling.get_part(
            name=part_id,
            entity_type=part_et,
            individual_attributes=part_individual_attributes,
            situated_in=situated_in,
        )

        entity_type_value = get_attr_value(part_object, "entity_type")
        if entity_type_value not in self.object_cache.get_objects_by_class(
            "EntityType"
        ):
            if self.pipeline_type != PipelineType.DATA_INTEGRATION:
                raise Exception("Entity Type should be specified", part_object.name)
            else:
                self.object_cache.cache_object("EntityType", part_type_id, part_et)

        self.object_cache.cache_object("Part", part_id, part_object, tags=tags)

    # ── orders ────────────────────────────────────────────────────────────────

    def _resolve_order_date_policy(self) -> _OrderDatePolicy:
        """Resolve the date-source decisions once (they are constant per pipeline)."""
        ac = self.ctx.attribute_columns
        entry_mapper = self.ctx.entry_mapper_dict

        def has_column(key) -> bool:
            return ac.get(key) is not None

        def is_required(key) -> bool:
            column = ac.get(key)
            return column is not None and bool(
                entry_mapper[column].required(self.pipeline_type)
            )

        return _OrderDatePolicy(
            order_date_from_attribute=has_column("order_date"),
            set_release_date_planned=is_required("release_date_planned"),
            release_date_actual_from_attribute=is_required("release_date_actual"),
            release_date_actual_has_fallback=not has_column("release_date_actual"),
            delivery_date_planned_from_attribute=is_required("delivery_date_planned"),
            delivery_date_actual_from_attribute=is_required("delivery_date_actual"),
            delivery_date_actual_has_fallback=not has_column("delivery_date_actual"),
        )

    @staticmethod
    def _is_present(value) -> bool:
        """True unless the value is NaN/NaT (NaN is the only value not equal to itself)."""
        return value == value

    def _build_orders(self):
        ctx = self.ctx
        if ctx._orders is None:
            return

        features_by_order = self._build_order_features()
        customer_name = ctx._col_customer
        date_policy = (
            self._resolve_order_date_policy()
        )  # pipeline-constant, resolved once
        is_execution = ctx.time_expression is TimeExpression.EXECUTION

        for order in ctx._orders.itertuples():
            order_id = order.Index

            order_object = self.object_cache.get_object(
                class_name="Order", id_=order_id
            )
            if order_object is None:
                order_object = self.state_model_object_handling.get_order(name=order_id)
                self.object_cache.cache_object("Order", order_id, order_object)
            set_value(order_object, "identifier", order_id)

            if is_execution:
                self._adapt_order_object_with_times_executed(
                    order, order_object, date_policy
                )
            else:
                self._adapt_order_object_with_times(order, order_object, date_policy)

            self._apply_product_class(order, order_object)

            if customer_name:
                customer = self.object_cache.get_object(
                    class_name="Customer", id_=customer_name
                )
                if customer is None:
                    customer = self.state_model_object_handling.get_customer(
                        name=customer_name
                    )
                    self.object_cache.cache_object("Customer", customer_name, customer)
                set_value(order_object, "customer", customer)

            if order_id in features_by_order:
                set_value(
                    order_object, "features_requested", features_by_order[order_id]
                )

            if ctx._individual_attribute_columns:
                domain_specific_attributes = ctx._order_individual_attributes.get(
                    order_id, {}
                )
                set_value(
                    order_object,
                    "domain_specific_attributes",
                    self.state_model_object_handling.get_domain_specific_attributes(
                        domain_specific_attributes
                    ),
                )

    def _build_order_features(self):
        """Resolve + cache all feature objects once, then map order id -> feature objects."""
        ctx = self.ctx
        features_by_order = {}
        if not ctx._feature_columns:
            return features_by_order

        all_feature_names = {
            name for names in ctx._order_feature_names.values() for name in names
        }
        for feature_name in all_feature_names:
            feature_object = self.object_cache.get_object(
                class_name="Feature", id_=feature_name
            )
            if feature_object is None:
                feature_object = self.state_model_object_handling.get_feature(
                    name=feature_name
                )
                self.object_cache.cache_object("Feature", feature_name, feature_object)

        for order_id, names in ctx._order_feature_names.items():
            features_by_order[order_id] = [
                self.object_cache.get_object(class_name="Feature", id_=n) for n in names
            ]
        return features_by_order

    def _apply_product_class(self, order, order_object):
        ctx = self.ctx
        if ctx._col_product_classes is None:
            return
        product_class_id = order.product_class
        product_class = self.object_cache.get_object(
            class_name="EntityType", id_=product_class_id
        )
        if product_class is None:
            if not isinstance(product_class_id, EntityType):
                product_class = self.state_model_object_handling.get_entity_type(
                    name=product_class_id
                )
            else:
                product_class = product_class_id
            self.object_cache.cache_object(
                "EntityType", product_class_id, product_class
            )

        number = order.number_of_product_classes
        number_of_product_class = number if number == number else 1  # NaN -> 1
        set_value(
            order_object,
            "product_classes",
            [product_class] * int(number_of_product_class),
        )

    def _adapt_order_object_with_times(
        self, order, order_object, policy: _OrderDatePolicy
    ):
        # order date: from its attribute column if present, otherwise the earliest event
        order_date = (
            order.order_date_attr
            if policy.order_date_from_attribute
            else order.time_min
        )
        if self._is_present(order_date):
            set_value(order_object, "order_date", order_date)

        # planned release date: only ever from the attribute column
        if policy.set_release_date_planned and self._is_present(
            order.release_date_planned_attr
        ):
            set_value(
                order_object, "release_date_planned", order.release_date_planned_attr
            )

        # actual release date: attribute column, otherwise the earliest event
        if policy.release_date_actual_from_attribute:
            if self._is_present(order.release_date_actual_attr):
                set_value(
                    order_object, "release_date_actual", order.release_date_actual_attr
                )
        elif policy.release_date_actual_has_fallback:
            if self._is_present(order.time_min):
                set_value(order_object, "release_date_actual", order.time_min)

        set_value(order_object, "delivery_date_requested", None)

        # planned delivery date: attribute column, otherwise the latest event
        if policy.delivery_date_planned_from_attribute:
            if self._is_present(order.delivery_date_planned_attr):
                set_value(
                    order_object,
                    "delivery_date_planned",
                    order.delivery_date_planned_attr,
                )
        elif self._is_present(order.time_max):
            set_value(order_object, "delivery_date_planned", order.time_max)

        # actual delivery date: attribute column, otherwise the latest event
        if policy.delivery_date_actual_from_attribute:
            if self._is_present(order.delivery_date_actual_attr):
                set_value(
                    order_object,
                    "delivery_date_actual",
                    order.delivery_date_actual_attr,
                )
        elif policy.delivery_date_actual_has_fallback:
            if self._is_present(order.time_max):
                set_value(order_object, "delivery_date_actual", order.time_max)

    def _adapt_order_object_with_times_executed(
        self, order, order_object, policy: _OrderDatePolicy
    ):
        # order date: only from its attribute column (no event fallback in the execution case)
        if policy.order_date_from_attribute and self._is_present(order.order_date_attr):
            set_value(order_object, "order_date", order.order_date_attr)

        # planned release date: only ever from the attribute column
        if policy.set_release_date_planned and isinstance(
            order.release_date_planned_attr, datetime
        ):
            set_value(
                order_object, "release_date_planned", order.release_date_planned_attr
            )

        # actual release date: attribute column, otherwise the executed start time
        if policy.release_date_actual_from_attribute:
            if isinstance(order.release_date_actual_attr, datetime):
                set_value(
                    order_object, "release_date_actual", order.release_date_actual_attr
                )
        elif policy.release_date_actual_has_fallback:
            if isinstance(order.exec_start_first, datetime):
                set_value(order_object, "release_date_actual", order.exec_start_first)

        # planned delivery date: only ever from the attribute column
        if policy.delivery_date_planned_from_attribute and isinstance(
            order.delivery_date_planned_attr, datetime
        ):
            set_value(
                order_object,
                "delivery_date_planned",
                order.delivery_date_planned_attr,
            )

        # actual delivery date: attribute column, otherwise the latest executed end time
        # (the executed-end fallback is not applied during data integration)
        if policy.delivery_date_actual_from_attribute:
            if isinstance(order.delivery_date_actual_attr, datetime):
                set_value(
                    order_object,
                    "delivery_date_actual",
                    order.delivery_date_actual_attr,
                )
        elif policy.delivery_date_actual_has_fallback:
            if self.pipeline_type != PipelineType.DATA_INTEGRATION and isinstance(
                order.exec_end_last, datetime
            ):
                set_value(order_object, "delivery_date_actual", order.exec_end_last)

    # ── process controllers / generation / caching ────────────────────────────

    def _get_quality_controller(self):
        quality_model_object = self.state_model_object_handling.get_quality_model(
            name="standard"
        )
        self.object_cache.cache_object(
            "QualityModel", quality_model_object.identification, quality_model_object
        )

        quality_controller_object = (
            self.state_model_object_handling.get_quality_controller(
                quality_model=quality_model_object, name="standard"
            )
        )
        self.object_cache.cache_object(
            "QualityController",
            quality_controller_object.identification,
            quality_controller_object,
        )
        return quality_controller_object

    def _get_transition_controller(self, name="standard"):
        transition_model_object = self.state_model_object_handling.get_transition_model(
            name=name
        )
        self.object_cache.cache_object(
            "TransitionModel",
            transition_model_object.identification,
            transition_model_object,
        )

        transition_controller_object = (
            self.state_model_object_handling.get_transition_controller(
                transition_model=transition_model_object, name=name
            )
        )
        self.object_cache.cache_object(
            "TransitionController",
            transition_controller_object.identification,
            transition_controller_object,
        )
        return transition_controller_object

    def _get_transformation_controller(self, name="standard"):
        transformation_model_object = (
            self.state_model_object_handling.get_transformation_model(name=name)
        )
        self.object_cache.cache_object(
            "TransformationModel",
            transformation_model_object.identification,
            transformation_model_object,
        )

        transformation_controller_object = (
            self.state_model_object_handling.get_transformation_controller(
                transformation_model=transformation_model_object, name=name
            )
        )
        self.object_cache.cache_object(
            "TransformationController",
            transformation_controller_object.identification,
            transformation_controller_object,
        )
        return transformation_controller_object

    def _get_process_time_model(self, name):
        process_time_model_object = (
            self.state_model_object_handling.get_process_time_model(name=name)
        )
        process_time_model_object.value = -1
        self.object_cache.cache_object(
            "ProcessTimeModel",
            process_time_model_object.identification,
            process_time_model_object,
        )

        process_time_controller_object = (
            self.state_model_object_handling.get_process_time_controller(
                process_time_model=process_time_model_object, name=name
            )
        )
        self.object_cache.cache_object(
            "ProcessTimeController",
            process_time_controller_object.identification,
            process_time_controller_object,
        )
        return process_time_controller_object

    def _get_resource_model(self, name):
        resource_model_object = self.state_model_object_handling.get_resource_model(
            name=name
        )
        self.object_cache.cache_object(
            "ResourceModel", resource_model_object.identification, resource_model_object
        )

        resource_controller = self.state_model_object_handling.get_resource_controller(
            resource_model=resource_model_object, name=name
        )
        self.object_cache.cache_object(
            "ResourceController",
            resource_controller.identification,
            resource_controller,
        )
        return resource_controller

    def _build_processes(self):
        ctx = self.ctx
        feature_column_name = _get_column_name(
            ctx.df.columns, EventLogStandardClasses.FEATURE.string
        )

        quality_controller_object = self._get_quality_controller()

        process_names = []
        process_column_names = []
        if _check_in_columns(ctx.df.columns, EventLogStandardClasses.PROCESS.string):
            process_column_names = [
                c
                for c in ctx._process_columns_all
                if EventLogStandardClasses.PROCESS_EXECUTION.string not in c
            ]
            if len(process_column_names) > 1:
                raise Exception("More than one process column found")
            elif len(process_column_names) == 1:
                process_column_name = process_column_names[0]
                fallback = "Standard" + ctx.source_name
                process_names = list(
                    {
                        self._normalize_process_name(n, fallback)
                        for n in set(ctx.df[process_column_name].to_list())
                    }
                )

        # a source without process column and ProcessExecutions only enriches other objects
        if not process_names and ctx._col_execution_id:
            process_names = ["Standard" + ctx.source_name]

        if feature_column_name is not None:
            feature_names = list(set(ctx.df[feature_column_name].to_list()))
            for feature_name in feature_names:
                feature_object = self.state_model_object_handling.get_feature(
                    name=feature_name
                )
                self.object_cache.cache_object(
                    "Feature", feature_object.identification, feature_object
                )

        for process_name in process_names:
            transformation_controller_object = self._get_transformation_controller(
                name=process_name
            )
            transition_controller_object = self._get_transition_controller(
                name=process_name
            )
            process_time_controller_object = self._get_process_time_model(
                name=process_name
            )
            resource_controller_object = self._get_resource_model(name=process_name)

            if feature_column_name is not None:
                process_column_name = process_column_names[0]
                feature_name = ctx.df[ctx.df[process_column_name] == process_name][
                    feature_column_name
                ].iloc[0]
                feature = self.state_model_object_handling.get_feature(
                    name=feature_name
                )
            else:
                feature = None

            if (
                self._resolve_process_class(process_name)
                == EventLogStandardClasses.VALUE_ADDED_PROCESS.string
            ):
                process_object = (
                    self.state_model_object_handling.get_value_added_process(
                        name=process_name,
                        quality_controller=quality_controller_object,
                        transition_controller=transition_controller_object,
                        transformation_controller=transformation_controller_object,
                        lead_time_controller=process_time_controller_object,
                        resource_controller=resource_controller_object,
                        feature=feature,
                        group="order_et",
                    )
                )
            else:  # Process' — plain process, no feature
                process_object = self.state_model_object_handling.get_process(
                    name=process_name,
                    quality_controller=quality_controller_object,
                    transition_controller=transition_controller_object,
                    transformation_controller=transformation_controller_object,
                    lead_time_controller=process_time_controller_object,
                    resource_controller=resource_controller_object,
                    group="order_et",
                )

            self.object_cache.cache_object("Process", process_name, process_object)

    def _cache_processes(self):
        ctx = self.ctx
        process_names = []
        if _check_in_columns(ctx.df.columns, EventLogStandardClasses.PROCESS.string):
            process_column_names = [
                c
                for c in ctx._process_columns_all
                if EventLogStandardClasses.PROCESS_EXECUTION.string not in c
            ]
            if len(process_column_names) > 1:
                raise Exception("More than one process column found")
            elif len(process_column_names) == 1:
                process_column_name = process_column_names[0]
                fallback = "Standard" + ctx.source_name
                process_names = list(
                    {
                        self._normalize_process_name(n, fallback)
                        for n in set(ctx.df[process_column_name].to_list())
                    }
                )

        if not process_names and ctx._col_execution_id:
            process_names = ["Standard" + ctx.source_name]

        for process_name in process_names:
            if (
                self._resolve_process_class(process_name)
                == EventLogStandardClasses.VALUE_ADDED_PROCESS.string
            ):
                process_object = (
                    self.state_model_object_handling.get_value_added_process(
                        name=process_name
                    )
                )
                if isinstance(process_object, dict):
                    normal = self.state_model_object_handling.get_process(
                        name=process_name
                    )
                    if not isinstance(normal, dict):
                        process_object = normal
            else:
                process_object = self.state_model_object_handling.get_process(
                    name=process_name
                )
            self.object_cache.cache_object("Process", process_name, process_object)

    # ── process executions ─────────────────────────────────────────────────────

    def _build_process_executions(self):
        """Build the process executions of every execution view (PLAN views first)."""
        self._plan_executions_by_execution_id = {}
        for view in self.ctx._execution_views:
            context = self._prepare_process_execution_context(view)
            for _, execution_rows in view.groups:
                self._build_group_process_executions(execution_rows, context)

    def _prepare_process_execution_context(
        self, view: ExecutionView
    ) -> _ProcessExecutionBuildContext:
        """Resolve every column/config of ONE execution view (constant across its groups).

        Times, resources and attributes come from the columns describing THIS execution column,
        so the paired-columns layout never mixes PLAN and ACTUAL values.
        """
        ctx = self.ctx
        execution_id_column_name = view.execution_id_column
        identification = _as_int(
            ctx.entry_mapper_dict[execution_id_column_name].identification
        )
        scoped_columns = self._columns_referencing(list(ctx.df.columns), identification)

        # order id falls back to the part columns when no dedicated order column exists
        order_id_column_names = ctx._order_columns or ctx.part_mappings
        if not order_id_column_names:
            raise Exception(
                f"No order_id column found. Available columns: {list(ctx.df.columns)}"
            )

        number_columns = self._columns_referencing(ctx._number_columns, identification)
        # every execution owns ONLY the columns referencing it - an ACTUAL view without own
        # part/resource columns therefore has no parts and no resources (no inheritance)
        resource_columns_in_execution = self._columns_referencing(
            ctx.resource_id_columns, identification
        )
        part_columns_in_execution = self._columns_referencing(
            ctx.part_mappings, identification
        )
        # parts are tagged in phase A with the LEADING (PLAN) execution id -> an ACTUAL view must
        # look them up with the PLAN id, not with its own
        part_tag_column = ctx._col_execution_id or execution_id_column_name
        process_columns = [
            c
            for c in ctx._process_columns_all
            if EventLogStandardClasses.PROCESS_EXECUTION.string not in c
        ]
        process_id_column_names = (
            self._columns_referencing(process_columns, identification)
            or process_columns
        )

        individual_attributes_column_names = self._columns_referencing(
            ctx._individual_attribute_columns, identification
        )
        individual_attribute_names = (
            [
                ctx.entry_mapper_dict[c].external_name
                for c in individual_attributes_column_names
            ]
            if individual_attributes_column_names
            else None
        )

        # the time column deciding whether times must be present is time-expression specific
        match ctx.time_expression:
            case TimeExpression.SINGLE_EVENT:
                time_column = view.event_time_single_column
            case TimeExpression.START_OR_END_EVENT | TimeExpression.START_AND_END_EVENT:
                time_column = view.event_time_trace_column
            case TimeExpression.EXECUTION:
                time_column = view.execution_start_time_column
            case _:
                raise NotImplementedError()
        if time_column is None:
            print(
                f"Warning: view {execution_id_column_name}/{view.event_type.name} has no time column"
            )
        times_required = bool(
            time_column is not None
            and ctx.entry_mapper_dict[time_column].required(self.pipeline_type)
        )

        return _ProcessExecutionBuildContext(
            event_type=view.event_type,
            execution_id_column_name=execution_id_column_name,
            connected_execution_id_column_name=view.connected_execution_id_column,
            part_tag_execution_id_column_name=part_tag_column,
            part_columns_in_execution=part_columns_in_execution,
            resource_columns_in_execution=resource_columns_in_execution,
            event_time_single_column_name=view.event_time_single_column,
            event_time_trace_column_name=view.event_time_trace_column,
            execution_start_time_column_name=view.execution_start_time_column,
            execution_end_time_column_name=view.execution_end_time_column,
            event_trace=(
                view.df[view.event_time_trace_column]
                if view.event_time_trace_column is not None
                else None
            ),
            process_id_column_names=process_id_column_names,
            resulting_quality_column_name=_first_with_marker(
                scoped_columns,
                EventLogProcessExecutionAttributes.RESULTING_QUALITY.string,
            ),
            origin_column_name=_first_with_marker(
                scoped_columns, EventLogProcessExecutionAttributes.ORIGIN.string
            ),
            destination_column_name=_first_with_marker(
                scoped_columns, EventLogProcessExecutionAttributes.DESTINATION.string
            ),
            main_resource_column_name=_first_with_marker(
                scoped_columns, EventLogProcessExecutionAttributes.MAIN_RESOURCE.string
            ),
            order_id_column_name=order_id_column_names[0],
            number_of_process_executions_name=number_columns[0]
            if number_columns
            else None,
            times_required=times_required,
            individual_attributes_column_names=individual_attributes_column_names,
            individual_attribute_names=individual_attribute_names,
        )

    def _columns_referencing(self, columns, identification) -> list:
        """Subset of columns whose mapping references EXACTLY this identification.

        Substring matching ('_1' also matches '_11') is not safe once several execution
        columns exist, so the reference is compared numerically.
        """
        entry_mapper_dict = self.ctx.entry_mapper_dict
        return [
            column
            for column in columns
            if (entry_mapper := entry_mapper_dict.get(column)) is not None
            and _as_int(entry_mapper.reference_identification) == identification
        ]

    def _build_group_process_executions(
        self, execution_rows, context: _ProcessExecutionBuildContext
    ):
        """Create all ProcessExecutions for a single execution-id group."""
        # 1. how many process executions this group represents (0 / falsy -> skip the group)
        number_process_executions = 1
        if context.number_of_process_executions_name is not None:
            number_process_executions = execution_rows[
                context.number_of_process_executions_name
            ].sum()
            if not number_process_executions:
                return

        # 2. representative first/last event rows + executed start/end times
        first_event_row, last_event_row, executed_start_time, executed_end_time = (
            self._extract_event_rows_and_times(execution_rows, context)
        )

        execution_id = last_event_row[context.execution_id_column_name]
        connected_execution_id = self._cell(
            last_event_row, context.connected_execution_id_column_name
        )
        process_name = self._resolve_process_name(last_event_row, context)

        # 3. part- and resource-combinations owned by THIS execution (may legitimately be empty);
        #    parts stay tagged with the PLAN execution id, also for an ACTUAL view
        part_tag_execution_id = self._cell(
            last_event_row, context.part_tag_execution_id_column_name
        )
        if part_tag_execution_id is None:
            part_tag_execution_id = execution_id

        parts_involved_combinations = self._get_entities_used(
            entity_class="Part",
            entity_entries=execution_rows[context.part_columns_in_execution],
            execution_id=part_tag_execution_id,
        )
        resources_used_combinations = self._get_entities_used(
            entity_class="StationaryResource",
            entity_entries=execution_rows[context.resource_columns_in_execution],
            execution_id=execution_id,
        )

        matched = self._match_parts_and_resources(
            parts_involved_combinations,
            resources_used_combinations,
            number_process_executions,
            context,
            last_event_row,
            execution_id,
            process_name,
            parts_filled=self._has_entries(
                execution_rows[context.part_columns_in_execution]
            ),
            resources_filled=self._has_entries(
                execution_rows[context.resource_columns_in_execution]
            ),
        )
        if matched is None:  # count / combination mismatch -> skip group
            return
        parts_resources, number_process_executions = matched

        if not number_process_executions:
            return

        # 4. spatial + relational context (origin/destination, order, process, main resource)
        origin = self._get_origin_destination_resource(
            first_event_row, context.origin_column_name
        )
        destination = self._get_origin_destination_resource(
            last_event_row, context.destination_column_name
        )

        order = self.object_cache.get_object(
            class_name="Order", id_=last_event_row[context.order_id_column_name]
        )
        process: Process = self.object_cache.get_object(
            class_name="Process", id_=process_name
        )
        if process is None or isinstance(process, dict):
            if self.pipeline_type == PipelineType.DATA_INTEGRATION:
                print(f"Warning: Process Name '{process_name}' not in the model")
                return
            # a ProcessExecution needs its Process (ADR 0059)
            raise PipelineDataError(
                what=(
                    f"Process Execution {execution_id} has no Process"
                    if process_name is None
                    else f"Process '{process_name}' of Process Execution "
                    f"{execution_id} was not created"
                ),
                where=f"source '{self.ctx.source_name}'",
                fix="check the column mapped to the process names in the pipeline spec",
            )

        mapped_main_resource = (
            self._get_origin_destination_resource(
                last_event_row, context.main_resource_column_name
            )
            if context.main_resource_column_name is not None
            else None
        )
        main_resource = self._select_main_resource(
            process, parts_resources, mapped_main_resource
        )

        # 5. time stepping across the counted executions + shared payload
        step_time_start, step_time_end, time_step = self._compute_time_stepping(
            executed_start_time, executed_end_time, number_process_executions
        )

        process_feature = self._resolve_process_feature(process)
        domain_specific_attributes = self._extract_domain_specific_attributes(
            execution_rows, context
        )
        resulting_quality = self._resolve_resulting_quality(last_event_row, context)

        # 6. instantiate the individual ProcessExecutions
        for i in range(number_process_executions):
            parts_involved, resources_used = parts_resources[i]

            if time_step is not None:
                step_time_end = step_time_start + time_step

            process_execution_object = self._instantiate_process_execution(
                context=context,
                index=i,
                execution_id=execution_id,
                connected_execution_id=connected_execution_id,
                process=process,
                executed_start_time=step_time_start,
                executed_end_time=step_time_end,
                parts_involved=parts_involved,
                resources_used=resources_used,
                main_resource=main_resource,
                origin=origin,
                destination=destination,
                resulting_quality=resulting_quality,
                order=order,
                source_application=SourceApplicationTypes.REAL_WORLD(
                    self.source_application_name
                ),
                domain_specific_attributes=domain_specific_attributes,
            )

            if time_step is not None:
                step_time_start = step_time_end

            self.object_cache.cache_object(
                "ProcessExecution",
                get_attr_value(process_execution_object, "identification"),
                process_execution_object,
            )

        if process_feature is not None:
            set_value(order, "features_requested", process_feature)

    def _instantiate_process_execution(
        self,
        context: _ProcessExecutionBuildContext,
        index,
        execution_id,
        connected_execution_id,
        **process_execution_attributes,
    ):
        """PLAN -> plan object (remembered for its ACTUAL counterpart); ACTUAL -> actual object linked to its PLAN."""
        if context.event_type is not ProcessExecutionTypes.ACTUAL:
            process_execution = (
                self.state_model_object_handling.get_process_execution_plan(
                    execution_id=execution_id, **process_execution_attributes
                )
            )
            self._plan_executions_by_execution_id.setdefault(
                str(execution_id), []
            ).append(process_execution)
            return process_execution

        connected_process_execution = self._resolve_connected_plan_execution(
            connected_execution_id, index, execution_id
        )
        return self.state_model_object_handling.get_process_execution_actual(
            execution_id=execution_id,
            connected_process_execution=connected_process_execution,
            **process_execution_attributes,
        )

    def _resolve_connected_plan_execution(
        self, connected_execution_id, index, execution_id
    ):
        """PLAN counterpart of an ACTUAL execution (PLAN views are built first, hence already available)."""
        if connected_execution_id is None:
            print(
                f"Warning: ACTUAL execution '{execution_id}' has no connected PLAN execution id"
            )
            return None
        plan_executions = self._plan_executions_by_execution_id.get(
            str(connected_execution_id), []
        )
        if not plan_executions:
            print(
                f"Warning: no PLAN execution found for '{connected_execution_id}' "
                f"(ACTUAL execution '{execution_id}')"
            )
            return None
        return (
            plan_executions[index]
            if index < len(plan_executions)
            else plan_executions[-1]
        )

    @staticmethod
    def _cell(row, column_name):
        """Value of a column in one row, or None when the column is absent or empty."""
        if column_name is None or column_name not in row:
            return None
        value = row[column_name]
        return (
            value if value == value else None
        )  # NaN is the only value not equal to itself

    # ── per-group building blocks ──────────────────────────────────────────────

    def _extract_event_rows_and_times(
        self, execution_rows, context: _ProcessExecutionBuildContext
    ):
        """Return (first_event_row, last_event_row, executed_start_time, executed_end_time) for the group."""
        ctx = self.ctx
        executed_start_time = None
        executed_end_time = None

        match ctx.time_expression:
            case TimeExpression.SINGLE_EVENT | TimeExpression.START_OR_END_EVENT:
                time_column = (
                    context.event_time_single_column_name
                    if ctx.time_expression is TimeExpression.SINGLE_EVENT
                    else context.event_time_trace_column_name
                )
                event_times = execution_rows[time_column]
                first_event_row, last_event_row = self._first_and_last_event_rows(
                    execution_rows, event_times
                )
                if context.times_required:
                    executed_start_time = self._or_none(event_times.min())
                    executed_end_time = self._or_none(event_times.max())

            case TimeExpression.START_AND_END_EVENT:
                # start = last event BEFORE this group IN THIS VIEW; end = this group's first event
                event_times = execution_rows[context.event_time_trace_column_name]
                first_event_row, last_event_row = self._first_and_last_event_rows(
                    execution_rows, event_times
                )
                if context.times_required:
                    events_before = context.event_trace.loc[
                        context.event_trace.index < execution_rows.index[0]
                    ]
                    if not events_before.empty:
                        executed_start_time = self._or_none(events_before.iloc[-1])
                    executed_end_time = self._or_none(event_times.iloc[0])

            case TimeExpression.EXECUTION:
                # one execution can span several rows: start = min(start), end = max(end)
                first_event_row = execution_rows.iloc[0]
                last_event_row = execution_rows.iloc[0]
                if context.times_required:
                    executed_start_time = self._or_none(
                        execution_rows[context.execution_start_time_column_name].min()
                    )
                    executed_end_time = self._or_none(
                        execution_rows[context.execution_end_time_column_name].max()
                    )

            case _:
                raise NotImplementedError(
                    f"TimeExpression {ctx.time_expression} not implemented"
                )

        return first_event_row, last_event_row, executed_start_time, executed_end_time

    @staticmethod
    def _first_and_last_event_rows(execution_rows, event_times):
        """Earliest/latest event row; falls back to positional first/last for an all-NaT group."""
        try:
            return (
                execution_rows.loc[int(event_times.idxmin())],
                execution_rows.loc[int(event_times.idxmax())],
            )
        except (ValueError, TypeError):
            return execution_rows.iloc[0], execution_rows.iloc[-1]

    @staticmethod
    def _or_none(value):
        """NaN/NaT -> None."""
        return value if value == value else None

    @staticmethod
    def _normalize_process_name(process_name, fallback):
        """Map a missing (NaN/NaT/None) process name to ``fallback``; pass real names through.

        Mirrors the NaN fallback in :meth:`_resolve_process_name` so a process built for
        a missing name is cached under the same key its executions later resolve to.
        """
        if process_name is None or process_name != process_name:
            return fallback
        return process_name

    def _resolve_process_name(
        self, last_event_row, context: _ProcessExecutionBuildContext
    ):
        """Process name from the first non-execution process column that carries a value; default fallback otherwise."""
        process_name = "Standard" + self.ctx.source_name
        for process_id_column_name in context.process_id_column_names:
            if (
                EventLogStandardClasses.PROCESS_EXECUTION.string
                in process_id_column_name
            ):
                continue
            if process_id_column_name in last_event_row:
                value = last_event_row[process_id_column_name]
                if value == value:  # not NaN
                    process_name = value
                    break
        return process_name

    def _match_parts_and_resources(
        self,
        parts_involved_combinations,
        resources_used_combinations,
        number_process_executions,
        context: _ProcessExecutionBuildContext,
        last_event_row,
        execution_id,
        process_name,
        parts_filled: bool = True,
        resources_filled: bool = True,
    ):
        """Pair part- and resource-combinations into one (parts, resources) tuple per counted process execution.

        ``parts_filled`` / ``resources_filled`` tell whether the execution's part /
        resource cells hold any value; empty cells mean an execution without parts /
        further resources (e.g. a trip without a part), not a cache miss.
        """
        # no explicit count column -> exactly one execution from the first combinations
        # an execution WITHOUT own part/resource columns or with empty cells is intentionally
        # empty (e.g. an ACTUAL view carrying only times); a FILLED cell resolving to nothing
        # is a real cache miss
        if (
            context.part_columns_in_execution
            and parts_filled
            and self._combinations_are_empty(parts_involved_combinations)
        ) or (
            context.resource_columns_in_execution
            and resources_filled
            and self._combinations_are_empty(resources_used_combinations)
        ):
            print(
                f"Warning: execution '{execution_id}' ({process_name}) has configured part/resource "
                f"columns but none could be resolved - group skipped"
            )
            return None

        if context.number_of_process_executions_name is None:
            return [
                (parts_involved_combinations[0], resources_used_combinations[0])
            ], number_process_executions

        # count present but not a usable number -> also fall back to a single execution
        if not (
            number_process_executions == number_process_executions
            and number_process_executions is not None
        ):
            return [
                (parts_involved_combinations[0], resources_used_combinations[0])
            ], number_process_executions

        try:
            number_process_executions = int(number_process_executions)
        except ValueError:
            number_process_executions = 1
        if number_process_executions == 0:
            number_process_executions = 1

        parts_resources = [
            (parts, resources)
            for parts, resources in itertools.product(
                parts_involved_combinations, resources_used_combinations
            )
        ]

        if number_process_executions != len(parts_resources):
            order_id = last_event_row[context.order_id_column_name]
            print(
                "Warning: Number of process executions does not match "
                "the number of part and resource combinations "
                "{} != {}, {}, {} ({}), {}, {}".format(
                    number_process_executions,
                    len(parts_resources),
                    len(parts_involved_combinations),
                    len(resources_used_combinations),
                    order_id,
                    execution_id,
                    process_name,
                )
            )
            return None

        return parts_resources, number_process_executions

    @staticmethod
    def _has_entries(entity_entries) -> bool:
        """True if any cell holds a value (the same filter as ``_get_entities_used``)."""
        return any(
            str(entry) not in ("nan", "None")
            for entry in entity_entries.values.flatten().tolist()
        )

    @staticmethod
    def _combinations_are_empty(combinations) -> bool:
        """No combination at all, or only the empty one (nothing resolved)."""
        return not combinations or not any(combinations)

    def _select_main_resource(self, process, parts_resources, mapped=None):
        """Main resource of an execution; None if the execution has none.

        A mapped main resource column decides (ADR 0033); otherwise the first
        resource in alphabetical order that is able to perform the process.
        """
        if mapped is not None and not isinstance(mapped, dict):
            return mapped
        resources = sorted(parts_resources[0][1], key=lambda r: r[0].name)
        if not resources:
            return None
        if process is None or isinstance(process, dict):
            return resources[0][0]
        possible_main_resources = [
            resource[0]
            for resource in resources
            if process.check_ability_to_perform_process_as_main_resource(resource[0])
        ]
        return (possible_main_resources or [resources[0][0]])[0]

    def _compute_time_stepping(
        self, executed_start_time, executed_end_time, number_process_executions
    ):
        """Split the executed [start, end] interval into equal steps, one per counted execution."""
        if executed_end_time is not None and executed_start_time is not None:
            time_difference = executed_end_time - executed_start_time
            try:
                time_step = time_difference / number_process_executions
            except ZeroDivisionError:
                time_step = time_difference / 1
            step_time_start = executed_start_time
            step_time_end = step_time_start + time_step
        elif executed_start_time is not None:
            step_time_start = executed_start_time
            step_time_end = None
            time_step = None
        elif executed_end_time is not None:
            step_time_start = None
            step_time_end = executed_end_time
            time_step = None
        else:
            step_time_start = None
            step_time_end = None
            time_step = None
        return step_time_start, step_time_end, time_step

    def _resolve_process_feature(self, process):
        """Feature attached to the process (ValueAddedProcess attribute or dict entry), else None."""
        if isinstance(process, ValueAddedProcess):
            return process.feature
        if isinstance(process, dict) and "feature" in process:
            return process["feature"]
        return None

    def _extract_domain_specific_attributes(
        self, execution_rows, context: _ProcessExecutionBuildContext
    ):
        """One dict per row of the execution group, keyed by external attribute name; None if no such columns."""
        if context.individual_attribute_names is None:
            return None
        individual_attributes_columns = execution_rows[
            context.individual_attributes_column_names
        ]
        df_renamed = individual_attributes_columns.rename(
            columns=dict(
                zip(
                    individual_attributes_columns.columns,
                    context.individual_attribute_names,
                )
            )
        )
        return _nan_to_none(df_renamed.to_dict(orient="records"))

    def _resolve_resulting_quality(
        self, last_event_row, context: _ProcessExecutionBuildContext
    ):
        """Resulting quality of the execution (defaults to 1 when no quality column exists)."""
        if context.resulting_quality_column_name is not None:
            return float(last_event_row[context.resulting_quality_column_name])
        return 1

    # ── shared helpers (object level) ──────────────────────────────────────────

    def _get_entities_used(
        self, entity_class, entity_entries, execution_id=None
    ) -> list[list[tuple]]:
        """
         Resolve the entity objects used in one execution, as combinations.

        Parts and resources differ fundamentally here:
          * Resources are matched WITHOUT an execution tag and collapsed into a
            single combination (all resources of the group are used together).
          * Parts are matched WITH the execution id as tag; since one id can map
            to several Part objects, the cartesian product yields one combination
            per possible assignment (one process execution each).

        Returns a list of combinations; each combination is a list of 1-tuples
        ``(entity,)`` as expected by the state-model handler.
        """
        entries = entity_entries.values.flatten().tolist()
        entry_list = list(
            set(
                [
                    str(entry)
                    for entry in entries
                    if str(entry) != "nan" and str(entry) != "None"
                ]
            )
        )
        if entity_class == "StationaryResource":
            execution_id = None

        entities_lists: list[list[Entity]] = []
        for single_entity_entry in entry_list:
            # mobile ids are cached as ActiveMovingResource (ADR 0040)
            entry_class = (
                self._resolve_resource_state_model_class(single_entity_entry)
                if entity_class == "StationaryResource"
                else entity_class
            )
            entities = self.object_cache.get_objects(
                class_name=entry_class, id_=str(single_entity_entry), tag=execution_id
            )
            if not entities:
                print(
                    f"Warning: no cached {entry_class} '{single_entity_entry}' for execution "
                    f"'{execution_id}' - entry ignored"
                )
                continue
            entities_lists.append(entities)

        if entity_class == "StationaryResource":
            entities_combinations = [
                [entity for combo in entities_lists for entity in combo]
            ]
        else:
            entities_combinations = [
                list(combo) for combo in itertools.product(*entities_lists)
            ]

        if entity_class == "StationaryResource":
            cached_entities = self.object_cache.get_objects_by_class(
                "StationaryResource"
            ) + self.object_cache.get_objects_by_class("ActiveMovingResource")
        else:
            cached_entities = self.object_cache.get_objects_by_class(entity_class)

        entities_used_combinations = []
        for entities_combination in entities_combinations:
            for entity in entities_combination:
                if entity not in cached_entities:
                    raise Exception("Entity should be specified", entity.name)
                if get_attr_value(
                    entity, "entity_type"
                ) not in self.object_cache.get_objects_by_class("EntityType"):
                    entity_type = get_attr_value(entity, "entity_type")
                    self.object_cache.cache_object(
                        "EntityType", entity_type.get_static_model_id(), entity_type
                    )
            entities_used = [(entity,) for entity in entities_combination]
            entities_used_combinations.append(entities_used)

        return entities_used_combinations

    def _get_origin_destination_resource(self, event_row, column_name):
        """Resource referenced by the event, or a shared placeholder when no column exists."""
        if column_name is not None and column_name in event_row:
            resource = self.object_cache.get_object(
                class_name=self._resolve_resource_state_model_class(
                    event_row[column_name]
                ),
                id_=event_row[column_name],
            )
            if resource is None:
                resource = self.object_cache.get_object(
                    class_name="StationaryResource", id_=event_row[column_name]
                )
            if resource is not None:
                return resource

        stationary_resources = [
            resource.get_static_model_id()[1:]
            if not isinstance(resource, dict)
            else resource["name"]
            for resource in self.object_cache.get_objects_by_class("StationaryResource")
        ]
        if "origin_destination_resource_sr" not in stationary_resources:
            self._handle_resource("origin_destination_resource")
        return self.object_cache.get_object(
            class_name="StationaryResource", id_="origin_destination_resource"
        )

    def _resolve_process_class(self, process_name) -> str:
        """Concrete class for a process name; fallback = ValueAddedProcess'."""
        return self.ctx._process_class_by_name.get(
            process_name, EventLogStandardClasses.VALUE_ADDED_PROCESS.string
        )

    def _resolve_resource_state_model_class(self, resource_id) -> str:
        """StateModel class for a resource id; fallback = StationaryResource.

        Ids the mobility classification marks as mobile resolve to
        ActiveMovingResource (ADR 0040). Ids without a classification follow
        the class they were already created with in the shared cache (e.g. by
        an earlier source, like resource_layout); everything else becomes
        StationaryResource. Hence the class of an id follows the first
        creation — sources carrying participating resource columns must come
        first in the pipeline spec.
        """
        class_string = self.ctx._resource_class_by_name.get(str(resource_id).strip())
        if class_string == EventLogStandardClasses.NON_STATIONARY_RESOURCE.string:
            return "ActiveMovingResource"
        if self.object_cache.get_objects(
            class_name="ActiveMovingResource", id_=str(resource_id)
        ):
            return "ActiveMovingResource"
        return "StationaryResource"


# ═════════════════════════════════════════════════════════════════════════════
# PHASE C — state model object collection
# ═════════════════════════════════════════════════════════════════════════════


class CollectionPhase:
    """
    PHASE C (state model object collection).

    Gathers all cached state model objects into the final 14-tuple result.
    """

    def __init__(
        self,
        object_cache: ObjectCacheAutoModelling,
        state_model_object_handling: "StateModelObjectGeneration | StateModelObjectProvision",
    ):
        self.object_cache = object_cache
        self.state_model_object_handling = state_model_object_handling

    def run(self):
        return self._collect_state_model_objects()

    def _collect_state_model_objects(self):
        """
        Fetch all cached objects of a class, applying class-specific shaping:

          * Entities (parts/resources) -> dict keyed by entity_type AND by
            super_entity_type, so both levels can look them up.
          * Process -> optionally filtered by 'process_relations.csv' (if present)
            and normalized via StateModel.prepare_processes.
          * FeatureCluster -> dict keyed by product_class.
          * everything else -> flat list.
        """

        entity_types = self._get_sm_objects("EntityType")
        try:
            plant = self.state_model_object_handling.get_plant(name="Plant")
        except Exception:
            plant = None
        parts = self._get_sm_objects("Part")
        stationary_resources = self._get_sm_objects("StationaryResource")
        active_moving_resources = self._get_sm_objects("ActiveMovingResource")
        processes = self._get_sm_objects("Process")
        process_executions = self._get_sm_objects("ProcessExecution")
        order_pool = self._get_sm_objects("Order")
        customer_base = self._get_sm_objects("Customer")
        features = self._get_sm_objects("Feature")
        feature_clusters = self._get_sm_objects("FeatureCluster")

        obstacles = []
        entity_transformation_nodes = []
        passive_moving_resources = {}

        print(f"Process Executions total: {len(process_executions)}")

        return (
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
        )

    def _get_sm_objects(self, class_name):
        sm_objects = self.object_cache.get_objects_by_class(class_name)

        if class_name in [
            "Part",
            "StationaryResource",
            "PassiveMovingResource",
            "ActiveMovingResource",
        ]:
            updated_sm_objects = {}
            for sm_object in sm_objects:
                entity_type = get_attr_value(sm_object, "entity_type")
                if isinstance(entity_type, dict):
                    entity_type = None
                updated_sm_objects.setdefault(entity_type, []).append(sm_object)
                if entity_type is None:
                    continue
                super_entity_type = get_attr_value(entity_type, "super_entity_type")
                if super_entity_type is not None:
                    if isinstance(super_entity_type, dict):
                        super_entity_type = None
                    updated_sm_objects.setdefault(super_entity_type, []).append(
                        sm_object
                    )
            sm_objects = updated_sm_objects

        elif "Process" == class_name:
            # try:
            #     ToDo: process_relations / priority chart
            #     priority_chart_df = pd.read_csv("process_relations.csv")
            #     relevant_processes = priority_chart_df["process"].to_list()

            #     sm_objects_filtered = []
            #     for sm_object in sm_objects:
            #         if isinstance(sm_object, dict):
            #             if sm_object["name"] not in relevant_processes:
            #                 continue
            #         else:
            #             if sm_object.name not in relevant_processes:
            #                 continue
            #         sm_objects_filtered.append(sm_object)
            #     sm_objects = sm_objects_filtered
            # except FileNotFoundError:
            #     print("Process Relations File not found")

            sm_objects = StateModel.prepare_processes(sm_objects)

        elif "FeatureCluster" == class_name:
            updated_sm_objects = {}
            for sm_object in sm_objects:
                product_class = get_attr_value(sm_object, "product_class")
                updated_sm_objects.setdefault(product_class, []).append(sm_object)
            sm_objects = updated_sm_objects

        return sm_objects


# ═════════════════════════════════════════════════════════════════════════════
# Orchestrator
# ═════════════════════════════════════════════════════════════════════════════


class ObjectsCollection:
    def __init__(
        self,
        data_entry_mapper: list[DataEntryMapping] = None,
        source_application_name: str = "Standard",
        source_name: str = "Standard",
        state_model_object_handling: Optional[
            StateModelObjectGeneration | StateModelObjectProvision
        ] = None,
        object_cache: Optional[ObjectCacheAutoModelling] = None,
        pipeline_type: Optional[PipelineType] = None,
        generation_and_integration_module: Optional[
            StateModelGenerationOrDataIntegration
        ] = None,
        subtype_overrides_path: Optional[str] = None,
    ):
        """
        The state model can be derived from data and later new data is added/integrated.
        The standardized event log is defined in the OFacT event log standard.

        Parameters
        ----------
        data_entry_mapper: a list of all entry_mappers for each entry
        subtype_overrides_path: path of the subtype review artifact
            (ADR 0041); ``None`` disables override refinement.
        """
        if state_model_object_handling is None:
            raise NotImplementedError(
                "No state_model_object_handling (object generation or provision) specified"
            )
        if object_cache is None:
            object_cache = ObjectCacheAutoModelling()

        # shared table-level hand-off (A -> B)
        self.ctx = CollectionContext(source_name=source_name)

        # the per-run scratchpad shared by the phases (cleared by the
        # generation module when a new generation run starts)
        self.object_cache = object_cache

        # interim writer (disabled by default; enabled by PipelineRun)
        self._interim_writer = InterimResultWriter(False)

        # module-level dependency; not used by any phase, only exposed to callers
        self._generation_and_integration_module = generation_and_integration_module

        # each phase receives ONLY the dependencies it actually uses
        self._table_preparation = TablePreparation(
            self.ctx,
            data_entry_mapper=data_entry_mapper,
            subtype_overrides_path=subtype_overrides_path,
        )
        self._object_level_phase = ObjectLevelPhase(
            self.ctx,
            object_cache=object_cache,
            state_model_object_handling=state_model_object_handling,
            pipeline_type=pipeline_type,
            source_application_name=source_application_name,
        )
        self._collection_phase = CollectionPhase(
            object_cache=object_cache,
            state_model_object_handling=state_model_object_handling,
        )

    def set_superior_module(self, generation_and_integration_module):
        self._generation_and_integration_module = generation_and_integration_module

    def set_interim_writer(self, writer: InterimResultWriter) -> None:
        """Adopt the run-owned writer so run_dir and manifest stay shared.

        Called by StateModelGenerationOrDataIntegration, which is called by PipelineRun.
        """
        self._interim_writer = writer

    def get_objects_from_event_log(
        self,
        event_log_df: Optional[pd.DataFrame] = None,
        event_log_file: Optional[str] = None,
    ):
        """
        Builds all digital twin state model objects from a given event log.

        PHASE A (table level)  → TableLevelPhase
        PHASE B (object level) → ObjectLevelPhase
        PHASE C (collection)   → CollectionPhase

        Returns the same 14-tuple as before.
        """
        self._table_preparation.run(
            event_log_df=event_log_df, event_log_file=event_log_file
        )
        self._write_interim_results()
        self._object_level_phase.run()
        return self._collection_phase.run()

    def _write_interim_results(self) -> None:
        """Dump phase-A artifacts (event log, orders, entity frames, execution views).

        Called between phase A and phase B so the tables that feed object
        instantiation are inspectable for debugging.
        """
        ctx = self.ctx
        dfs: dict[str, pd.DataFrame] = {}
        prefix = ctx.source_name

        if ctx.df is not None:
            dfs[f"{prefix}__event_log"] = ctx.df
        if ctx._orders is not None:
            dfs[f"{prefix}__orders"] = ctx._orders

        for col, frame in zip(ctx.resource_id_columns, ctx._resource_entity_frames):
            dfs[f"{prefix}__resources__{col}"] = frame

        for col, frame in zip(ctx.part_mappings, ctx._part_entity_frames):
            dfs[f"{prefix}__parts__{col}"] = frame

        for view in ctx._execution_views:
            type_label = view.event_type.name.lower()
            dfs[f"{prefix}__exec__{type_label}__{view.execution_id_column}"] = view.df

        if dfs:
            self._interim_writer.write_many(InterimStage.OBJECT_COLLECTION, dfs)


if __name__ == "__main__":
    pass
