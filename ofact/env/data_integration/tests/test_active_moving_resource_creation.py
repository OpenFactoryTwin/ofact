# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the wiring of the bipartite mobility classification into the
object collection (ADR 0040): resources classified mobile are created as
ActiveMovingResource and resolved under that class; stationary ones keep the
legacy behavior.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_active_moving_resource_creation.py
"""

from ofact.env.data_integration.cache import ObjectCacheAutoModelling
from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.generation_and_integration.collection_context import (
    CollectionContext,
)
from ofact.env.data_integration.generation_and_integration.object_collection import (
    CollectionPhase,
    ObjectLevelPhase,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardClasses as C,
)
from ofact.env.data_integration.generation_and_integration.generation.sm_object_generation import (
    StateModelObjectGeneration,
)
from ofact.twin.state_model.entities import (
    ActiveMovingResource,
    EntityType,
    StationaryResource,
)
from ofact.twin.state_model.probabilities import ProbabilityDistribution


def _object_level(mobility: dict) -> tuple[ObjectLevelPhase, ObjectCacheAutoModelling]:
    """Object level phase on a context with the given {resource name: class string}."""
    ctx = CollectionContext(source_name="executions")
    ctx._resource_class_by_name = mobility
    cache = ObjectCacheAutoModelling()
    phase = ObjectLevelPhase(
        ctx,
        cache,
        StateModelObjectGeneration(),
        PipelineType.MODEL_GENERATION,
        "t_shirt",
    )
    return phase, cache


def test_mobile_resource_is_created_as_active_moving_resource():
    phase, cache = _object_level({"agv_1": C.NON_STATIONARY_RESOURCE.string})
    phase._handle_resource("agv_1", take_existing=True)
    agv = cache.get_object(class_name="ActiveMovingResource", id_="agv_1")
    assert isinstance(agv, ActiveMovingResource)
    assert isinstance(agv.entity_type, EntityType)
    assert cache.get_object(class_name="StationaryResource", id_="agv_1") is None


def test_created_moving_resource_keeps_the_distribution_speed_default():
    era = StateModelObjectGeneration()
    agv = era.get_active_moving_resource(name="agv_1")
    # the class default stays: no None from the distribution-typed dummy
    assert agv.speed is not None
    assert isinstance(agv.speed, ProbabilityDistribution)
    assert agv.speed.get_expected_value() == 1.0


def test_stationary_resource_keeps_the_legacy_class():
    phase, cache = _object_level({"agv_1": C.NON_STATIONARY_RESOURCE.string})
    phase._handle_resource("screen_printer_ws", take_existing=True)
    printer = cache.get_object(class_name="StationaryResource", id_="screen_printer_ws")
    assert isinstance(printer, StationaryResource)
    assert (
        cache.get_object(class_name="ActiveMovingResource", id_="screen_printer_ws")
        is None
    )


def test_unknown_resource_keeps_stationary_as_fallback():
    phase, cache = _object_level({})
    phase._handle_resource("main_warehouse_w", take_existing=True)
    warehouse = cache.get_object(
        class_name="StationaryResource", id_="main_warehouse_w"
    )
    assert isinstance(warehouse, StationaryResource)


def test_repeated_handling_does_not_duplicate_the_moving_resource():
    phase, cache = _object_level({"agv_1": C.NON_STATIONARY_RESOURCE.string})
    phase._handle_resource("agv_1", take_existing=True)
    phase._handle_resource("agv_1", take_existing=True)
    assert len(cache.get_objects(class_name="ActiveMovingResource", id_="agv_1")) == 1


def test_later_source_without_classes_keeps_the_moving_resource():
    """A later source with its OWN context (e.g. resource_layout) must not
    re-create an already moving resource as StationaryResource."""
    phase, cache = _object_level({"agv_1": C.NON_STATIONARY_RESOURCE.string})
    phase._handle_resource("agv_1", take_existing=True)

    layout_ctx = CollectionContext(source_name="resource_layout")
    layout_phase = ObjectLevelPhase(
        layout_ctx,
        cache,
        StateModelObjectGeneration(),
        PipelineType.MODEL_GENERATION,
        "t_shirt",
    )
    layout_phase._handle_resource("agv_1", take_existing=True)

    assert cache.get_object(class_name="StationaryResource", id_="agv_1") is None
    assert len(cache.get_objects(class_name="ActiveMovingResource", id_="agv_1")) == 1


def test_origin_destination_lookup_resolves_the_moving_resource():
    phase, cache = _object_level({"agv_1": C.NON_STATIONARY_RESOURCE.string})
    phase._handle_resource("agv_1", take_existing=True)
    agv = cache.get_object(class_name="ActiveMovingResource", id_="agv_1")
    event_row = {"destination_column": "agv_1"}
    assert (
        phase._get_origin_destination_resource(event_row, "destination_column") is agv
    )


def test_collection_phase_fills_the_active_moving_resources_slot():
    phase, cache = _object_level({"agv_1": C.NON_STATIONARY_RESOURCE.string})
    phase._handle_resource("agv_1", take_existing=True)
    phase._handle_resource("screen_printer_ws", take_existing=True)
    agv = cache.get_object(class_name="ActiveMovingResource", id_="agv_1")
    printer = cache.get_object(class_name="StationaryResource", id_="screen_printer_ws")

    collected = CollectionPhase(
        cache, StateModelObjectGeneration()
    )._collect_state_model_objects()

    assert collected[6] == {agv.entity_type: [agv]}
    assert collected[5] == {}
    stationary_by_entity_type = collected[4]
    assert printer in stationary_by_entity_type[printer.entity_type]
