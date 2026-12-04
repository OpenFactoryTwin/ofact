# tests/test_sm_update_plan_actual.py — tests for sm_update.py PLAN/ACTUAL handling
# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""Tests for sm_update.py ProcessExecution handling (PLAN and ACTUAL)."""

import ofact.twin.state_model.entities as ent
import ofact.twin.state_model.process_models as pm
import ofact.twin.state_model.processes as pro
from ofact.env.data_integration.cache import ObjectCacheDataIntegration
from ofact.env.data_integration.generation_and_integration.integration.sm_update import (
    StateModelUpdate,
)
from ofact.twin.change_handler.change_handler import ChangeHandlerPhysicalWorld
from ofact.twin.state_model.model import StateModel


def create_minimal_state_model():
    """Create minimal StateModel for testing: one Process, one Resource, one Part."""
    plant = ent.Plant(
        name="Test Plant",
        corners=[(0, 0)],
        current_time=0,
        work_calendar=None,
        identification=None,
    )

    part_type = ent.PartType(identification=None, name="Test Part Type")
    resource_type = ent.EntityType(identification=None, name="Test Resource Type")

    part = ent.Part(identification=None, name="Test Part", entity_type=part_type)

    resource = ent.StationaryResource(
        identification=None,
        name="Test Resource",
        entity_type=resource_type,
        plant=plant,
        position=(0, 0),
        length=10,
        width=10,
        entry_edge=None,
        exit_edge=None,
    )

    main_entity_node = pro.EntityTransformationNode(
        identification=None,
        entity_type=part_type,
        amount=1,
        quality=1,
        transformation_type=pro.EntityTransformationNode.TransformationTypes.MAIN_ENTITY,
        io_behaviour=pro.EntityTransformationNode.IoBehaviours.CREATED,
    )
    transformation_model = pro.TransformationModel(
        identification=None, root_nodes=[main_entity_node]
    )
    resource_model = pro.ResourceModel(identification=None, resource_groups=[])
    transition_model = pro.TransitionModel(
        identification=None, possible_origins=[], possible_destinations=[]
    )
    quality_model = pm.SimpleBernoulliDistributedQualityModel(
        probability=1.0, identification=None
    )
    process_time_model = pm.SimpleSingleValueDistributedProcessTimeModel(
        value=1, identification=None
    )

    process = pro.Process(
        name="Test Process",
        identification=None,
        lead_time_controller=pro.ProcessTimeController(
            process_time_model, identification=None
        ),
        quality_controller=pro.QualityController(quality_model, identification=None),
        resource_controller=pro.ResourceController(resource_model, identification=None),
        transition_controller=pro.TransitionController(
            transition_model, identification=None
        ),
        transformation_controller=pro.TransformationController(
            transformation_model, identification=None
        ),
    )

    state_model = StateModel(
        entity_types=[part_type, resource_type],
        plant=plant,
        parts={part_type: [part]},
        obstacles=[],
        stationary_resources={resource_type: [resource]},
        passive_moving_resources={},
        active_moving_resources={},
        entity_transformation_nodes=[main_entity_node],
        processes=StateModel.prepare_processes([process]),
        process_executions=[],
        order_pool=[],
        customer_base=[],
        features=[],
        feature_clusters={},
    )

    return state_model, process, resource, part


def create_sm_update(state_model):
    """Create StateModelUpdate with a real cache and change handler (no mocking)."""
    return StateModelUpdate(
        object_cache=ObjectCacheDataIntegration(),
        change_handler=ChangeHandlerPhysicalWorld(
            digital_twin=state_model, environment=None, agents=None
        ),
        state_model=state_model,
        source_application_name="TestSource",
    )


def test_event_type_from_data_not_overwritten():
    """T-0001: event_type from data should be respected, not overwritten by hardcoded PLAN."""
    state_model, process, resource, part = create_minimal_state_model()
    sm_update = create_sm_update(state_model)

    # Simulate ACTUAL dict as it comes from object_collection
    actual_dict = {
        "external_identifications": {"TestSource": ["PE_ACTUAL_001"]},
        "process": process,
        "event_type": pro.ProcessExecutionTypes.ACTUAL,  # ACTUAL from data
        "source_application": pro.SourceApplicationTypes.REAL_WORLD("Shop floor"),
        "executed_start_time": 100,
        "executed_end_time": 200,
        "main_resource": resource,
        "origin": resource,
        "destination": resource,
        "order": None,
        "parts_involved": [
            (
                part,
                pro.EntityTransformationNode(
                    identification=None,
                    entity_type=part.entity_type,
                    amount=1,
                    quality=1,
                    transformation_type=pro.EntityTransformationNode.TransformationTypes.MAIN_ENTITY,
                    io_behaviour=pro.EntityTransformationNode.IoBehaviours.CREATED,
                ),
            )
        ],
        "resources_used": [
            (
                resource,
                pro.EntityTransformationNode(
                    identification=None,
                    entity_type=resource.entity_type,
                    amount=1,
                    quality=1,
                    transformation_type=pro.EntityTransformationNode.TransformationTypes.SUPPORT,
                    io_behaviour=pro.EntityTransformationNode.IoBehaviours.EXIST,
                ),
            )
        ],
    }

    # Create instantiation dict (this calls _create_instantiation_dict)
    instantiation_dict = sm_update._create_instantiation_dict(
        type_="ProcessExecution", object_=actual_dict
    )

    # event_type should be preserved from data (ACTUAL), not overwritten to PLAN
    assert instantiation_dict["event_type"] == pro.ProcessExecutionTypes.ACTUAL, (
        "event_type should be ACTUAL from data, not overwritten to PLAN"
    )
    assert instantiation_dict["source_application"] is not None, (
        "source_application should be set"
    )


def test_plans_only_flow_unchanged():
    """T-0001: PLAN-only data flow should work unchanged (backward compatibility)."""
    state_model, process, resource, part = create_minimal_state_model()
    sm_update = create_sm_update(state_model)

    # Simulate PLAN dict (ModelGeneration case, no event_type set)
    plan_dict = {
        "external_identifications": {"TestSource": ["PE_PLAN_001"]},
        "process": process,
        "executed_start_time": 100,
        "executed_end_time": 200,
    }

    # Create instantiation dict and instantiate
    plan_instantiation_dict = sm_update._create_instantiation_dict(
        type_="ProcessExecution", object_=plan_dict
    )
    sm_update._instantiate_object(
        type_="ProcessExecution",
        object_dict=plan_dict,
        object_para_dict=plan_instantiation_dict,
    )

    plan_pe = sm_update.cache[str(plan_dict["external_identifications"])]

    # Should default to PLAN when event_type is absent
    assert plan_pe.event_type == pro.ProcessExecutionTypes.PLAN, (
        "event_type should default to PLAN when absent"
    )
    assert plan_pe.source_application is not None


def test_connected_pe_dict_resolution():
    """T-0002: connected_process_execution dict reference should be resolved to object."""
    state_model, process, resource, part = create_minimal_state_model()
    sm_update = create_sm_update(state_model)

    # PLAN dict (will be instantiated first)
    plan_dict = {
        "external_identifications": {"TestSource": ["PE_PLAN_001"]},
        "process": process,
        "event_type": pro.ProcessExecutionTypes.PLAN,
        "executed_start_time": 100,
        "executed_end_time": 200,
        "main_resource": resource,
    }

    # ACTUAL dict with connected_process_execution = PLAN dict (not yet in cache)
    actual_dict = {
        "external_identifications": {"TestSource": ["PE_ACTUAL_001"]},
        "process": process,
        "event_type": pro.ProcessExecutionTypes.ACTUAL,
        "connected_process_execution": plan_dict,  # Reference to PLAN dict
        "executed_start_time": 100,
        "executed_end_time": 200,
        "main_resource": resource,
    }

    # Process PLAN first (this should instantiate it)
    plan_instantiation_dict = sm_update._create_instantiation_dict(
        type_="ProcessExecution", object_=plan_dict
    )
    sm_update._instantiate_object(
        type_="ProcessExecution",
        object_dict=plan_dict,
        object_para_dict=plan_instantiation_dict,
    )

    # Now process ACTUAL (this should resolve the connected_process_execution dict)
    actual_instantiation_dict = sm_update._create_instantiation_dict(
        type_="ProcessExecution", object_=actual_dict
    )

    # connected_process_execution should now be a ProcessExecution object (the PLAN)
    assert actual_instantiation_dict["connected_process_execution"] is not None, (
        "connected_process_execution should be resolved"
    )
    assert isinstance(
        actual_instantiation_dict["connected_process_execution"], pro.ProcessExecution
    ), "connected_process_execution should be a ProcessExecution object, not a dict"
