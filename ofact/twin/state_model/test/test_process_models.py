# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the process models of the State Model.

Process time models (expected and sampled lead time, resource performance),
quality model, ResourceGroup / ResourceModel, TransitionModel and the
predicates of the EntityTransformationNode.

Usage example:
    pytest -q ofact/twin/state_model/test/test_process_models.py
"""

import numpy as np

import ofact.twin.state_model.entities as ent
import ofact.twin.state_model.process_models as pm

_NODE = pm.EntityTransformationNode
_TYPE = _NODE.TransformationTypes
_IO = _NODE.IoBehaviours


def _node(entity_type, transformation_type, quality=None, amount=1):
    return _NODE(
        identification=None,
        entity_type=entity_type,
        amount=amount,
        quality=quality,
        transformation_type=transformation_type,
        io_behaviour=_IO.EXIST,
    )


# process time models


def test_a_single_value_time_model_returns_its_value():
    time_model = pm.SimpleSingleValueDistributedProcessTimeModel(60)

    assert time_model.get_expected_value() == 60
    assert time_model.get_random_number() == 60


def test_a_negative_time_is_cut_to_zero_unless_allowed():
    time_model = pm.SimpleSingleValueDistributedProcessTimeModel(-5)

    assert time_model.get_random_number() == 0
    assert time_model.get_random_number(negative_values_allowed=True) == -5


def test_a_normal_time_model_expects_its_mean_and_samples_no_negative_time():
    np.random.seed(0)
    time_model = pm.SimpleNormalDistributedProcessTimeModel(mue=10, sigma=50)

    samples = [time_model.get_random_number() for _ in range(200)]

    assert time_model.get_expected_value() == 10
    assert min(samples) == 0
    assert len(set(samples)) > 1


def test_the_lead_time_at_a_station_is_the_time_of_the_model():
    station = ent.WorkStation("printer", ent.EntityType("station"), capacity=1)
    time_model = pm.SimpleSingleValueDistributedProcessTimeModel(60)

    assert time_model.get_estimated_process_lead_time(main_resource=station) == 60


def test_the_lead_time_of_a_moving_resource_scales_with_distance_by_speed():
    agv = ent.ActiveMovingResource("agv", ent.EntityType("agv"), speed=2)
    time_model = pm.SimpleSingleValueDistributedProcessTimeModel(60)

    assert (
        time_model.get_estimated_process_lead_time(main_resource=agv, distance=100)
        == 60 * 100 / 2
    )


# quality model


def test_a_certain_quality_model_always_returns_the_successful_value():
    quality_model = pm.SimpleBernoulliDistributedQualityModel(probability=1.0)

    assert {quality_model.get_random_number() for _ in range(20)} == {1.0}


def test_an_impossible_quality_model_always_returns_the_not_successful_value():
    quality_model = pm.SimpleBernoulliDistributedQualityModel(probability=0.0)

    assert {quality_model.get_random_number() for _ in range(20)} == {0.0}


def test_the_expected_quality_weights_the_two_values_by_the_probability():
    quality_model = pm.SimpleBernoulliDistributedQualityModel(
        probability=0.75, not_successful_value=0.0, successful_value=1.0
    )

    assert quality_model.get_expected_value() == 0.75


# resource group and resource model


def _printing_group():
    station, worker, ink = (
        ent.EntityType("station"),
        ent.EntityType("worker"),
        ent.EntityType("ink"),
    )
    return pm.ResourceGroup([station, worker], [station]), station, worker, ink


def test_only_a_main_resource_type_can_be_the_main_resource():
    group, station, worker, _ = _printing_group()

    assert group.check_ability_to_perform_process_as_main_resource(
        ent.WorkStation("printer", station, capacity=1)
    )
    assert not group.check_ability_to_perform_process_as_main_resource(
        ent.WorkStation("person", worker, capacity=1)
    )
    assert not group.check_ability_to_perform_process_as_main_resource(None)


def test_the_needed_resources_are_the_types_not_yet_assigned():
    group, station, worker, _ = _printing_group()
    printer = ent.WorkStation("printer", station, capacity=1)

    assert group.get_needed_resources([]) == [station, worker]
    assert group.get_needed_resources([printer]) == [worker]


def test_the_resources_without_the_main_resource():
    group, _, worker, _ = _printing_group()

    assert group.get_resources_without_main_resource() == [worker]


def test_a_resource_of_another_type_cannot_join_the_group():
    group, station, _, ink = _printing_group()

    assert group.check_ability_to_perform_process_as_resource(
        ent.WorkStation("printer", station, capacity=1), []
    )
    assert not group.check_ability_to_perform_process_as_resource(
        ent.WorkStation("tank", ink, capacity=1), []
    )


def test_a_group_does_not_apply_with_another_main_resource():
    group, station, worker, _ = _printing_group()
    printer = ent.WorkStation("printer", station, capacity=1)
    person = ent.WorkStation("person", worker, capacity=1)

    assert group.check_resource_group_applicability([printer, person], printer)
    assert not group.check_resource_group_applicability([printer, person], person)


def test_a_copied_resource_group_has_its_own_lists():
    group, _, _, ink = _printing_group()

    copied = group.copy()
    copied.resources.append(ink)

    assert ink not in group.resources


def test_a_copied_resource_model_keeps_its_resource_groups():
    group, _, _, _ = _printing_group()
    resource_model = pm.ResourceModel([group])

    copied = resource_model.copy()

    assert copied is not None
    assert copied.resource_groups == [group]
    assert copied.resource_groups is not resource_model.resource_groups


# transition model


def test_destinations_follow_only_from_a_possible_origin():
    storage_type = ent.EntityType("storage")
    warehouse = ent.Storage(
        "warehouse", storage_type, capacity=1, allowed_entity_type=storage_type
    )
    station = ent.Storage(
        "station", storage_type, capacity=1, allowed_entity_type=storage_type
    )
    elsewhere = ent.Storage(
        "elsewhere", storage_type, capacity=1, allowed_entity_type=storage_type
    )
    transition_model = pm.TransitionModel([warehouse], [station])

    assert transition_model.get_possible_origins() == [warehouse]
    assert transition_model.get_possible_destinations() == [station]
    assert transition_model.get_possible_destinations(origin=warehouse) == [station]
    assert transition_model.get_possible_destinations(origin=elsewhere) == []


# entity transformation node


def test_a_sub_entity_feeding_a_main_entity_is_an_assembly():
    main_type, sub_type = ent.EntityType("main"), ent.EntityType("sub")
    sub_in, main_out = (
        _node(sub_type, _TYPE.SUB_ENTITY),
        _node(main_type, _TYPE.MAIN_ENTITY),
    )
    sub_in.add_child(main_out)
    main_out.add_parent(sub_in)

    assert sub_in.is_assembly()
    assert not sub_in.is_disassembly()


def test_a_sub_entity_following_a_main_entity_is_a_disassembly():
    main_type, sub_type = ent.EntityType("main"), ent.EntityType("sub")
    main_in, sub_out = (
        _node(main_type, _TYPE.MAIN_ENTITY),
        _node(sub_type, _TYPE.SUB_ENTITY),
    )
    main_in.add_child(sub_out)
    sub_out.add_parent(main_in)

    assert sub_out.is_disassembly()
    assert not sub_out.is_assembly()


def test_a_support_feeding_a_main_entity_marries_and_one_following_it_unsupports():
    main_type, agv_type = ent.EntityType("main"), ent.EntityType("agv")
    support_in, main_mid = (
        _node(agv_type, _TYPE.SUPPORT),
        _node(main_type, _TYPE.MAIN_ENTITY),
    )
    support_out = _node(agv_type, _TYPE.SUPPORT)
    support_in.add_child(main_mid)
    main_mid.add_parent(support_in)
    main_mid.add_child(support_out)
    support_out.add_parent(main_mid)

    assert support_in.is_support() and not support_in.is_unsupport()
    assert support_out.is_unsupport() and not support_out.is_support()


def test_the_quality_check_needs_an_inspected_quality():
    part_type = ent.EntityType("shirt")
    node = _node(part_type, _TYPE.MAIN_ENTITY, quality=0.8)
    not_inspected = ent.Part("a", part_type)
    good = ent.Part("b", part_type, inspected_quality=0.9)
    bad = ent.Part("c", part_type, inspected_quality=0.5)

    assert not node.quality_sufficient(not_inspected)
    assert node.quality_sufficient(good)
    assert not node.quality_sufficient(bad)
    assert _node(part_type, _TYPE.MAIN_ENTITY).quality_sufficient(not_inspected)


def test_the_node_needs_its_amount_and_entity_type():
    shirt_type, ink_type = ent.EntityType("shirt"), ent.EntityType("ink")
    node = _node(shirt_type, _TYPE.MAIN_ENTITY, amount=2)

    assert node.amount_available(2) and not node.amount_available(1)
    assert node.entity_usable(ent.Part("a", shirt_type))
    assert not node.entity_usable(ent.Part("b", ink_type))
