# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2022-2026
# This file was developed with AI assistance.
"""This file tests the entity transformations of the TransformationController.

One test per kind of transformation (assembly, blank, ingredient, disassembly,
destroy, create, support, unsupport). The transformation runs through a real
ProcessExecution of a small Process; the rewrite replaces the tests of the
former API (``TransformationModel.get_transformed_entities(input_parts=...)``,
transformation types ``DISASSEMBLE`` / ``UNSUPPORT``).

Usage example:
    pytest -q ofact/twin/state_model/test/test_processes.py
"""

from datetime import datetime, timedelta

import ofact.twin.state_model.entities as ent
import ofact.twin.state_model.process_models as pm
import ofact.twin.state_model.processes as pro

_NODE = pm.EntityTransformationNode
_TYPE = _NODE.TransformationTypes
_IO = _NODE.IoBehaviours
_START = datetime(2026, 1, 1)


def _node(entity_type, transformation_type, io_behaviour=_IO.EXIST, amount=1):
    return _NODE(
        identification=None,
        entity_type=entity_type,
        amount=amount,
        quality=None,
        transformation_type=transformation_type,
        io_behaviour=io_behaviour,
    )


def _link(parents, child):
    for parent in parents:
        parent.add_child(child)
    child.add_parent(*parents)


def _transform(root_nodes, parts=(), resources=()):
    """Run the transformation of a Process with these root nodes.

    Returns:
        transformed parts, transformed resources, destroyed parts, transited
        entities, half transited entities.
    """
    controller = pro.TransformationController(
        transformation_model=pm.TransformationModel(
            identification=None, root_nodes=list(root_nodes)
        )
    )
    process = pro.Process(
        "transformation",
        lead_time_controller=pro.ProcessTimeController(
            pm.SimpleSingleValueDistributedProcessTimeModel(60)
        ),
        transition_controller=pro.TransitionController(pm.TransitionModel([], [])),
        quality_controller=pro.QualityController(
            pm.SimpleBernoulliDistributedQualityModel()
        ),
        transformation_controller=controller,
        resource_controller=pro.ResourceController(pm.ResourceModel([])),
    )
    process_execution = pro.ProcessExecution(
        pro.ProcessExecution.EventTypes.PLAN,
        process,
        executed_start_time=_START,
        executed_end_time=_START + timedelta(seconds=60),
        parts_involved=list(parts),
        resources_used=list(resources),
    )
    return controller.get_transformed_entities(
        process_execution, sequence_already_ensured=True
    )


def _agv(main_type):
    storage = ent.Storage(
        "agv_storage",
        ent.EntityType("storage"),
        capacity=1,
        allowed_entity_type=main_type,
    )
    return ent.ActiveMovingResource(
        "agv", ent.EntityType("agv"), storage_places={main_type: [storage]}
    )


def test_identifications_are_consecutive():
    first = ent.EntityType("first").identification
    second = ent.EntityType("second").identification

    assert second == first + 1


def test_assembly_makes_the_sub_part_part_of_the_main_part():
    main_type, sub_type = ent.EntityType("main"), ent.EntityType("sub")
    main_in, sub_in = (
        _node(main_type, _TYPE.MAIN_ENTITY),
        _node(sub_type, _TYPE.SUB_ENTITY),
    )
    _link([main_in, sub_in], _node(main_type, _TYPE.MAIN_ENTITY))
    main, sub = ent.Part("main", main_type), ent.Part("sub", sub_type)

    transformed, _, destroyed, _, _ = _transform(
        [main_in, sub_in], parts=[(main, main_in), (sub, sub_in)]
    )

    assert [part for part, _ in transformed] == [main]
    assert sub.part_of is main
    assert main.parts == [sub]
    assert destroyed == []


def test_blank_keeps_the_main_part_unchanged():
    main_type = ent.EntityType("main")
    main_in = _node(main_type, _TYPE.MAIN_ENTITY)
    _link([main_in], _node(main_type, _TYPE.MAIN_ENTITY))
    main = ent.Part("main", main_type)

    transformed, _, destroyed, _, _ = _transform([main_in], parts=[(main, main_in)])

    assert [part for part, _ in transformed] == [main]
    assert not main.parts
    assert destroyed == []


def test_an_ingredient_becomes_part_of_the_main_part():
    main_type, ink_type = ent.EntityType("main"), ent.EntityType("ink")
    main_in, ink_in = (
        _node(main_type, _TYPE.MAIN_ENTITY),
        _node(ink_type, _TYPE.INGREDIENT),
    )
    _link([main_in, ink_in], _node(main_type, _TYPE.MAIN_ENTITY))
    main, ink = ent.Part("main", main_type), ent.Part("ink", ink_type)

    transformed, _, _, _, _ = _transform(
        [main_in, ink_in], parts=[(main, main_in), (ink, ink_in)]
    )

    assert [part for part, _ in transformed] == [main]
    assert ink.part_of is main


def test_disassembly_releases_the_removable_sub_part():
    main_type, sub_type = ent.EntityType("main"), ent.EntityType("sub")
    main_in = _node(main_type, _TYPE.MAIN_ENTITY)
    main_out, sub_out = (
        _node(main_type, _TYPE.MAIN_ENTITY),
        _node(sub_type, _TYPE.SUB_ENTITY),
    )
    main_in.add_child(main_out, sub_out)
    main_out.add_parent(main_in)
    sub_out.add_parent(main_in)
    main, sub = ent.Part("main", main_type), ent.Part("sub", sub_type)
    sub.part_of = main
    main.parts = [sub]
    main.part_removable = [True]

    transformed, _, _, _, _ = _transform([main_in], parts=[(main, main_in)])

    assert [(part, node.transformation_type) for part, node in transformed] == [
        (main, _TYPE.MAIN_ENTITY),
        (sub, _TYPE.SUB_ENTITY),
    ]
    assert sub.part_of is None
    assert not main.parts


def test_destroy_moves_the_part_to_the_destroyed_parts():
    main_type = ent.EntityType("main")
    main_in = _node(main_type, _TYPE.MAIN_ENTITY, _IO.DESTROYED)
    main = ent.Part("main", main_type)

    transformed, _, destroyed, _, _ = _transform([main_in], parts=[(main, main_in)])

    assert transformed == []
    assert [part for part, _ in destroyed] == [main]


def test_create_makes_the_amount_of_new_parts_once_each():
    main_type = ent.EntityType("main")
    main_in = _node(main_type, _TYPE.MAIN_ENTITY, _IO.CREATED, amount=2)

    transformed, _, _, _, _ = _transform([main_in])
    parts = [part for part, _ in transformed]

    assert len(parts) == 2
    assert len({id(part) for part in parts}) == 2
    assert all(part.entity_type is main_type for part in parts)


def test_support_puts_the_main_part_on_the_support_resource():
    main_type = ent.EntityType("main")
    agv = _agv(main_type)
    main_in, support_in = (
        _node(main_type, _TYPE.MAIN_ENTITY),
        _node(agv.entity_type, _TYPE.SUPPORT),
    )
    _link([main_in, support_in], _node(main_type, _TYPE.MAIN_ENTITY))
    main = ent.Part("main", main_type)

    transformed, _, _, transited, _ = _transform(
        [main_in, support_in], parts=[(main, main_in)], resources=[(agv, support_in)]
    )

    assert [part for part, _ in transformed] == [main]
    assert transited == [main]
    assert main.situated_in.name == "agv_storage"


def test_unsupport_takes_the_main_part_from_the_support_resource():
    main_type = ent.EntityType("main")
    agv = _agv(main_type)
    main = ent.Part("main", main_type)
    agv.add_entity(main)
    main_in = _node(main_type, _TYPE.MAIN_ENTITY)
    main_out, support_out = (
        _node(main_type, _TYPE.MAIN_ENTITY),
        _node(agv.entity_type, _TYPE.SUPPORT),
    )
    main_in.add_child(main_out, support_out)
    main_out.add_parent(main_in)
    support_out.add_parent(main_in)

    transformed, _, _, transited, half_transited = _transform(
        [main_in], parts=[(main, main_in)], resources=[(agv, support_out)]
    )

    assert [part for part, _ in transformed] == [main]
    assert transited == []
    assert half_transited == [main]
    assert main.situated_in is None
