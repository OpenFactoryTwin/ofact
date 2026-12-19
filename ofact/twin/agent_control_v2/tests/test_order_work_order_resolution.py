# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the OrderAgent's Work Order Resolution (Block 2) and Block 1 rule (T-0100).

A real StateModel holds two features of a t-shirt (print, pack) whose value
added processes follow each other (print -> pack), and a feature without any
value added process.

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_order_work_order_resolution.py
"""

from types import SimpleNamespace
from uuid import uuid4

import pytest

import ofact.twin.state_model.entities as ent
import ofact.twin.state_model.process_models as pm
import ofact.twin.state_model.processes as pr
from ofact.twin.agent_control_v2.agent_context.order import (
    OrderOutcome,
    OrderProgress,
    ValueAddedProcessState,
)
from ofact.twin.agent_control_v2.behaviours.order import (
    RELEASE_SUBJECT,
    OrderCFPResponder,
    OrderProposalReaction,
)
from ofact.twin.agent_control_v2.config.agent_config import OrderAgentConfig, Strategy
from ofact.twin.agent_control_v2.services.work_order_resolver import (
    WorkOrderResolutionError,
    WorkOrderResolver,
)
from ofact.twin.agent_control_v2.utils.messaging_models import EntityRequestCFP
from ofact.twin.state_model.model import StateModel
from ofact.twin.state_model.sales import Feature, FeatureCluster, Order


def _controllers(t_shirt):
    return dict(
        lead_time_controller=pr.ProcessTimeController(
            pm.SimpleSingleValueDistributedProcessTimeModel(60)
        ),
        transition_controller=pr.TransitionController(pm.TransitionModel([], [])),
        quality_controller=pr.QualityController(
            pm.SimpleBernoulliDistributedQualityModel()
        ),
        transformation_controller=pr.TransformationController(
            pm.TransformationModel([])
        ),
        resource_controller=pr.ResourceController(
            pm.ResourceModel([pm.ResourceGroup([t_shirt], [t_shirt])])
        ),
    )


class _Shop:
    """Real StateModel with the features print and pack (print -> pack) and gift wrap (no VAP)."""

    def __init__(self):
        self.t_shirt = ent.EntityType("t_shirt")
        cluster = FeatureCluster("design", product_class=self.t_shirt)
        self.print_feature = Feature("print", cluster)
        self.pack_feature = Feature("pack", cluster)
        self.gift_wrap = Feature("gift_wrap", cluster)
        self.no_pack = Feature("no_pack", cluster, is_not_chosen_option=True)
        self.print_vap = pr.ValueAddedProcess(
            "print_vap",
            feature=self.print_feature,
            predecessors=[],
            successors=[],
            **_controllers(self.t_shirt),
        )
        self.pack_vap = pr.ValueAddedProcess(
            "pack_vap",
            feature=self.pack_feature,
            predecessors=[(self.print_vap,)],
            successors=[],
            **_controllers(self.t_shirt),
        )
        self.print_vap.successors = [self.pack_vap]
        self.state_model = StateModel(
            entity_types=[self.t_shirt],
            plant=None,
            parts={},
            obstacles=[],
            stationary_resources={},
            passive_moving_resources={},
            active_moving_resources={},
            entity_transformation_nodes=[],
            processes={
                pr.ValueAddedProcess: [self.print_vap, self.pack_vap],
                pr.Process: [],
            },
            process_executions=[],
            order_pool=[],
            customer_base=[],
            features=[
                self.print_feature,
                self.pack_feature,
                self.gift_wrap,
                self.no_pack,
            ],
            feature_clusters={self.t_shirt: [cluster]},
        )

    def order(self, *features):
        return Order(identifier="o", features_requested=list(features))


@pytest.fixture
def shop():
    return _Shop()


# ---------- WorkOrderResolver ----------


def test_priority_chart_holds_the_value_added_processes_of_the_feature_pool(shop):
    chart = WorkOrderResolver(shop.state_model).resolve(
        shop.order(shop.print_feature, shop.pack_feature)
    )
    names = {node.name: node for node in chart.vaps.values()}
    assert (sorted(names), names["pack_vap"].predecessors) == (
        ["pack_vap", "print_vap"],
        [shop.print_vap.identification],
    )


def test_feature_without_value_added_process_is_reported_by_name(shop):
    resolver = WorkOrderResolver(shop.state_model)
    with pytest.raises(WorkOrderResolutionError, match="gift_wrap"):
        resolver.resolve(shop.order(shop.print_feature, shop.gift_wrap))


def test_not_chosen_option_needs_no_value_added_process(shop):
    chart = WorkOrderResolver(shop.state_model).resolve(
        shop.order(shop.print_feature, shop.no_pack)
    )
    assert [node.name for node in chart.vaps.values()] == ["print_vap"]


def test_not_chosen_option_is_done_also_for_a_cached_configuration(shop):
    resolver = WorkOrderResolver(shop.state_model)
    resolver.resolve(shop.order(shop.print_feature, shop.no_pack))
    second = shop.order(shop.print_feature, shop.no_pack)
    resolver.resolve(second)
    assert second.features_requested == [shop.print_feature]


def test_same_product_configuration_reuses_the_priority_chart(shop):
    resolver = WorkOrderResolver(shop.state_model)
    first = resolver.resolve(shop.order(shop.print_feature, shop.pack_feature))
    second = resolver.resolve(shop.order(shop.pack_feature, shop.print_feature))
    assert first is second


def test_active_resolver_is_required_when_none_is_injected():
    WorkOrderResolver.deactivate()
    with pytest.raises(RuntimeError):
        WorkOrderResolver.active()


# ---------- OrderAgent Block 2 (accepted release) ----------


def _accept_release(shop, order):
    agent, record = _released(shop, order)
    return agent.order_progress, record


def _released(shop, order):
    behaviour = OrderProposalReaction()
    behaviour.agent = SimpleNamespace(
        name="order_agent_1",
        jid="order_agent_1@localhost",
        order=order,
        work_order_resolver=WorkOrderResolver(shop.state_model),
        order_progress=OrderProgress(owner_agent_id="order_agent_1"),
        time_provider=SimpleNamespace(current_tick=0),
        get=lambda key: None,
    )
    cfp = EntityRequestCFP(
        subject=RELEASE_SUBJECT,
        cfp_id=uuid4(),
        sender_id="opa@localhost",
        deadline_tick=10,
        target_location="",
    )
    behaviour.handle_accepted(cfp, proposal=None)
    return behaviour.agent, behaviour.agent.order_progress.iter_records()[0]


def test_accepted_order_gets_a_work_order_of_its_features(shop):
    agent, record = _released(shop, shop.order(shop.print_feature, shop.pack_feature))
    work_order = agent.work_orders[record.order_id]
    assert (
        {v.name for v in work_order.get_value_added_processes_requested_lst()},
        [v.name for v in work_order.possible_value_added_processes],
    ) == ({"print_vap", "pack_vap"}, ["print_vap"])


def test_failed_resolution_gets_no_work_order(shop):
    agent, record = _released(shop, shop.order(shop.gift_wrap))
    assert record.order_id not in getattr(agent, "work_orders", {})


def test_accepted_order_holds_its_vaps_first_eligible_successor_pending(shop):
    progress, record = _accept_release(
        shop, shop.order(shop.print_feature, shop.pack_feature)
    )
    states = {
        instances[0].vap_name: instances[0].state
        for instances in record.vap_progress.values()
    }
    assert states == {
        "print_vap": ValueAddedProcessState.ELIGIBLE,
        "pack_vap": ValueAddedProcessState.PENDING,
    }


def test_not_derivable_order_fails_with_reason(shop):
    progress, record = _accept_release(shop, shop.order(shop.gift_wrap))
    assert (
        progress.is_finished(record.order_id),
        "gift_wrap" in record.failure_reason,
    ) == (
        OrderOutcome.FAILED,
        True,
    )


def test_unknown_order_fails_with_reason(shop):
    progress, record = _accept_release(shop, None)
    assert progress.is_finished(record.order_id) is OrderOutcome.FAILED


# ---------- OrderAgent Block 1 (rule) ----------


def _responder(config):
    behaviour = OrderCFPResponder()
    behaviour.agent = SimpleNamespace(config=config)
    return behaviour


def _release_cfp():
    return EntityRequestCFP(
        subject=RELEASE_SUBJECT,
        cfp_id=uuid4(),
        sender_id="opa@localhost",
        deadline_tick=10,
        target_location="",
    )


def test_rule_strategy_accepts_every_release():
    assert _responder(OrderAgentConfig()).eval_cfp_fn(_release_cfp()) is True


def test_other_feasibility_strategies_are_not_implemented_yet():
    config = OrderAgentConfig(feasibility_strategy=Strategy.ML)
    with pytest.raises(NotImplementedError):
        _responder(config).eval_cfp_fn(_release_cfp())


# ---------- retry budget of a refused request (T-0102) ----------


def _requested_instance():
    progress = OrderProgress(owner_agent_id="order_agent_1")
    order_id = progress.add_record(
        order_id=uuid4(),
        priority_chart=_single_vap_chart(),
        current_tick=0,
    )
    instance = progress.get_possible_vaps(order_id)[0]
    progress.mark_vaps_requested(order_id, {instance.instance_id: uuid4()}, 0)
    return progress, order_id, instance


def _single_vap_chart():
    from ofact.twin.agent_control_v2.utils.messaging_models import (
        PriorityChart,
        ValueAddedProcessNode,
    )

    return PriorityChart(
        product_configuration_id="c",
        vaps={1: ValueAddedProcessNode(id=1, name="print_p")},
    )


def test_refused_request_within_budget_becomes_eligible_again():
    progress, order_id, instance = _requested_instance()
    progress.end_planning_cycle(order_id, [], 5, retry_budget=1)
    assert instance.state is ValueAddedProcessState.ELIGIBLE


def test_refused_request_beyond_budget_fails():
    progress, order_id, instance = _requested_instance()
    instance.postponed_attempts = 1
    progress.end_planning_cycle(order_id, [], 5, retry_budget=1)
    assert instance.state is ValueAddedProcessState.FAILED


# ---------- ADR 0030: the sequence follows the predecessors ----------


def test_successors_follow_the_predecessors_not_the_successor_list(shop):
    shop.print_vap.successors = []  # inconsistent model data (bicycle: 79 links)
    chart = WorkOrderResolver(shop.state_model).resolve(
        shop.order(shop.print_feature, shop.pack_feature)
    )
    nodes = {node.name: node for node in chart.vaps.values()}
    assert nodes["print_vap"].successors == [shop.pack_vap.identification]


def test_released_vap_becomes_eligible_although_its_predecessor_is_open(shop):
    progress, record = _accept_release(
        shop, shop.order(shop.print_feature, shop.pack_feature)
    )
    progress.release_vaps(record.order_id, {shop.pack_vap.identification}, 3)
    pack = record.vap_progress[shop.pack_vap.identification][0]
    assert (pack.state, shop.pack_vap.identification in record.frontiers) == (
        ValueAddedProcessState.ELIGIBLE,
        True,
    )


def _executed(shop, vap, order):
    from datetime import datetime, timedelta

    from ofact.twin.state_model.processes import ProcessExecution

    start = datetime(2025, 1, 1)
    execution = ProcessExecution(
        event_type=ProcessExecution.EventTypes.ACTUAL,
        process=vap,
        executed_start_time=start,
        executed_end_time=start + timedelta(seconds=30),
        order=order,
    )
    shop.state_model.add_process_execution(execution)
    return execution


def test_finished_vap_completes_the_work_order_and_releases_the_next(shop):
    from ofact.twin.agent_control_v2.behaviours.order import _complete_in_work_order
    from ofact.twin.agent_control_v2.services.stock_provider import StockProvider

    order = shop.order(shop.print_feature, shop.pack_feature)
    agent, record = _released(shop, order)
    print_instance = record.vap_progress[shop.print_vap.identification][0]
    executed = _executed(shop, shop.print_vap, order)
    StockProvider(shop.state_model).activate()
    try:
        _complete_in_work_order(
            agent, record, print_instance, [executed.identification]
        )
    finally:
        StockProvider.deactivate()
    pack = record.vap_progress[shop.pack_vap.identification][0]
    assert (pack.state, order.features_completed) == (
        ValueAddedProcessState.ELIGIBLE,
        [shop.print_feature],
    )


def test_one_of_two_alternative_predecessors_releases_the_vap(shop):
    from ofact.twin.agent_control_v2.behaviours.order import _complete_in_work_order
    from ofact.twin.agent_control_v2.services.stock_provider import StockProvider

    # pack needs print OR emboss (one predecessor tuple); the order holds both
    emboss_feature = Feature("emboss", shop.print_feature.feature_cluster)
    emboss_vap = pr.ValueAddedProcess(
        "emboss_vap",
        feature=emboss_feature,
        predecessors=[],
        successors=[],
        **_controllers(shop.t_shirt),
    )
    shop.pack_vap.predecessors = [(shop.print_vap, emboss_vap)]
    shop.state_model.processes[pr.ValueAddedProcess].append(emboss_vap)
    shop.state_model.features.append(emboss_feature)
    order = shop.order(shop.print_feature, emboss_feature, shop.pack_feature)
    agent, record = _released(shop, order)
    executed = _executed(shop, shop.print_vap, order)
    StockProvider(shop.state_model).activate()
    try:
        _complete_in_work_order(
            agent,
            record,
            record.vap_progress[shop.print_vap.identification][0],
            [executed.identification],
        )
    finally:
        StockProvider.deactivate()
    pack = record.vap_progress[shop.pack_vap.identification][0]
    assert pack.state == ValueAddedProcessState.ELIGIBLE


def test_release_destination_is_where_the_last_value_added_process_ends(
    shop, mini_factory
):
    shop.print_vap._transition_controller = pr.TransitionController(
        pm.TransitionModel([], [mini_factory.warehouse])
    )
    shop.pack_vap._transition_controller = pr.TransitionController(
        pm.TransitionModel([], [mini_factory.workstation])
    )
    order = shop.order(shop.print_feature, shop.pack_feature, shop.no_pack)
    destinations = WorkOrderResolver(shop.state_model).final_destination_ids(order)
    assert (destinations, len(order.features_requested)) == (
        [mini_factory.workstation.identification],
        3,
    )
