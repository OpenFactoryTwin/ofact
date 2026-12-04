"""
Scheduling tree for heuristics-based scheduling.

This file contains:
Nodes:
- SchedulingNode: Used to construct the tree
- HeuristicSchedulingNode: Extends SchedulingNode with heuristics

Tree:
- SchedulingTree: Represents the tree structure
- HeuristicSchedulingTree: Used for scheduling with heuristics

@author: somebody and nobody
"""

from __future__ import annotations

import json
import logging
from copy import copy
from datetime import datetime
from enum import Enum
from functools import reduce
from operator import concat
from random import choice
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ofact.twin.agent_control.behaviours.negotiation.objects import (
    ResourceCallForProposal,
)
from ofact.twin.agent_control.behaviours.planning.tree.preference import (
    ProcessExecutionPreference,
)
from ofact.twin.agent_control.behaviours.planning.tree.process_executions_components import (
    ProcessExecutionsComponent,
    ProcessExecutionsVariant,
    ProcessExecutionsPath,
)
from ofact.twin.agent_control.helpers.debug_str import get_debug_str
from ofact.twin.state_model.entities import (
    Resource,
    NonStationaryResource,
    StationaryResource,
    Part,
)
from ofact.twin.state_model.processes import ProcessExecution

if TYPE_CHECKING:
    from ofact.twin.agent_control.behaviours.planning.tree.preference import (
        EntityPreference,
    )
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.agent_control.planning_services.routing import RoutingService

logger = logging.getLogger("SchedulingTree")

tree_visualization = False


# ====================================================================================================

# DATACLASSES FOR CONNECTOR HANDLING

# ====================================================================================================


@dataclass
class ConnectorInfo:
    """Information about a connector node including path and position details."""

    component: Optional[Any] = None
    preference: Optional[Any] = None
    target_position: Optional[Any] = None
    path_length: float = 0.0


@dataclass
class DistanceInfo:
    """Information about distance between positions and whether bridging is needed."""

    position: Any
    target: Any
    needs_bridge: bool = True


@dataclass
class EntityDistances:
    """Collects distance information for entities with bridge requirements."""

    to_bridge: Dict[datetime, DistanceInfo] = field(default_factory=dict)
    not_to_bridge: Dict[datetime, DistanceInfo] = field(default_factory=dict)

    @property
    def has_needed(self) -> bool:
        """Returns True if any distances require bridging."""
        return bool(self.to_bridge)

    @property
    def has_not_needed(self) -> bool:
        """Returns True if any distances don't require bridging."""
        return bool(self.not_to_bridge)

    def add_distance(self, timestamp: datetime, info: DistanceInfo):
        """Add distance information based on bridge requirement."""
        if info.needs_bridge:
            self.to_bridge[timestamp] = info
        else:
            self.not_to_bridge[timestamp] = info


@dataclass
class ConnectorAnalysis:
    """Analysis result of whether a connector is needed."""

    possibly_not_needed: bool = False
    possibly_needed: bool = False
    distances_by_entity: Dict[Any, EntityDistances] = field(default_factory=dict)
    connector_preference: Optional[Any] = None

    def add_entity_distances(self, entity: Any, distances: EntityDistances):
        """Add distance information for an entity and update analysis flags."""
        self.distances_by_entity[entity] = distances
        if distances.has_needed:
            self.possibly_needed = True
        if distances.has_not_needed:
            self.possibly_not_needed = True


@dataclass
class ConnectorEvaluationResult:
    """Result of connector evaluation including scheduling decisions."""

    nodes_to_schedule: List[Any] = field(default_factory=list)
    connector_needed: bool = True
    possible_start_timestamps: List[datetime] = field(default_factory=list)
    failed: bool = False


@dataclass
class DistanceCheckParams:
    """Parameters for distance checking operations."""

    accepted_time_periods: Any
    resource_preference: Any
    needed_path_length: float


# ====================================================================================================

# UTILITY FUNCTIONS

# ====================================================================================================


def nan_value(possible_nan_value):
    """Check if the value is a NaN value."""
    if possible_nan_value == possible_nan_value:
        return False
    else:
        return True


def _check_connection_constraint_respected(frontier_node):
    """Check if the frontier node respects the constraint of the root node."""
    constraint_respected = True
    if frontier_node.root:
        connector_object_constraint = frontier_node.root.connector_object_constraint
    else:
        connector_object_constraint = None

    if connector_object_constraint is None:
        return constraint_respected

    process_executions_component = frontier_node.leave
    entity_used = process_executions_component.get_entity_used()

    if (
        not connector_object_constraint.entity_type.identification
        == entity_used.entity_type.identification
    ):
        return constraint_respected

    if connector_object_constraint.identification != entity_used.identification:
        constraint_respected = False
        return constraint_respected

    return constraint_respected


def _check_order_binding_constraint(
    process_executions_component, resource_order_binding
):
    """Check if the order_binding constraint is broken."""
    if not resource_order_binding:
        return True

    entity_used = process_executions_component.get_entity_used()
    if entity_used in resource_order_binding:
        parent = process_executions_component.process_executions_components_parent
        process_execution = parent.goal_item

        if resource_order_binding[entity_used] != process_execution.order:
            return False

    return True


def _consider_constraints(frontier_nodes, resource_order_binding):
    """Consider the connection constraint."""
    constraint_respected_lst = []
    for frontier_node in frontier_nodes:
        if frontier_node.type == SchedulingNode.Type.LEAVE:
            connection_constraint_respected = _check_connection_constraint_respected(
                frontier_node
            )
            constraint_respected = connection_constraint_respected

            if constraint_respected:
                order_binding_constraint_respected = _check_order_binding_constraint(
                    frontier_node.leave, resource_order_binding
                )
                constraint_respected = order_binding_constraint_respected
        else:
            constraint_respected = True

        if constraint_respected:
            constraint_respected_lst.append(frontier_node)

    return constraint_respected_lst


def _get_resource_utilization_combined(resource_ids_str, resources_utilization):
    """Returns the combined utilization value summed over all resource IDs."""
    resource_ids = json.loads(resource_ids_str)
    combined_utilization = sum(
        resources_utilization[resource_id] for resource_id in resource_ids
    )
    return combined_utilization


v_get_resource_utilization_combined = np.vectorize(_get_resource_utilization_combined)


# ====================================================================================================

# NODE CLASSES

# ====================================================================================================


class SchedulingNode:
    """Base node class for scheduling tree construction."""

    class Type(Enum):
        ROOT = "ROOT"
        AND = "AND"
        OR = "OR"
        LEAVE = "LEAVE"

    def __init__(
        self,
        identification=None,
        root=None,
        branches=None,
        leave=None,
        predecessors=None,
        successors=None,
        connector=None,
        type_=None,
        level=0,
    ):
        """
        Initialize a scheduling node.

        Args:
            identification: Unique identifier
            root: Parent node
            branches: Children nodes (for ROOT, AND, OR types)
            leave: Process executions component (for LEAVE type)
            predecessors: List of nodes that should execute before self
            successors: List of nodes that should execute after self
            type_: Node function type
            level: Depth level in tree
        """
        self.identification: None | int = identification
        self.type: None | SchedulingNode.Type = type_
        self.level: int = level

        # Vertical connections
        self.root: None | SchedulingNode = root
        self.branches = branches if branches is not None else []
        self.leave: ProcessExecutionsComponent = leave
        self.connector: SchedulingNode = connector

        # Horizontal connections
        self.predecessors = predecessors if predecessors is not None else []
        self.successors = successors if successors is not None else []

        self.connector_object_constraint = None
        self.time_slot = None
        self.process_execution_id = None
        self.new = False

    def add_level(self, level):
        """Set the depth level of this node."""
        self.level = level

    def add_process_execution_id(self, process_execution_id):
        """Assign a process execution ID to this node."""
        self.process_execution_id = process_execution_id

    def add_time_slot(self, start_time, end_time):
        """Add a time slot to a leave node."""
        if self.type != SchedulingNode.Type.LEAVE:
            raise Exception(
                f"A time slot can only be added to a node of the type 'LEAVE', "
                f"but the type of the node is '{self.type}'!"
            )
        self.time_slot = (start_time, end_time)

    def get_earliest_start_time(self):
        """Get the earliest start time from the node itself or its children."""
        if self.type == SchedulingNode.Type.LEAVE:
            if not self.time_slot:
                return None, np.nan
            else:
                return self, self.time_slot[0]

        if not self.time_slot:
            earliest_start_times = [
                branch.get_earliest_start_time()
                for branch in self.branches
                if not nan_value(branch.get_earliest_start_time()[1])
            ]

            if earliest_start_times:
                earliest_start_time = min(earliest_start_times, key=lambda t: t[1])
                return earliest_start_time

        return None, np.nan

    def get_latest_end_time(self):
        """Get the latest end time from the node itself or its children."""
        if self.type == SchedulingNode.Type.LEAVE:
            if not self.time_slot:
                return None, np.nan
            else:
                return self, self.time_slot[1]

        if not self.time_slot:
            latest_end_times = [
                branch.get_latest_end_time()
                for branch in self.branches
                if not nan_value(branch.get_latest_end_time()[1])
            ]
            if not latest_end_times:
                latest_end_times = [
                    sub_branch.get_latest_end_time()
                    for branch in self.branches
                    for sub_branch in branch.branches
                    if not nan_value(sub_branch.get_latest_end_time()[1])
                ]

            if latest_end_times:
                latest_end_time = max(latest_end_times, key=lambda t: t[1])
                return latest_end_time

        return None, np.nan

    def add_connector_object_constraint(self, connector_object_constraint):
        """Add a connector object constraint to restrict leave node choice."""
        if self.type == SchedulingNode.Type.LEAVE:
            return

        self.connector_object_constraint = connector_object_constraint

        for branch in self.branches:
            branch.add_connector_object_constraint(connector_object_constraint)

    def remove_connector_object_constraint(self):
        """Remove connector object constraint."""
        self.connector_object_constraint = None
        for branch in self.branches:
            branch.add_connector_object_constraint(None)

    def connect_nodes(self, parent_node, predecessors: None | list = None):
        """Connect a children node (self) with a parent node."""
        self.add_parent_node(parent_node)
        parent_node.add_children_node(self)

        if predecessors is not None:
            self.add_predecessors(predecessors)

    def add_predecessors(self, predecessors):
        """Add predecessors that should be executed before this node."""
        for predecessor in predecessors:
            if predecessor not in self.predecessors:
                self.predecessors.append(predecessor)
                predecessor.add_successor(self)

    def add_successor(self, successor):
        """Add a successor that should be executed after this node."""
        if successor not in self.successors:
            self.successors.append(successor)

    def add_children_node(self, children_node):
        """Add a children node to branches."""
        if self.type == SchedulingNode.Type.LEAVE:
            raise Exception("Cannot add children to LEAVE node")

        if children_node not in self.branches:
            self.branches.append(children_node)

    def remove_branches(self):
        """Remove all branches from the node."""
        self.branches = []

    def remove_branch(self, branch_to_remove):
        """Remove a specific branch from branches."""
        self.branches = [
            branch for branch in self.branches if branch != branch_to_remove
        ]

    def add_parent_node(self, parent_node):
        """Add a parent node to root."""
        if parent_node.type == SchedulingNode.Type.LEAVE:
            self.root = parent_node.root
        else:
            if self == parent_node:
                raise Exception("Cannot set self as parent")
            if self.root:
                if self.root != parent_node:
                    print(self.root.__dict__, "\n", parent_node.__dict__)
                    raise Exception("Different root node already exists")

            self.root = parent_node

    def get_sub_nodes(self):
        """Return a list of all sub nodes."""
        return self.branches

    def get_leaves(self):
        """Return a list of all leave nodes reachable from this node."""
        frontier_nodes = [self]
        leaves = []
        while frontier_nodes:
            new_frontier_nodes = []
            for frontier_node in frontier_nodes:
                if frontier_node.type == SchedulingNode.Type.LEAVE:
                    leaves.append(frontier_node)
                else:
                    new_frontier_nodes.extend(frontier_node.branches)

            frontier_nodes = new_frontier_nodes

        return leaves


class HeuristicsSchedulingNode(SchedulingNode):
    """Scheduling node with heuristic evaluation capabilities."""

    branch_eval_data_type = np.dtype(
        [
            ("resources_utilization", "float32"),
            ("resource_process_requests", "float32"),
            ("participating_resources", "<U256"),
            ("amount_predecessors", "float32"),
            ("first_accepted_time_stamp", "datetime64[ns]"),
            ("expected_process_time", "float32"),
            ("reachable_end_nodes", "float32"),
        ]
    )

    # Evaluation methods: parameter name, evaluation type, weighting factor
    eval_methods = [
        ("resources_utilization", "MIN", 4),
        ("resource_process_requests", "MIN", 1),
        ("participating_resources", "MAX", 1),
        ("amount_predecessors", "MIN", 13),
        ("first_accepted_time_stamp", "MIN", 6),
        ("expected_process_time", "-", 1),
        ("reachable_end_nodes", "MIN", 1),
    ]

    def __init__(
        self,
        identification=None,
        root=None,
        branches=None,
        leave=None,
        type_=None,
        branch_eval=None,
        issue_id=None,
        connector=None,
        level=0,
    ):
        super(HeuristicsSchedulingNode, self).__init__(
            identification=identification,
            type_=type_,
            level=level,
            root=root,
            branches=branches,
            leave=leave,
            connector=connector,
        )
        self.branch_eval = branch_eval
        self.issue_id = issue_id

    def add_branch_eval_higher_nodes(self):
        """Add heuristic value to higher level nodes."""
        self.branch_eval = np.array(
            [
                (
                    self._get_resources_utilization_mean(),
                    np.nan,
                    self._get_participating_resources_combined(),
                    self._get_amount_predecessors(),
                    self._get_first_accepted_time_stamp_first(),
                    self._get_expected_process_time_combined(),
                    self._get_reachable_end_nodes_combined(),
                )
            ],
            dtype=type(self).branch_eval_data_type,
        )

    def add_branch_eval_leave_node(
        self, resources_utilization, resources_number_components
    ):
        """Add heuristic value to leave nodes."""
        self.branch_eval = np.array(
            [
                (
                    self._get_resources_utilization(resources_utilization),
                    self._get_process_requests_resource(resources_number_components),
                    self._get_participating_resources(),
                    self._get_amount_predecessors_sub_nodes(),
                    self._get_first_accepted_time_stamp(),
                    self._get_expected_process_time(),
                    self._get_reachable_end_nodes(),
                )
            ],
            dtype=type(self).branch_eval_data_type,
        )

    # Heuristic evaluation methods
    def _get_amount_predecessors(self):
        """Get the amount of predecessors."""
        return len(self.predecessors)

    def _get_amount_predecessors_sub_nodes(self):
        """Get the amount of predecessors including sub nodes."""
        predecessors_sub_nodes = [
            sub_node.branch_eval["amount_predecessors"]
            for sub_node in self.get_sub_nodes()
        ]
        amount_predecessors = len(self.predecessors)

        if predecessors_sub_nodes:
            min_predecessors = min(
                [
                    sub_node.branch_eval["amount_predecessors"]
                    for sub_node in self.get_sub_nodes()
                ]
            )
            amount_predecessors += min_predecessors

        return amount_predecessors

    def _get_first_accepted_time_stamp(self):
        """Determine the first time for the node to start the process."""
        if self.type != SchedulingNode.Type.LEAVE:
            raise Exception("Only applicable to LEAVE nodes")

        min_datetime, max_datetime = _get_min_max_value_accepted_time_period(
            process_executions_component=self.leave
        )
        return min_datetime

    def _get_first_accepted_time_stamp_first(self):
        """Get the earliest first accepted timestamp from all sub nodes."""
        first_accepted_time_stamps = [
            sub_node.branch_eval["first_accepted_time_stamp"]
            for sub_node in self.get_sub_nodes()
        ]
        first_accepted_time_stamps_first = min(first_accepted_time_stamps)
        return first_accepted_time_stamps_first[0]

    def _get_expected_process_time(self):
        """Return the expected process time to schedule."""
        if self.type != SchedulingNode.Type.LEAVE:
            raise Exception("Only applicable to LEAVE nodes")

        expected_process_time = self.leave.get_process_execution_time()
        return expected_process_time

    def _get_expected_process_time_combined(self):
        """Combine the expected process times from sub nodes."""
        sub_nodes = self.get_sub_nodes()
        expected_process_times = [
            sub_node.branch_eval["expected_process_time"][0] for sub_node in sub_nodes
        ]
        expected_process_times_combined = sum(expected_process_times)
        return expected_process_times_combined

    def _get_resources_utilization(self, resources_utilization):
        """Determine the resource utilization for the resource used in the scheduling object."""
        if self.type != SchedulingNode.Type.LEAVE:
            raise Exception("Only applicable to LEAVE nodes")

        entity = self.leave.get_entity_used()
        if entity in resources_utilization:
            resource_utilization = resources_utilization[entity]
        else:
            resource_utilization = None

        return resource_utilization

    def _get_resources_utilization_mean(self):
        """Calculate the mean utilization from each resource in the process executions components."""
        resources_utilization_lst = [
            sub_node.branch_eval["resources_utilization"][0]
            for sub_node in self.get_sub_nodes()
        ]
        resources_utilization_mean = np.round(
            (sum(resources_utilization_lst) + 1e-12)
            / (len(resources_utilization_lst) + 1e-12),
            2,
        )
        return resources_utilization_mean

    def _get_participating_resources(self):
        """Determine the resources participating in the scheduling object."""
        if self.type != SchedulingNode.Type.LEAVE:
            raise Exception("Only applicable to LEAVE nodes")

        participating_entity = self.leave.goal_item

        if isinstance(participating_entity, Resource):
            participating_resources = json.dumps([participating_entity.identification])
        else:
            participating_resources = json.dumps([])

        return participating_resources

    def _get_participating_resources_combined(self):
        """Determine all resources participating in higher level nodes."""
        participating_resources = json.dumps(
            list(
                set(
                    [
                        participating_resource
                        for sub_node in self.get_sub_nodes()
                        for participating_resource in json.loads(
                            sub_node.branch_eval["participating_resources"][0]
                        )
                        if sub_node.branch_eval["participating_resources"][0]
                    ]
                )
            )
        )
        return participating_resources

    def _get_reachable_end_nodes(self):
        """Determine the number of nodes that are reachable from this node."""
        return 0

    def _get_reachable_end_nodes_combined(self):
        """Determine the number of reachable end nodes from sub nodes."""
        reachable_end_nodes = [
            sub_node.branch_eval["reachable_end_nodes"][0]
            if sub_node.branch_eval["reachable_end_nodes"][0] != 0
            else 1
            for sub_node in self.get_sub_nodes()
        ]
        reachable_end_nodes = sum(reachable_end_nodes)
        return reachable_end_nodes

    def _get_process_requests_resource(self, resources_number_components):
        """Determine in how many processes the participating resource is involved."""
        participating_entity = self.leave.goal_item
        number_processes_participated = resources_number_components[
            participating_entity
        ]
        return number_processes_participated

    def get_best_frontiers_branch(
        self, frontier_nodes, resources_utilization, resource_order_binding
    ):
        """Choose the best branch as next node to open in the tree."""
        if not frontier_nodes:
            return [], None

        frontier_nodes = _consider_constraints(frontier_nodes, resource_order_binding)

        if not frontier_nodes:
            return [], None

        elif len(frontier_nodes) == 1:
            best_branch = frontier_nodes[0]
            frontier_nodes = []
            return frontier_nodes, best_branch

        branches_branch_eval = {
            frontier_node: frontier_node._get_branch_eval()
            for frontier_node in frontier_nodes
        }

        branch_evaluations = {
            (i, key): value
            for i, (key, value) in enumerate(list(branches_branch_eval.items()))
        }
        branches_eval_concatenated = np.concatenate(
            (list(branch_evaluations.values())), axis=0
        )

        winner_branches_identifications_a = np.zeros(
            branches_eval_concatenated.shape[0]
        )
        for record_name, evaluation_method, weighting_factor in type(self).eval_methods:
            if record_name == "participating_resources":
                continue

            if record_name == "resources_utilization":
                participating_resources = branches_eval_concatenated[
                    "participating_resources"
                ]

                resources_utilization_updated = v_get_resource_utilization_combined(
                    participating_resources,
                    np.repeat(resources_utilization, participating_resources.shape[0]),
                )
                branches_eval_concatenated["resources_utilization"] = (
                    resources_utilization_updated
                )

            if evaluation_method == "-":
                continue

            winner_branches_identifications = get_winner_branches_identification(
                branches_eval_concatenated, evaluation_method, record_name
            )
            winner_branches_identifications_a[winner_branches_identifications] += (
                weighting_factor
            )

        max_indexes = np.argwhere(
            winner_branches_identifications_a
            == np.amax(winner_branches_identifications_a)
        ).flatten()
        max_ = choice(max_indexes)

        best_branches = [x[1] for x in list(branch_evaluations.keys()) if max_ == x[0]]

        if len(best_branches) != 1:
            raise Exception("Expected exactly one best branch")

        best_branch = best_branches[0]
        frontier_nodes.remove(best_branch)
        return frontier_nodes, best_branch

    def _get_branch_eval(self):
        """Return the pre-calculated branch evaluation."""
        return self.branch_eval

    def get_leave_nodes(
        self, accepted_process_executions_id, exception_nodes=None
    ) -> Tuple[List[List], List]:
        """
        Return the leave nodes reachable from this node except exception nodes.

        Returns a list of lists where one node from each nested list should be chosen.
        Only considers nodes two levels deeper than self.
        """
        if self.type != SchedulingNode.Type.AND:
            raise Exception("Only applicable to AND nodes")

        if exception_nodes is not None:
            sub_branches = [
                branch for branch in self.branches if branch not in exception_nodes
            ]
        else:
            sub_branches = self.branches

        leave_nodes = []
        interim_nodes = [self]

        for sub_branch in sub_branches:
            if sub_branch.type == SchedulingNode.Type.LEAVE:
                if (
                    sub_branch.leave.process_execution_id
                    != accepted_process_executions_id
                ):
                    continue
                leave_nodes.append([sub_branch])

            elif (
                sub_branch.type == SchedulingNode.Type.OR
                or sub_branch.type == SchedulingNode.Type.AND
            ):
                sub_sub_branches = []
                for sub_sub_branch in sub_branch.branches:
                    if sub_sub_branch.type != SchedulingNode.Type.LEAVE:
                        continue
                    if (
                        sub_sub_branch.leave.process_execution_id
                        != accepted_process_executions_id
                    ):
                        continue

                    if sub_branch.type == SchedulingNode.Type.OR:
                        sub_sub_branches.append(sub_sub_branch)
                    else:  # AND case
                        sub_sub_branches.append([sub_sub_branch])

                    interim_nodes.append(sub_branch)

                if sub_sub_branches:
                    leave_nodes.append(sub_sub_branches)

            else:
                raise NotImplementedError

        return leave_nodes, interim_nodes

    def reset_time_slot(self, resources_preferences):
        """Reset time slot for this node in resource preferences."""
        process_execution_id = self.process_execution_id
        if process_execution_id is None:
            return

        process_executions_component = self.leave
        entity = process_executions_component.get_entity_used()

        if entity in resources_preferences:
            resources_preferences[entity].unblock_time_slot(
                unblocker_name="CentralCoordinator",
                process_execution_id=process_execution_id,
            )


# ====================================================================================================

# TREE VISUALIZATION

# ====================================================================================================


class TreeVisualizer:
    """Utility class for tree visualization."""

    def __init__(self):
        self.node_id = 0
        self.nodes = {}

    def visualize_tree(self, root_node):
        """Create and plot a visualization of the tree."""
        graph_dict = {
            self._get_node_description(root_node): [
                self._get_node_description(branch) for branch in root_node.branches
            ]
        }
        frontier_nodes = root_node.branches
        while True:
            new_frontier_nodes = []
            for branch in frontier_nodes:
                new_frontier_nodes.extend(branch.branches)
                graph_dict.setdefault(
                    self._get_existing_node_description(branch), []
                ).extend(
                    [self._get_node_description(branch) for branch in branch.branches]
                )

            if not new_frontier_nodes:
                break
            frontier_nodes = copy(new_frontier_nodes)

    def _get_existing_node_description(self, node):
        """Get existing node description."""
        return self.nodes[node]

    def _get_node_description(self, node):
        """Create node description."""
        self.nodes[node] = (
            f"{self.node_id}: {node.identification}, {str(node.type).split('.')[-1]}"
        )
        self.node_id += 1
        return self.nodes[node]


# ====================================================================================================

# TREE UTILITY FUNCTIONS

# ====================================================================================================


def _determine_or_node_needed(frontier_node_batch):
    """Determine if an OR node is needed for alternatives."""
    or_node_needed = True
    if len(frontier_node_batch) <= 1:
        or_node_needed = False
    else:
        different_frontiers = set(
            [frontier.identification for frontier in frontier_node_batch]
        )
        if len(different_frontiers) > 1:
            or_node_needed = False

    return or_node_needed


def get_branch_id(process_executions_component_parent, node_type, leave=None):
    """Determine a specific branch ID for different node types."""
    if leave is not None and SchedulingNode.Type.OR == node_type:
        branch_id = (
            str(leave) + str(process_executions_component_parent.cfp_path),
            process_executions_component_parent.goal,
        )

    elif SchedulingNode.Type.OR == node_type:
        branch_id = (
            str(process_executions_component_parent.cfp_path),
            process_executions_component_parent.goal,
        )

    elif SchedulingNode.Type.AND == node_type:
        branch_id = str(process_executions_component_parent.cfp_path)

    else:
        raise Exception("Invalid node type")

    return branch_id


def _get_parent_node(
    process_executions_component_parent,
    frontier_node_batch,
    process_executions_components_nodes,
    node_class,
    node_type,
):
    """Determine the parent node of a frontier node batch."""
    branch_id = get_branch_id(process_executions_component_parent, node_type=node_type)
    if branch_id not in process_executions_components_nodes:
        if node_class == SchedulingNode:
            parent_node = node_class(
                identification=str(process_executions_component_parent.cfp_path),
                type_=node_type,
            )
        else:
            issue_id = process_executions_component_parent.issue_id
            parent_node = node_class(
                identification=str(process_executions_component_parent.cfp_path),
                type_=node_type,
                issue_id=issue_id,
            )
        process_executions_components_nodes[branch_id] = parent_node
        additional_parent_node_branches = []

    else:
        parent_node = process_executions_components_nodes[branch_id]
        parent_node_branches = parent_node.branches
        additional_parent_node_branches = list(
            set(parent_node_branches).difference(set(frontier_node_batch))
        )

    predecessors_frontier_nodes, additional_predecessors_frontier_nodes = (
        _get_predecessor_nodes(
            node_type,
            process_executions_component_parent,
            process_executions_components_nodes,
            frontier_node_batch,
            additional_parent_node_branches,
        )
    )

    if predecessors_frontier_nodes is None:
        for frontier_node in frontier_node_batch:
            frontier_node.connect_nodes(parent_node)
    else:
        for frontier_node in frontier_node_batch:
            if frontier_node in predecessors_frontier_nodes:
                predecessors = predecessors_frontier_nodes[frontier_node]
            else:
                predecessors = None
            frontier_node.connect_nodes(parent_node, predecessors)

    if additional_predecessors_frontier_nodes:
        for node, predecessors in additional_predecessors_frontier_nodes.items():
            node.add_predecessors(predecessors)

    return parent_node, process_executions_components_nodes


def _get_predecessor_nodes(
    node_type,
    process_executions_component_parent,
    process_executions_components_nodes,
    frontier_node_batch,
    additional_parent_node_branches,
):
    """Return predecessors for the frontier batch to strengthen the partial order."""
    if node_type == SchedulingNode.Type.OR:
        predecessors_frontier_nodes = None
        return predecessors_frontier_nodes, additional_parent_node_branches

    if isinstance(process_executions_component_parent, ProcessExecutionsPath):
        predecessors_frontier_nodes, additional_predecessors_frontier_nodes = (
            _get_predecessor_nodes_path(
                process_executions_component_parent,
                process_executions_components_nodes,
                frontier_node_batch,
                additional_parent_node_branches,
            )
        )

    elif isinstance(process_executions_component_parent, ProcessExecutionsVariant):
        predecessors_frontier_nodes, additional_predecessors_frontier_nodes = (
            _get_predecessor_nodes_variant(
                process_executions_component_parent,
                process_executions_components_nodes,
                frontier_node_batch,
                additional_parent_node_branches,
            )
        )

    else:
        raise Exception("Unknown component type")

    return predecessors_frontier_nodes, additional_predecessors_frontier_nodes


def _get_predecessor_nodes_path(
    process_executions_component_parent,
    process_executions_components_nodes,
    frontier_node_batch,
    additional_parent_node_branches,
):
    """Get predecessor nodes for path type components."""
    additional_predecessors_frontier_nodes = {}
    process_executions_components = (
        process_executions_component_parent.get_process_executions_components_lst()
    )
    process_executions_components_node_identifications = [
        str(process_executions_component.cfp_path)
        for process_executions_component in process_executions_components
    ]

    predecessors_frontier_nodes = {
        process_executions_components_nodes[node_identification]: [
            process_executions_components_nodes[
                process_executions_components_node_identifications[idx - 1]
            ]
        ]
        for idx, node_identification in enumerate(
            process_executions_components_node_identifications
        )
        if idx > 0
        if node_identification in process_executions_components_nodes
        if process_executions_components_nodes[node_identification]
        in frontier_node_batch
        and process_executions_components_node_identifications[idx - 1]
        in process_executions_components_nodes
    }

    if additional_parent_node_branches:
        additional_predecessors_frontier_nodes = {
            process_executions_components_nodes[node_identification]: [
                process_executions_components_nodes[
                    process_executions_components_node_identifications[idx - 1]
                ]
            ]
            for idx, node_identification in enumerate(
                process_executions_components_node_identifications
            )
            if idx > 0
            if node_identification in process_executions_components_nodes
            if process_executions_components_nodes[node_identification]
            in additional_parent_node_branches
            and process_executions_components_node_identifications[idx - 1]
            in process_executions_components_nodes
        }

    return predecessors_frontier_nodes, additional_predecessors_frontier_nodes


def _get_predecessor_nodes_variant(
    process_executions_component_parent,
    process_executions_components_nodes,
    frontier_node_batch,
    additional_parent_node_branches,
):
    """Get predecessor nodes for variant type components."""
    additional_predecessors_frontier_nodes = {}
    predecessor_process_executions_components, main_process_executions_components = (
        process_executions_component_parent.get_partial_order()
    )

    predecessor_cfp_component_match = [
        str(process_executions_component.cfp_path)
        for process_executions_component in predecessor_process_executions_components
    ]
    main_cfp_component_match = [
        str(process_executions_component.cfp_path)
        for process_executions_component in main_process_executions_components
    ]

    predecessor_nodes = [
        process_executions_components_nodes[cfp_path_str]
        for cfp_path_str in predecessor_cfp_component_match
        if cfp_path_str in process_executions_components_nodes
    ]

    if predecessor_nodes:
        predecessors_frontier_nodes = {
            frontier_node: predecessor_nodes
            for frontier_node in frontier_node_batch
            if frontier_node.identification in main_cfp_component_match
        }

        if additional_parent_node_branches:
            additional_predecessors_frontier_nodes = {
                frontier_node: predecessor_nodes
                for frontier_node in additional_parent_node_branches
                if frontier_node.identification in main_cfp_component_match
            }

    else:
        predecessors_frontier_nodes = {}

    return predecessors_frontier_nodes, additional_predecessors_frontier_nodes


def _set_levels(root_node):
    """Set the level for each node in the tree to determine the relation to the root node."""
    frontier_nodes = [root_node]
    level = 0
    while frontier_nodes:
        for frontier_node in frontier_nodes:
            frontier_node.add_level(level)
        frontier_nodes = [
            sub_node
            for frontier_node in frontier_nodes
            for sub_node in frontier_node.get_sub_nodes()
        ]
        level += 1


# ====================================================================================================

# SCHEDULING TREE CLASSES

# ====================================================================================================


class SchedulingTree:
    """Base scheduling tree for organizing process execution components."""

    def __init__(
        self,
        process_executions_components: list,
        resources_preferences: dict,
        digital_twin: StateModel,
        routing_service: RoutingService,
        start_time_stamp,
    ):
        """
        Initialize scheduling tree.

        Args:
            process_executions_components: Leaf nodes
            resources_preferences: Preference objects mapped to resources
            digital_twin: State model of the digital twin
            routing_service: Service for routing calculations
            start_time_stamp: Start time for scheduling
        """
        self.process_executions_components = process_executions_components
        resources_usable = list(
            set(
                process_executions_component.goal_item
                for process_executions_component in process_executions_components
                if isinstance(
                    process_executions_component.call_for_proposal,
                    ResourceCallForProposal,
                )
            )
        )
        self.resources_preferences = {
            resource: resources_preferences[resource] for resource in resources_usable
        }
        self.NodeClass = self._get_node_class()
        root_node, leaf_nodes = self._build_tree()
        self.root_node = root_node
        self.leave_nodes = leaf_nodes
        self.all_leave_nodes = [
            leave_node.connector for leave_node in leaf_nodes if leave_node.connector
        ] + self.leave_nodes

        self.routing_service = routing_service
        self.digital_twin = digital_twin
        self.start_time_time_stamp = start_time_stamp

        self.non_stationary_resources_positions = {
            resource: self._get_resource_position(
                resource=resource, start_time_stamp=start_time_stamp
            )
            for resource in list(resources_preferences.keys())
            if isinstance(resource, NonStationaryResource)
        }

    def _get_resource_position(self, resource, start_time_stamp):
        """Get the position changes mapped to timestamps for a resource."""
        position_changes = resource.get_positions(start_time_stamp)
        if not position_changes:
            if resource.situated_in:
                position_changes = resource.situated_in.get_positions(start_time_stamp)

        resource_position_changes = {
            time_stamp
            if time_stamp != 0
            else datetime.min: self._get_stationary_resource_from_position(position)
            for time_stamp, position in position_changes.items()
            if position is not None
        }

        if not resource_position_changes and resource.situated_in:
            resource_position_changes = {datetime.min: resource.situated_in}

        return resource_position_changes

    def _get_stationary_resource_from_position(self, position):
        """Get stationary resource at a specific position."""
        stationary_resources = self.digital_twin.get_stationary_resource_at_position(
            pos_tuple=position
        )
        if stationary_resources:
            return stationary_resources[0]
        stationary_resources = (
            self.digital_twin.get_stationary_resource_at_within_physical_body(
                pos_tuple=position
            )
        )
        return stationary_resources[0]

    def _get_node_class(self):
        """Determine the node class used to create the tree."""
        return SchedulingNode

    def _build_tree(self):
        """Build a tree based on the process executions components and their paths."""
        leaf_nodes, frontier_nodes, process_executions_components_nodes = (
            self._create_leaf_nodes()
        )
        first_row_nodes = self._create_branch_nodes(
            frontier_nodes, process_executions_components_nodes
        )
        root_node = self._create_root_nodes(first_row_nodes)
        _set_levels(root_node)

        if tree_visualization:
            tree_visualizer = TreeVisualizer()
            tree_visualizer.visualize_tree(root_node)

        return root_node, leaf_nodes

    def _create_leaf_nodes(self):
        """Create the leaf nodes and the first branch nodes above themselves."""
        leaf_nodes = {}
        connector_objects = []
        process_executions_components_leaf = {}

        for process_executions_component in self.process_executions_components:
            if (
                process_executions_component.type
                == ProcessExecutionsComponent.Type.CONNECTOR
            ):
                connector_objects.append(process_executions_component)
                continue

            if not process_executions_component.process_executions_components_parent:
                print(f"Warning: {process_executions_component.cfp_path}")
                continue

            if self.NodeClass == SchedulingNode:
                leave_node = self.NodeClass(
                    identification=str(process_executions_component.cfp_path),
                    leave=process_executions_component,
                    type_=SchedulingNode.Type.LEAVE,
                )
            else:
                issue_id = process_executions_component.issue_id
                leave_node = self.NodeClass(
                    identification=str(process_executions_component.cfp_path),
                    leave=process_executions_component,
                    type_=SchedulingNode.Type.LEAVE,
                    issue_id=issue_id,
                )

            process_executions_component_parent = (
                process_executions_component.process_executions_components_parent
            )
            goal_id = str(leave_node.leave.goal.identification) + str(
                process_executions_component.cfp_path
            )

            branch_id = get_branch_id(
                process_executions_component_parent,
                node_type=SchedulingNode.Type.OR,
                leave=goal_id,
            )
            leaf_nodes.setdefault(branch_id, []).append(
                (process_executions_component_parent, leave_node)
            )
            process_executions_components_leaf[process_executions_component] = (
                leave_node
            )

        # Connector nodes are needed for transport access
        for connector_component in connector_objects:
            if not connector_component.process_executions_components_parent:
                continue
            connector_node = self.NodeClass(
                identification=str(connector_component.cfp_path),
                leave=connector_component,
                type_=SchedulingNode.Type.LEAVE,
                issue_id=connector_component.issue_id,
            )

            standard_component = connector_component.process_executions_components_parent.process_executions_components_parent
            leave_node = process_executions_components_leaf[standard_component]
            leave_node.connector = connector_node

        frontier_nodes = {}
        process_executions_components_nodes = {}

        # Create the first branches from leave nodes up
        for (
            branch_id,
            process_executions_component_parent_leave_nodes_batch,
        ) in leaf_nodes.items():
            if len(process_executions_component_parent_leave_nodes_batch) <= 1:
                process_executions_component_parent, leave_node = (
                    process_executions_component_parent_leave_nodes_batch[0]
                )
                frontier_nodes.setdefault(
                    process_executions_component_parent, []
                ).append(leave_node)
                continue

            alternatives = set(
                str(leave_node.leave.cfp_path)
                for _, leave_node in process_executions_component_parent_leave_nodes_batch
            )
            if len(alternatives) > 1:
                continue

            for (
                process_executions_component_parent,
                leave_node,
            ) in process_executions_component_parent_leave_nodes_batch:
                if branch_id not in process_executions_components_nodes:
                    if self.NodeClass == SchedulingNode:
                        parent_node = self.NodeClass(
                            identification=str(
                                process_executions_component_parent.cfp_path
                            ),
                            type_=SchedulingNode.Type.OR,
                        )
                    else:
                        issue_id = process_executions_component_parent.issue_id
                        parent_node = self.NodeClass(
                            identification=str(
                                process_executions_component_parent.cfp_path
                            ),
                            type_=SchedulingNode.Type.OR,
                            issue_id=issue_id,
                        )

                    process_executions_components_nodes[branch_id] = parent_node

                else:
                    parent_node = process_executions_components_nodes[branch_id]

                leave_node.connect_nodes(parent_node)

                if process_executions_component_parent not in frontier_nodes:
                    frontier_nodes[process_executions_component_parent] = [parent_node]
                else:
                    if (
                        parent_node
                        not in frontier_nodes[process_executions_component_parent]
                    ):
                        frontier_nodes[process_executions_component_parent].append(
                            parent_node
                        )

        if list(leaf_nodes.values()):
            leaf_nodes_exclusive = list(
                list(zip(*reduce(concat, list(leaf_nodes.values()))))[1]
            )
        else:
            leaf_nodes_exclusive = []

        return leaf_nodes_exclusive, frontier_nodes, process_executions_components_nodes

    def _create_branch_nodes(self, frontier_nodes, process_executions_components_nodes):
        """Create the branch nodes between the root nodes and the lowest level nodes."""
        first_row_nodes = []
        new_frontier_nodes = {}

        while frontier_nodes:
            component_match = {}
            for (
                process_executions_component_parent,
                frontier_node_batch,
            ) in frontier_nodes.items():
                frontier_node_batch = list(set(frontier_node_batch))
                parent_node, process_executions_components_nodes = _get_parent_node(
                    process_executions_component_parent,
                    frontier_node_batch,
                    process_executions_components_nodes,
                    self.NodeClass,
                    node_type=SchedulingNode.Type.AND,
                )
                component_match[process_executions_component_parent] = parent_node
                if process_executions_component_parent not in new_frontier_nodes:
                    old_parent = process_executions_component_parent
                    process_executions_component_parent = process_executions_component_parent.process_executions_components_parent

                    if process_executions_component_parent is None:
                        first_row_nodes.append(parent_node)
                        continue

                    new_frontier_nodes.setdefault(
                        process_executions_component_parent, []
                    ).append(parent_node)

            frontier_nodes = new_frontier_nodes.copy()
            new_frontier_nodes = {}

            for (
                process_executions_component_parent,
                frontier_node_batch,
            ) in frontier_nodes.items():
                frontier_node_batch = list(set(frontier_node_batch))
                or_node_needed = _determine_or_node_needed(frontier_node_batch)
                if or_node_needed:
                    parent_node, process_executions_components_nodes = _get_parent_node(
                        process_executions_component_parent,
                        frontier_node_batch,
                        process_executions_components_nodes,
                        self.NodeClass,
                        node_type=SchedulingNode.Type.OR,
                    )
                    if process_executions_component_parent not in new_frontier_nodes:
                        new_frontier_nodes.setdefault(
                            process_executions_component_parent, []
                        ).append(parent_node)
                else:
                    new_frontier_nodes.setdefault(
                        process_executions_component_parent, []
                    ).extend(frontier_node_batch)

            frontier_nodes = new_frontier_nodes.copy()
            new_frontier_nodes = {}

        return first_row_nodes

    def _create_root_nodes(self, first_row_nodes):
        """Create the first order nodes of the tree including the root node."""
        first_row_group_nodes = {}
        for first_row_node in list(set(first_row_nodes)):
            first_row_group_nodes.setdefault(first_row_node.identification, []).append(
                first_row_node
            )

        root_node = self.NodeClass(identification=-1, type_=SchedulingNode.Type.ROOT)

        for group_id, first_row_nodes_group in first_row_group_nodes.items():
            for first_row_node in first_row_nodes_group:
                if first_row_node.root:
                    print(
                        "Problem?:",
                        first_row_node.__dict__,
                        "\n",
                        first_row_node.root.__dict__,
                    )
                    continue
                first_row_node.connect_nodes(root_node)

        return root_node


def _get_min_max_value_accepted_time_period(process_executions_component):
    """Get the minimum and maximum value from a numpy array of accepted time periods."""
    accepted_time_period = process_executions_component.get_accepted_time_periods()

    if accepted_time_period.any():
        return accepted_time_period[0][0], accepted_time_period[-1][1]
    else:
        return np.datetime64("NaT"), np.datetime64("NaT")


v_get_min_max_value_accepted_time_period = np.vectorize(
    _get_min_max_value_accepted_time_period
)


def _determine_start_end(process_executions_components):
    """Determine the smallest start time and the highest end time."""
    min_datetime_a, max_datetime_a = v_get_min_max_value_accepted_time_period(
        process_executions_components
    )

    start_time = min_datetime_a[~np.isnan(min_datetime_a)].min()
    end_time = max_datetime_a[~np.isnan(max_datetime_a)].max()

    return start_time, end_time


def _calculate_resource_utilization(resource, start_time, end_time):
    """Calculate the current utilization for each resource in the accepted time period."""
    resource_utilization = resource.get_utilization(
        start_time=start_time, end_time=end_time
    )
    return resource_utilization


def get_winner_branches_identification(
    branches_eval_concatenated, evaluation_method, record_name
):
    """Determine the branches with the best branch evaluation for the record name."""
    values = branches_eval_concatenated[:][record_name]
    if isinstance(values[0], str):

        def len_json(value):
            return len(json.loads(value))

        len_json_v = np.vectorize(len_json)
        values = len_json_v(values)

    if evaluation_method == "MIN":
        values_evaluated = values.min()
    elif evaluation_method == "MAX":
        values_evaluated = values.max()
    else:
        raise NotImplementedError

    winner_branch_identification = np.where(values == values_evaluated)
    return winner_branch_identification


def _get_entities_to_schedule(process_executions_components):
    """Return the entities to schedule."""
    entities_to_schedule = []
    for process_executions_component in process_executions_components:
        entity_to_schedule = process_executions_component.get_entity_used()
        if not isinstance(entity_to_schedule, Resource):
            continue
        entities_to_schedule.append(entity_to_schedule)

    return entities_to_schedule


def _get_resource_preference(resources_preferences, entities_to_schedule):
    """Return the preference objects of the resources."""
    resources_preferences = [
        resources_preferences[entity_to_schedule]
        for entity_to_schedule in entities_to_schedule
    ]
    return resources_preferences


def _get_other_leave_nodes(frontier_node):
    """
    Get other leave nodes for multi-resource planning.

    Because of multi-resource planning, other resources should be planned at the same time
    if they participate.
    """
    root_node = frontier_node.root
    higher_root_node = None
    if root_node is None:
        other_leave_nodes = []
        root_node_chosen = frontier_node
        interim_nodes = []
        return other_leave_nodes, root_node_chosen, interim_nodes

    if root_node.type == SchedulingNode.Type.OR:
        higher_root_node = root_node.root
        if higher_root_node.type == SchedulingNode.Type.OR:
            higher_root_node = None

    process_executions_component = frontier_node.leave
    if frontier_node.leave is None:
        raise NotImplementedError("Assuming that the exception nodes are leave nodes")
    accepted_process_executions_id = process_executions_component.process_execution_id

    if higher_root_node is not None:
        other_leave_nodes, interim_nodes = higher_root_node.get_leave_nodes(
            exception_nodes=[root_node],
            accepted_process_executions_id=accepted_process_executions_id,
        )
        root_node_chosen = higher_root_node

    elif root_node is not None:
        other_leave_nodes, interim_nodes = root_node.get_leave_nodes(
            exception_nodes=[frontier_node],
            accepted_process_executions_id=accepted_process_executions_id,
        )
        root_node_chosen = root_node

    else:
        other_leave_nodes = []
        interim_nodes = []
        root_node_chosen = None

    interim_nodes = list(set(interim_nodes))
    return other_leave_nodes, root_node_chosen, interim_nodes


def _get_process_executions_component_from_node(node, process_executions_components):
    """Return the process executions component for the node searched through the leave node leave."""
    process_executions_components_parents = [
        process_executions_component.process_executions_components_parent
        for process_executions_component in process_executions_components
    ]

    common_process_executions_components = list(
        set(process_executions_components_parents)
    )
    if len(common_process_executions_components) != 1:
        pass  # Maybe a problem

    if node.leave is not None:
        pass  # The case for the connector node

    frontier_component_parent = common_process_executions_components[0]

    if process_executions_components[0].cfp_path == frontier_component_parent.cfp_path:
        return frontier_component_parent  # For transport access (intern created in resource request)

    while True:
        if str(frontier_component_parent.cfp_path) == node.identification:
            process_executions_component = frontier_component_parent
            return process_executions_component

        frontier_component_parent = (
            frontier_component_parent.process_executions_components_parent
        )


def _get_nearest_frontier_nodes(last_frontier_node, visited):
    """Get the nearest point in the tree."""
    scheduling_finished = False
    visited = list(set(visited))

    while True:
        frontier_root = last_frontier_node.root
        if frontier_root is None:
            scheduling_finished = not bool(
                list(set(last_frontier_node.branches).difference(set(visited)))
            )
            if scheduling_finished:
                not_visited_nodes = []
                return scheduling_finished, not_visited_nodes
            raise Exception("Unexpected tree structure")

        not_visited_nodes = list(set(frontier_root.branches).difference(set(visited)))
        if not_visited_nodes:
            return scheduling_finished, not_visited_nodes

        last_frontier_node = frontier_root
        visited.append(frontier_root)


def _remove_nodes_scheduled_from_frontier_nodes(
    frontier_nodes, nodes_scheduled, additionally_visited, visited, scheduled
):
    """Remove nodes visited from the frontier nodes."""
    new_nodes_visited = nodes_scheduled + additionally_visited

    visited.extend(new_nodes_visited)
    scheduled.extend(
        [node for node in nodes_scheduled if node.type == SchedulingNode.Type.LEAVE]
    )

    root_nodes_scheduled = []
    for node_visited in new_nodes_visited:
        frontier_nodes, visited, root_nodes_scheduled = _check_root_scheduled(
            node_visited,
            visited,
            new_nodes_visited,
            frontier_nodes,
            root_nodes_scheduled,
        )

        if node_visited in frontier_nodes:
            frontier_nodes.remove(node_visited)

    while root_nodes_scheduled:
        new_root_nodes_scheduled = []
        for node_scheduled in list(set(root_nodes_scheduled)):
            frontier_nodes, visited, new_root_nodes_scheduled = _check_root_scheduled(
                node_scheduled,
                visited,
                root_nodes_scheduled,
                frontier_nodes,
                new_root_nodes_scheduled,
            )

        root_nodes_scheduled = new_root_nodes_scheduled

    return frontier_nodes, visited, scheduled


def _check_root_scheduled(
    node_visited, visited, new_nodes_visited, frontier_nodes, root_nodes_scheduled
):
    """Check if all sub nodes necessary are already visited and mark them as visited."""
    root = _determine_node_completely_scheduled(node_visited.root, visited)
    if root is not None:
        root_nodes_scheduled.append(root)
        if root in frontier_nodes and root not in new_nodes_visited:
            frontier_nodes.remove(root)
        if root in visited:
            visited.append(root)

    return frontier_nodes, visited, root_nodes_scheduled


def _determine_node_completely_scheduled(node_visited, visited):
    """Determine if the node is completely scheduled because all necessary sub nodes are scheduled."""
    if node_visited is None:
        return None

    if node_visited.type == SchedulingNode.Type.OR:
        return node_visited

    elif node_visited.type == SchedulingNode.Type.AND:
        if set(node_visited.branches).issubset(set(visited)):
            return node_visited
        else:
            # Assumption: the connector nodes are scheduled first
            not_chosen_nodes = set(node_visited.branches).difference(set(visited))
            if not not_chosen_nodes:
                return node_visited

    return None


def _check_path_ids_constraint(frontier_node, frontier_node_path_ids):
    """Check if the frontier node is compatible with the path IDs (of the same path)."""
    if frontier_node.branches:
        return True
    if frontier_node.leave.path_ids.intersection(frontier_node_path_ids):
        return True
    else:
        return False


# ====================================================================================================

# HEURISTICS SCHEDULING TREE - REFACTORED WITH CONNECTOR HANDLING

# ====================================================================================================


class HeuristicsSchedulingTree(SchedulingTree):
    """
    Heuristics-based scheduling tree with improved connector handling.

    Major improvements:
    - Dataclass-based connector information management
    - Simplified methods with clear responsibilities
    - Better error handling with early returns
    - Improved code readability

    """

    alternative_selection_param = [
        "resource_process_requests"
        for idx, (eval_param, param_data_type) in enumerate(
            HeuristicsSchedulingNode.branch_eval_data_type.descr
        )
        if eval_param == "resource_process_requests"
    ]

    def __init__(
        self,
        process_executions_components,
        resources_preferences,
        routing_service,
        digital_twin,
        start_time_stamp,
    ):
        super(HeuristicsSchedulingTree, self).__init__(
            process_executions_components=process_executions_components,
            resources_preferences=resources_preferences,
            routing_service=routing_service,
            digital_twin=digital_twin,
            start_time_stamp=start_time_stamp,
        )

        if process_executions_components:
            start_time, end_time = _determine_start_end(process_executions_components)
        else:
            start_time, end_time = None, None

        self.start_time = start_time
        self.end_time = end_time
        self.resources_utilization = None

        self.completely_scheduled = []

        self._resource_order_binding = {}  # Used for long time reservations
        self._resource_order_binding_batch = {}

        self._determine_heuristic_values()

    def _get_node_class(self):
        """Return heuristics scheduling node as node class."""
        return HeuristicsSchedulingNode

    def _determine_heuristic_values(self):
        """Distribute heuristic values in the tree for each node."""
        nodes_visited, leave_node_groups = (
            self._determine_heuristic_values_leave_nodes()
        )
        self._determine_heuristic_values_higher_nodes(leave_node_groups, nodes_visited)

    def _determine_heuristic_values_leave_nodes(self):
        """Determine heuristic values and enrich the nodes."""
        resources_process_executions_components = {}
        for process_executions_component in self.process_executions_components:
            process_executions_component: ProcessExecutionsComponent
            resources_process_executions_components.setdefault(
                process_executions_component.goal_item, []
            ).append(process_executions_component)
        resources_utilization = {
            entity: _calculate_resource_utilization(
                entity, self.start_time, self.end_time
            )
            for entity in list(resources_process_executions_components.keys())
            if isinstance(entity, Resource)
        }
        resources_number_components = {
            resource: len(components)
            for resource, components in resources_process_executions_components.items()
        }

        leave_node_groups = []
        for leave_node in self.leave_nodes:
            leave_node: HeuristicsSchedulingNode
            leave_node.add_branch_eval_leave_node(
                resources_utilization, resources_number_components
            )

            if leave_node.root:
                leave_node_group = leave_node.root
                if leave_node_group not in leave_node_groups:
                    leave_node_groups.append(leave_node_group)

        nodes_visited = copy(self.leave_nodes)

        return nodes_visited, leave_node_groups

    def _determine_heuristic_values_higher_nodes(
        self, leave_node_groups, nodes_visited
    ):
        """Determine the heuristic values for the higher nodes."""
        if leave_node_groups:
            root_node_reached = False
        else:
            root_node_reached = True

        branch_nodes = leave_node_groups

        while not root_node_reached:
            new_branch_nodes = []

            for branch_node in branch_nodes:
                sub_nodes = branch_node.get_sub_nodes()
                all_sub_nodes_visited = set(sub_nodes).issubset(nodes_visited)

                if all_sub_nodes_visited:
                    branch_node.add_branch_eval_higher_nodes()
                    nodes_visited.append(branch_node)
                    if branch_node.root:
                        new_branch_nodes.append(branch_node.root)
                else:
                    if branch_node.root:
                        if branch_node not in new_branch_nodes:
                            new_branch_nodes.append(branch_node)

            if not branch_nodes:
                if self.root_node not in nodes_visited:
                    raise Exception("Root node not visited")
                break

            branch_nodes = copy(new_branch_nodes)

    def _calculate_resource_utilization(self, resources_references):
        """Calculate the current utilization for each resource."""
        resources_utilization = {
            resource.identification: preference.get_utilization(
                self.start_time, self.end_time
            )
            for resource, preference in resources_references.items()
        }
        self.resources_utilization = resources_utilization

    def get_possible_schedule(self):
        """Get a possible schedule for the tree."""
        scheduling_finished = False
        visited = []
        scheduled = []

        frontier_node = self.root_node
        last_frontier_node = None
        frontier_nodes = self.root_node.branches
        resources_preferences = {
            resource: resource_preference.get_copy()
            for resource, resource_preference in self.resources_preferences.items()
        }

        self._calculate_resource_utilization(resources_preferences)

        iteration = 0
        while not scheduling_finished:
            iteration += 1

            if last_frontier_node is not None:
                scheduling_finished, current_frontier_nodes = (
                    _get_nearest_frontier_nodes(
                        last_frontier_node=last_frontier_node, visited=visited
                    )
                )

                last_frontier_node = None

                if scheduling_finished:
                    break

            else:
                current_frontier_nodes = frontier_nodes

            frontier_nodes, frontier_node = self.get_best_frontiers(
                frontier_node, current_frontier_nodes
            )

            if not frontier_node:
                frontier_nodes = [
                    branch
                    for branch in self.root_node.branches
                    if branch not in visited
                ]
                if not frontier_nodes:
                    break
                frontier_node = frontier_nodes[0]
                continue

            if (
                frontier_node.type == SchedulingNode.Type.AND
                or frontier_node.type == SchedulingNode.Type.OR
            ):
                frontier_nodes.extend(frontier_node.branches)

            elif frontier_node.type == SchedulingNode.Type.LEAVE:
                self._calculate_resource_utilization(resources_preferences)
                (
                    frontier_nodes,
                    last_frontier_node,
                    resources_preferences,
                    visited,
                    scheduled,
                ) = self._schedule_leave_nodes(
                    frontier_nodes,
                    frontier_node,
                    resources_preferences,
                    visited,
                    scheduled,
                )

        process_executions_components = self.get_process_executions_components(
            scheduled, resources_preferences
        )

        return process_executions_components

    def get_best_frontiers(self, frontier_node, alternative_nodes):
        """Get the best frontier nodes based on heuristics."""
        frontier_nodes, frontier_node = frontier_node.get_best_frontiers_branch(
            alternative_nodes,
            self.resources_utilization,
            self._resource_order_binding_batch,
        )
        return frontier_nodes, frontier_node

    def _schedule_leave_nodes(
        self, frontier_nodes, frontier_node, resources_preferences, visited, scheduled
    ):
        """
        Schedule the leave nodes.

        If neighbors (predecessors and successors) are found they are scheduled first
        before other nodes are considered.
        """
        first = True
        predecessor_nodes = []
        successor_nodes = []
        batch_scheduled_interconnected = []
        batch_visited_interconnected = []
        first_frontier_node = frontier_node
        not_possible_first_frontier_nodes = []
        non_stationary_resource_positions_batch = (
            self.non_stationary_resources_positions.copy()
        )
        self._resource_order_binding_batch = self._resource_order_binding.copy()

        while successor_nodes or first:
            if first:
                (
                    successful,
                    scheduled_batch,
                    visited_batch,
                    predecessor_nodes,
                    successor_nodes,
                ) = self._schedule_leave_node(
                    frontier_node,
                    resources_preferences,
                    visited,
                    non_stationary_resource_positions_batch,
                    first_process_sub_issue=True,
                )

            else:
                (
                    successful,
                    frontier_node,
                    scheduled_batch,
                    visited_batch,
                    predecessor_nodes,
                    successor_nodes,
                ) = self._schedule_predecessor_successor_nodes(
                    frontier_node,
                    resources_preferences,
                    visited,
                    batch_scheduled_interconnected,
                    predecessor_nodes,
                    successor_nodes,
                    non_stationary_resource_positions_batch,
                    scheduled_batch,
                )
            batch_scheduled_interconnected += scheduled_batch
            batch_visited_interconnected += visited_batch

            if successful is False:
                print(get_debug_str("Coordinator", "") + " Choose alternative nodes")
                not_possible_first_frontier_nodes.append(first_frontier_node)

                if batch_scheduled_interconnected:
                    first_frontier_node = batch_scheduled_interconnected[0]
                alternative_nodes = self._get_alternative_node(first_frontier_node)
                (
                    batch_scheduled_interconnected,
                    batch_visited_interconnected,
                    scheduled,
                    visited,
                ) = self._reset_batch_interconnected(
                    batch_scheduled_interconnected,
                    batch_visited_interconnected,
                    scheduled,
                    visited,
                    resources_preferences,
                )

                if not alternative_nodes:
                    scheduling_failed, frontier_node, scheduled = (
                        self._set_branch_not_possible_to_schedule(
                            scheduled, frontier_node, resources_preferences
                        )
                    )

                    if scheduling_failed:
                        print("Scheduling failed:", frontier_node)
                        frontier_nodes = [self.root_node]
                        return (
                            frontier_nodes,
                            frontier_node,
                            resources_preferences,
                            visited,
                            scheduled,
                        )

                old_frontier_node = frontier_node
                while True:
                    frontier_nodes, frontier_node = self.get_best_frontiers(
                        frontier_node, alternative_nodes
                    )
                    if frontier_node is None:
                        scheduling_failed, frontier_node, scheduled = (
                            self._set_branch_not_possible_to_schedule(
                                scheduled, old_frontier_node, resources_preferences
                            )
                        )
                        frontier_nodes = [self.root_node]
                        return (
                            frontier_nodes,
                            frontier_node,
                            resources_preferences,
                            visited,
                            scheduled,
                        )

                    if frontier_node.type == SchedulingNode.Type.LEAVE:
                        first_frontier_node = frontier_node
                        break
                    alternative_nodes = frontier_nodes

                first = True

            elif first:
                first = False

            frontier_nodes, visited, scheduled = (
                _remove_nodes_scheduled_from_frontier_nodes(
                    frontier_nodes,
                    batch_scheduled_interconnected,
                    batch_visited_interconnected,
                    visited,
                    scheduled,
                )
            )

        self.non_stationary_resources_positions = (
            non_stationary_resource_positions_batch
        )
        self._resource_order_binding = self._resource_order_binding_batch

        # Choose the highest node completely scheduled
        node_scheduled = frontier_node
        old_node_scheduled = node_scheduled

        while node_scheduled is not None:
            old_node_scheduled = node_scheduled
            node_scheduled = _determine_node_completely_scheduled(
                node_scheduled.root, visited
            )

        if old_node_scheduled not in visited and old_node_scheduled is not None:
            frontier_nodes, visited, scheduled = (
                _remove_nodes_scheduled_from_frontier_nodes(
                    frontier_nodes, [old_node_scheduled], [], visited, scheduled
                )
            )

        new_scheduled = []
        scheduled_copy = copy(
            list(set(scheduled).difference(set(self.completely_scheduled)))
        )

        while True:
            for node in scheduled_copy:
                if node.root is not None:
                    if node.root.type == node.root.type.ROOT:
                        if node not in node.root.branches:
                            print(
                                get_debug_str("Scheduling", "")
                                + "Case Root node reachable"
                            )
                            continue
                        node.root.branches.remove(node)
                        frontier_nodes = node.root.branches
                        old_node_scheduled = None
                        self.completely_scheduled.extend(scheduled_copy + new_scheduled)
                        break
                else:
                    continue

                if node.root not in scheduled_copy:
                    if node.root.type == node.root.type.AND:
                        if len(
                            set(node.root.branches).intersection(set(scheduled_copy))
                        ) == len(node.root.branches):
                            new_scheduled.append(node.root)
                    elif node.root.type == node.root.type.OR:
                        if set(node.root.branches).intersection(set(scheduled_copy)):
                            new_scheduled.append(node.root)
            scheduled_copy.extend(new_scheduled)
            if not new_scheduled:
                break
            new_scheduled = []

        return (
            frontier_nodes,
            old_node_scheduled,
            resources_preferences,
            visited,
            scheduled,
        )

    def _schedule_predecessor_successor_nodes(
        self,
        frontier_node,
        resources_preferences,
        visited,
        batch_scheduled_interconnected,
        predecessor_nodes,
        successor_nodes,
        non_stationary_resource_positions_batch,
        scheduled_batch_before,
    ):
        """Schedule the predecessor/successor nodes for a node visited."""
        new_predecessor_nodes = []
        new_successor_nodes = []
        scheduled_batch = []
        additionally_visited = []
        frontier_node_path_ids = frontier_node.leave.path_ids
        frontier_node = None

        if predecessor_nodes and not successor_nodes:
            return (
                False,
                frontier_node,
                scheduled_batch,
                additionally_visited,
                new_predecessor_nodes,
                new_successor_nodes,
            )

        while successor_nodes:
            type_ = "successor"
            frontier_node = successor_nodes.pop()

            if frontier_node in batch_scheduled_interconnected:
                continue

            neighbour_node = frontier_node
            frontier_node = self._get_neighbour_node(
                neighbour_node, frontier_node_path_ids, type_
            )
            if frontier_node is not None:
                break

            additionally_visited.append(neighbour_node)
            if frontier_node is not None:
                scheduled_batch.append(frontier_node)

        if frontier_node is None:
            return (
                True,
                frontier_node,
                scheduled_batch,
                additionally_visited,
                new_predecessor_nodes,
                new_successor_nodes,
            )

        if type_ == "successor":
            predecessor_nodes = sorted(
                scheduled_batch_before, key=lambda x: x.time_slot[1]
            )[-1]

        node_to_schedule = frontier_node

        (
            successful,
            scheduled_batch,
            additionally_visited,
            predecessor_nodes_batch,
            successor_nodes_batch,
        ) = self._schedule_leave_node(
            node_to_schedule,
            resources_preferences,
            visited,
            non_stationary_resource_positions_batch,
            predecessor_nodes=predecessor_nodes,
        )

        if not successful:
            return (
                successful,
                node_to_schedule,
                scheduled_batch,
                additionally_visited,
                new_predecessor_nodes,
                new_successor_nodes,
            )

        possible_predecessors = list(
            set(predecessor_nodes_batch).difference(set(visited))
        )
        if possible_predecessors:
            new_predecessor_nodes.extend(possible_predecessors)
        possible_successors = list(set(successor_nodes_batch).difference(set(visited)))
        if possible_successors:
            new_successor_nodes.extend(possible_successors)

        return (
            successful,
            node_to_schedule,
            scheduled_batch,
            additionally_visited,
            new_predecessor_nodes,
            new_successor_nodes,
        )

    def _get_neighbour_node(self, neighbour_node, frontier_node_path_ids, type_):
        """Determine the predecessor node/successor node."""
        if neighbour_node.type == SchedulingNode.Type.LEAVE:
            constraint_respected = _check_connection_constraint_respected(
                neighbour_node
            )
            if not constraint_respected:
                return None
            return neighbour_node

        frontier_nodes = [neighbour_node]
        while True:
            if type_ == "predecessor":
                frontier_nodes_neighbours = [
                    frontier_node
                    for frontier_node in frontier_nodes
                    if not frontier_node.successors
                ]
            elif type_ == "successor":
                frontier_nodes_neighbours = [
                    frontier_node
                    for frontier_node in frontier_nodes
                    if not frontier_node.predecessors
                ]
            else:
                raise Exception("Invalid neighbor type")

            if frontier_nodes_neighbours:
                frontier_nodes = frontier_nodes_neighbours

            frontier_nodes = [
                frontier_node
                for frontier_node in frontier_nodes
                if _check_path_ids_constraint(frontier_node, frontier_node_path_ids)
            ]

            frontier_nodes, frontier_node = self.get_best_frontiers(
                neighbour_node, frontier_nodes
            )
            if frontier_node is None:
                return None
            elif frontier_node.type == SchedulingNode.Type.LEAVE:
                break

            frontier_nodes.extend(frontier_node.branches)
        neighbour_node = frontier_node

        return neighbour_node

    def _get_alternative_node(self, first_frontier_node):
        """Determine an alternative to the frontier node."""
        all_alternatives = self._get_or_branch(node=first_frontier_node)

        if all_alternatives is None:
            return []

        if first_frontier_node not in all_alternatives:
            raise Exception(
                "Further code needed - must delete whole sub-tree for scheduled frontier node"
            )

        if first_frontier_node in all_alternatives:
            all_alternatives.remove(first_frontier_node)
        possible_alternatives = all_alternatives

        return possible_alternatives

    def _get_or_branch(self, node):
        """Get the next highest OR branch."""
        while True:
            root = node.root
            if root is None:
                return None
            elif root.type == SchedulingNode.Type.OR:
                return root.branches
            node = root

    def _reset_batch_interconnected(
        self,
        batch_scheduled_interconnected,
        batch_visited_interconnected,
        scheduled,
        visited,
        resources_preferences,
    ):
        """Reset the scheduled batch because it was not possible."""
        scheduled = list(set(scheduled).difference(set(batch_scheduled_interconnected)))
        visited = list(set(visited).difference(set(batch_visited_interconnected)))

        for scheduled_node in batch_scheduled_interconnected:
            scheduled_node.reset_time_slot(resources_preferences)
            self._reset_connector_object(batch_scheduled_interconnected)

        batch_scheduled_interconnected = []
        batch_visited_interconnected = []
        return (
            batch_scheduled_interconnected,
            batch_visited_interconnected,
            scheduled,
            visited,
        )

    def _schedule_leave_node(
        self,
        frontier_node,
        resources_preferences,
        visited,
        non_stationary_resource_positions_batch,
        possible_start_time_stamps=None,
        first_process_sub_issue=False,
        predecessor_nodes=None,
        successor_nodes=None,
    ):
        """Schedule the leave node/leave nodes if other leave nodes participate in the process execution."""
        (
            process_executions_components,
            process_executions_component,
            process_execution_preference,
            scheduled_batch,
            additionally_visited,
            nodes_other_leaves,
            frontier_node,
            enough_nodes,
        ) = self._get_process_execution_side(frontier_node, resources_preferences)

        if not enough_nodes:
            return False, [], [], [], []

        # Resource side
        entities_to_schedule = _get_entities_to_schedule(
            process_executions_components=process_executions_components
        )
        resources_preferences_batch = _get_resource_preference(
            resources_preferences, entities_to_schedule
        )

        if first_process_sub_issue:
            (
                connector_nodes_to_schedule,
                connector_needed,
                possible_start_time_stamps,
                failed,
            ) = self._handle_connector(
                process_executions_component,
                frontier_node,
                entities_to_schedule,
                resources_preferences,
            )

            if failed:
                print("Failed")
                successful = False
                return successful, [], [], [], []

            elif connector_needed:
                successor_nodes = [frontier_node]
                for node_to_schedule in connector_nodes_to_schedule:
                    (
                        successful,
                        nodes_scheduled_batch,
                        new_additionally_visited,
                        predecessor_nodes,
                        successor_nodes,
                    ) = self._schedule_leave_node(
                        node_to_schedule,
                        resources_preferences,
                        visited,
                        non_stationary_resource_positions_batch,
                        possible_start_time_stamps=possible_start_time_stamps,
                        successor_nodes=successor_nodes,
                    )
                    scheduled_batch += nodes_scheduled_batch
                    if not successful:
                        return (
                            successful,
                            scheduled_batch,
                            additionally_visited,
                            predecessor_nodes,
                            successor_nodes,
                        )

                predecessor_nodes = connector_nodes_to_schedule

        successful, predecessor_nodes, successor_nodes = self._finalize_scheduling(
            process_executions_component,
            process_execution_preference,
            frontier_node,
            nodes_other_leaves,
            resources_preferences_batch,
            entities_to_schedule,
            scheduled_batch,
            additionally_visited,
            visited,
            non_stationary_resource_positions_batch,
            predecessor_nodes,
            successor_nodes,
            possible_start_time_stamps,
        )

        return (
            successful,
            scheduled_batch,
            additionally_visited,
            predecessor_nodes,
            successor_nodes,
        )

    def _get_process_execution_side(self, frontier_node, resources_preferences):
        """Returns the process execution side information."""
        process_executions_component = frontier_node.leave
        other_leave_nodes, root_node_chosen, interim_nodes = _get_other_leave_nodes(
            frontier_node
        )

        needed_nodes = len(other_leave_nodes) + 1

        if other_leave_nodes:
            nodes_other_leaves = self.deciding_for_alternative_nodes(
                other_leave_nodes, resources_preferences
            )
            process_executions_components_other_leaves = [
                node_other_leave.leave for node_other_leave in nodes_other_leaves
            ]
            process_executions_components = [
                process_executions_component
            ] + process_executions_components_other_leaves
        else:
            nodes_other_leaves = []
            process_executions_components = [process_executions_component]

        process_executions_component = _get_process_executions_component_from_node(
            root_node_chosen, process_executions_components
        )

        if (
            not isinstance(
                process_executions_component.get_entity_used(), NonStationaryResource
            )
            and other_leave_nodes
        ):
            nodes_other_leaves, frontier_node = self._switch_frontier_node(
                nodes_other_leaves, frontier_node
            )

        self._set_connector_object(
            process_executions_component,
            root_node_chosen,
            nodes_other_leaves,
            frontier_node,
        )

        nodes_scheduled_batch = list(set([frontier_node] + nodes_other_leaves))
        if frontier_node.root:
            root_list = [frontier_node.root]
        else:
            root_list = []
        additionally_visited = list(set(interim_nodes + root_list))

        process_execution_preference = process_executions_component.reference_preference

        enough_nodes = True
        if len(process_executions_components) != needed_nodes:
            enough_nodes = False

        return (
            process_executions_components,
            process_executions_component,
            process_execution_preference,
            nodes_scheduled_batch,
            additionally_visited,
            nodes_other_leaves,
            frontier_node,
            enough_nodes,
        )

    def deciding_for_alternative_nodes(self, other_leave_nodes, resources_preferences):
        """
        For multi-resource planning more than one resource should be treated at the same time.
        Returns the best alternative nodes.
        """
        nodes_chosen = []
        for alternative_nodes in other_leave_nodes:
            alternative_nodes = _consider_constraints(
                alternative_nodes, self._resource_order_binding
            )

            alternative_nodes_evaluation = np.array(
                [
                    self._evaluate_alternative_node(
                        alternative_node, resources_preferences
                    )
                    for alternative_node in alternative_nodes
                ]
            )
            if alternative_nodes_evaluation.size == 0:
                continue
            process_requests_winner = alternative_nodes_evaluation[:, 0].argmax()
            availability_winner = alternative_nodes_evaluation[:, 1].argmax()

            if process_requests_winner != availability_winner:
                nodes_chosen.append(alternative_nodes[availability_winner])
            else:
                nodes_chosen.append(alternative_nodes[availability_winner])

        return nodes_chosen

    def _evaluate_alternative_node(self, alternative_node, resources_preferences):
        """
        Evaluate each alternative with the decision criteria availability and other planning.
        """
        resource_process_requests = alternative_node.branch_eval[
            type(self).alternative_selection_param
        ][0][0]
        process_executions_component_alternative = alternative_node.leave
        resource_alternative = (
            process_executions_component_alternative.get_entity_used()
        )

        if isinstance(resource_alternative, Resource):
            preference_resource_alternative: EntityPreference = resources_preferences[
                resource_alternative
            ]
            preference_alternative = (
                process_executions_component_alternative.reference_preference
            )
            start_time = preference_alternative.get_first_accepted_time_stamp()
            end_time = preference_alternative.get_last_accepted_time_stamp()
            duration = end_time - start_time
            utility = preference_resource_alternative.get_utilization(
                start_time, end_time
            )
            decision_factor_availability = (1 - utility) * duration
        else:
            decision_factor_availability = 0

        return resource_process_requests, decision_factor_availability

    def _switch_frontier_node(self, nodes_other_leaves, frontier_node):
        """
        Switch the frontier node to a non-stationary resource if one exists in nodes_other_leaves.
        """
        non_stationary_nodes = [
            node
            for node in nodes_other_leaves
            if isinstance(node.leave.get_entity_used(), NonStationaryResource)
        ]
        if len(non_stationary_nodes) < 1:
            pass
        elif len(non_stationary_nodes) > 1:
            raise NotImplementedError

        elif non_stationary_nodes:
            nodes_other_leaves.append(frontier_node)
            frontier_node = non_stationary_nodes[0]
            nodes_other_leaves.remove(frontier_node)

        return nodes_other_leaves, frontier_node

    def _set_connector_object(
        self,
        process_executions_component,
        root_node_chosen,
        nodes_other_leaves,
        frontier_node,
    ):
        """Set a connector object if necessary."""
        issue_id = process_executions_component.issue_id

        while True:
            root_node_parent = (
                process_executions_component.process_executions_components_parent
            )
            if not root_node_parent:
                return

            process_executions_component = root_node_parent
            if process_executions_component.issue_id != issue_id:
                return

            if not hasattr(process_executions_component, "connector_object"):
                continue
            connector_objects = process_executions_component.connector_objects

            connector_objects_ = [
                node.leave.get_entity_used()
                for node in nodes_other_leaves + [frontier_node]
                if node.leave.get_entity_used() in connector_objects
            ]

            if connector_objects_:
                if not root_node_chosen.root:
                    pass
                elif root_node_chosen.root.issue_id == issue_id:
                    root_node_chosen.root.add_connector_object_constraint(
                        connector_objects_[0]
                    )
                elif root_node_chosen.issue_id == issue_id:
                    root_node_chosen.add_connector_object_constraint(
                        connector_objects_[0]
                    )

    def _reset_connector_object(self, scheduled_batch):
        """Reset connector object constraints because scheduling was not possible."""
        new_scheduled_batch = []

        while scheduled_batch:
            for scheduled_node in scheduled_batch:
                scheduled_node.remove_connector_object_constraint()

                if scheduled_node.root is None:
                    continue
                if scheduled_node.root.issue_id == scheduled_node.issue_id:
                    new_scheduled_batch.append(scheduled_node.root)

            scheduled_batch = new_scheduled_batch.copy()
            new_scheduled_batch = []

    def _get_predecessor_relationships(
        self, nodes_scheduled_batch, additionally_visited, nodes_scheduled
    ):
        """Determine the predecessor nodes that are already visited."""
        predecessor_nodes = []
        nodes_visited = nodes_scheduled_batch + additionally_visited
        nodes_visited.sort(key=lambda x: x.level, reverse=True)
        current_level = 0

        for node_scheduled in nodes_visited:
            if (
                node_scheduled.level < current_level
                and node_scheduled not in nodes_scheduled
                and predecessor_nodes
            ):
                break
            current_level = node_scheduled.level
            predecessor_nodes.extend(node_scheduled.predecessors)

        predecessor_nodes_scheduled = [
            predecessor_node
            for predecessor_node in predecessor_nodes
            if predecessor_node in nodes_scheduled
        ]
        predecessor_nodes_not_scheduled = [
            predecessor_node
            for predecessor_node in predecessor_nodes
            if predecessor_node not in nodes_scheduled
        ]

        predecessor_process_planned = None
        if predecessor_nodes_scheduled:
            predecessor_process_planned = self._get_latest_end_time(
                predecessor_nodes_scheduled
            )

        block_before = False
        if predecessor_process_planned:
            if (
                predecessor_process_planned.issue_id
                == nodes_scheduled_batch[0].issue_id
            ):
                block_before = True

        return (
            predecessor_process_planned,
            predecessor_nodes_not_scheduled,
            block_before,
        )

    def _get_latest_end_time(self, predecessor_nodes_scheduled):
        """Get the latest end time from predecessor nodes."""
        latest_end_times = [
            predecessor_node_scheduled.get_latest_end_time()
            for predecessor_node_scheduled in list(set(predecessor_nodes_scheduled))
            if not nan_value(predecessor_node_scheduled.get_latest_end_time())
        ]

        if latest_end_times:
            latest_end_time = max(latest_end_times, key=lambda t: t[1])
            predecessor_process_planned = latest_end_time[0]
        else:
            raise Exception("No predecessor end time found")

        return predecessor_process_planned

    def get_neighbour_relationships(
        self, nodes_scheduled_batch, additionally_visited, visited
    ):
        """Get the predecessors and successors."""
        predecessor_process_planned, predecessor_nodes, block_before = (
            self._get_predecessor_relationships(
                nodes_scheduled_batch, additionally_visited, visited
            )
        )
        successor_process_planned, successor_nodes = self._get_successor_relationships(
            nodes_scheduled_batch, additionally_visited, visited
        )

        if predecessor_process_planned == successor_process_planned:
            successor_process_planned = None

        return (
            predecessor_process_planned,
            predecessor_nodes,
            block_before,
            successor_process_planned,
            successor_nodes,
        )

    def _get_successor_relationships(
        self, nodes_scheduled_batch, additionally_visited, nodes_scheduled
    ):
        """Determine the successor nodes that are already visited."""
        successor_nodes = []
        nodes_visited = nodes_scheduled_batch + additionally_visited
        nodes_visited.sort(key=lambda x: x.level, reverse=True)
        current_level = 0

        for node_scheduled in nodes_visited:
            if (
                node_scheduled.level < current_level
                and node_scheduled not in nodes_scheduled
                and successor_nodes
            ):
                break
            current_level = node_scheduled.level
            successor_nodes.extend(node_scheduled.successors)

        successor_nodes_scheduled = [
            successor_node
            for successor_node in successor_nodes
            if successor_node in nodes_scheduled
        ]
        successor_nodes_not_scheduled = [
            successor_node
            for successor_node in successor_nodes
            if successor_node not in nodes_scheduled
        ]

        successor_process_planned = None
        if successor_nodes_scheduled:
            earliest_start_times = [
                successor_node_scheduled.get_earliest_start_time()
                for successor_node_scheduled in successor_nodes_scheduled
                if not nan_value(successor_node_scheduled.get_earliest_start_time())
            ]

            if earliest_start_times:
                earliest_start_time = min(earliest_start_times, key=lambda t: t[1])
                successor_process_planned = earliest_start_time[0]
            else:
                raise Exception("No successor start time found")

        return successor_process_planned, successor_nodes_not_scheduled

    def _finalize_scheduling(
        self,
        process_executions_component,
        process_execution_preference,
        frontier_node,
        nodes_other_leaves,
        resources_preferences_batch,
        entities_to_schedule,
        nodes_to_schedule,
        additionally_visited,
        visited,
        non_stationary_resource_positions_batch,
        predecessor_nodes=None,
        successor_nodes=None,
        possible_start_time_stamps=None,
    ):
        """Determine the neighbor relationships and schedule."""
        if successor_nodes is None:
            (
                predecessor_process_planned,
                predecessor_nodes,
                block_before,
                successor_process_planned,
                successor_nodes,
            ) = self.get_neighbour_relationships(
                nodes_to_schedule, additionally_visited, visited
            )
        elif predecessor_nodes is not None:
            block_before = True
            predecessor_process_planned = self._get_latest_end_time(predecessor_nodes)
            successor_process_planned, successor_nodes = (
                self._get_successor_relationships(
                    nodes_to_schedule, additionally_visited, visited
                )
            )

        elif possible_start_time_stamps:
            block_before = False
            predecessor_process_planned = possible_start_time_stamps[0]
            predecessor_nodes = []
            successor_process_planned = None

        else:
            block_before = False
            predecessor_nodes = []
            predecessor_process_planned = None
            successor_process_planned = None

        successful, best_matching_time_slot = self._schedule(
            process_executions_component,
            process_execution_preference,
            frontier_node,
            nodes_other_leaves,
            resources_preferences_batch,
            entities_to_schedule,
            block_before,
            predecessor_process_planned,
            successor_process_planned,
            successor_nodes,
            non_stationary_resource_positions_batch,
        )

        return successful, predecessor_nodes, successor_nodes

    def _schedule(
        self,
        process_executions_component,
        process_execution_preference,
        frontier_node,
        nodes_other_leaves,
        resources_preferences_batch,
        entities_to_schedule,
        block_before,
        predecessor_process_planned,
        successor_process_planned,
        successor_nodes,
        non_stationary_resource_positions_batch,
    ):
        """Preparing for scheduling and schedule."""
        process_execution = process_executions_component.goal_item
        process_execution_id = process_execution.identification
        issue_id = process_executions_component.issue_id
        work_order_id = process_execution.order.identification

        if resources_preferences_batch:
            successful, best_matching_time_slot = (
                process_execution_preference.schedule_resources(
                    resources_preferences_batch,
                    predecessor_process_planned,
                    successor_process_planned,
                    process_execution_id,
                    work_order_id,
                    issue_id=issue_id,
                    blocker_name="CentralCoordinator",
                    block_before=block_before,
                )
            )
        else:
            successful, best_matching_time_slot = (
                process_execution_preference.schedule_parts(
                    predecessor_process_planned, successor_process_planned
                )
            )

        if not successful:
            return successful, best_matching_time_slot

        if resources_preferences_batch:
            self._set_long_time_reservation(
                process_executions_component, entities_to_schedule
            )
            self._update_resources_positions(
                process_executions_component,
                entities_to_schedule,
                best_matching_time_slot,
                successor_nodes,
                non_stationary_resource_positions_batch,
            )

        # Add time slots to the visited nodes
        leave_nodes = [frontier_node] + nodes_other_leaves
        for leave_node in leave_nodes:
            leave_node.add_process_execution_id(process_execution_id)
        for other_leave_node in leave_nodes:
            other_leave_node.add_time_slot(
                start_time=best_matching_time_slot[0],
                end_time=best_matching_time_slot[1],
            )

        return successful, best_matching_time_slot

    # ====================================================================================================
    # REFACTORED CONNECTOR HANDLING METHODS
    # ====================================================================================================

    def _handle_connector(
        self,
        process_executions_component,
        frontier_node,
        entities_to_schedule,
        resources_preferences,
    ):
        """
        Main method: Determine if and which connector nodes are needed.

        Refactored improvements:
        - Clear separation of analysis and evaluation
        - Returns structured result object
        - Better error handling

        Returns:
            Tuple: (nodes_to_schedule, connector_needed, possible_start_timestamps, failed)
        """
        # Step 1: Analyze if connector is needed
        analysis = self._analyze_connector_requirement(
            process_executions_component,
            frontier_node,
            entities_to_schedule,
            resources_preferences,
        )

        # Step 2: Evaluate consequences
        result = self._evaluate_connector_consequences(
            frontier_node, entities_to_schedule, resources_preferences, analysis
        )

        return (
            result.nodes_to_schedule,
            result.connector_needed,
            result.possible_start_timestamps,
            result.failed,
        )

    def _analyze_connector_requirement(
        self,
        process_executions_component,
        frontier_node,
        entities_to_schedule,
        resources_preferences,
    ) -> ConnectorAnalysis:
        """
        Analyze whether a connector is needed.

        Improvements:
        - Early returns for simple cases
        - Clear dataclass structure
        - Extracted checking logic

        """
        analysis = ConnectorAnalysis()

        # Early Return: Long-time reservation without connector
        if self._has_long_time_reservation(frontier_node):
            if not frontier_node.connector:
                return analysis

        # Early Return: Not a NonStationaryResource
        if not self._is_non_stationary_resource(frontier_node):
            analysis.possibly_not_needed = True
            return analysis

        # Early Return: StationaryResource
        if self._is_stationary_resource(frontier_node):
            return analysis

        # Main analysis: Collect connector info
        connector_info = self._build_connector_info(
            frontier_node, process_executions_component
        )
        analysis.connector_preference = connector_info.preference

        # Analyze each entity
        for entity in entities_to_schedule:
            if not self._is_entity_movable(entity):
                continue

            entity_distances = self._analyze_entity_distances(
                entity,
                connector_info,
                process_executions_component,
                frontier_node,
                resources_preferences,
            )

            analysis.add_entity_distances(entity, entity_distances)

        return analysis

    # Helper methods for better readability
    def _has_long_time_reservation(self, frontier_node) -> bool:
        """Check if frontier node has long time reservation."""
        return bool(
            frontier_node.leave.reference_preference.long_time_reservation_duration
        )

    def _is_non_stationary_resource(self, frontier_node) -> bool:
        """Check if frontier node uses non-stationary resource."""
        return isinstance(frontier_node.leave.get_entity_used(), NonStationaryResource)

    def _is_stationary_resource(self, frontier_node) -> bool:
        """Check if frontier node uses stationary resource."""
        return isinstance(frontier_node.leave.get_entity_used(), StationaryResource)

    def _is_entity_movable(self, entity) -> bool:
        """Check if entity can be moved (has position tracking)."""
        return entity in self.non_stationary_resources_positions

    def _build_connector_info(
        self, frontier_node, process_executions_component
    ) -> ConnectorInfo:
        """
        Build ConnectorInfo object with all relevant data.

        Simplifies through clear structure instead of many individual variables.
        """
        info = ConnectorInfo()

        connector_node = frontier_node.connector
        if connector_node:
            connector_component = connector_node.leave
            info.component = connector_component.process_executions_components_parent
            info.preference = connector_component.reference_preference
            info.target_position = connector_component.get_origin()
            info.path_length = info.preference.expected_process_execution_time
        else:
            info.target_position = process_executions_component.get_origin()

        return info

    def _analyze_entity_distances(
        self,
        entity,
        connector_info: ConnectorInfo,
        process_executions_component,
        frontier_node,
        resources_preferences,
    ) -> EntityDistances:
        """
        Analyze distances for a single entity.

        Changes:
        - Clearer structure through EntityDistances object
        - Extraction of validation logic
        - Reduced nesting

        """
        distances = EntityDistances()

        # Get positions
        positions = self._get_entity_positions(entity)
        if not positions:
            return distances

        # Get relevant parameters
        params = self._build_distance_check_params(
            process_executions_component,
            connector_info,
            frontier_node,
            resources_preferences[entity],
        )

        # Check each position
        for timestamp, position in sorted(positions.items()):
            # Validate timeframe
            if not self._is_valid_timeframe(timestamp, params.accepted_time_periods):
                continue

            # Check available time period
            available_period = self._get_available_period(
                timestamp,
                params.resource_preference,
                params.needed_path_length,
                params.accepted_time_periods,
            )
            if not available_period.any():
                continue

            # Determine if connector needed
            distance_info = self._evaluate_position_distance(
                position, connector_info, available_period, params.needed_path_length
            )

            distances.add_distance(timestamp, distance_info)

            # Stop at first needed bridge
            if distance_info.needs_bridge:
                break

        return distances

    def _build_distance_check_params(
        self,
        process_executions_component,
        connector_info,
        frontier_node,
        resource_preference,
    ) -> DistanceCheckParams:
        """Build parameter object for distance checks."""
        return DistanceCheckParams(
            accepted_time_periods=process_executions_component.reference_preference.accepted_time_periods.copy(),
            resource_preference=resource_preference,
            needed_path_length=self._get_issue_execution_time_length(
                process_executions_component, frontier_node
            ),
        )

    def _evaluate_position_distance(
        self,
        position,
        connector_info: ConnectorInfo,
        available_period,
        needed_path_length,
    ) -> DistanceInfo:
        """
        Evaluate if position needs connector.

        Changes:
        - Clear return structure (DistanceInfo)
        - Early returns for simple cases
        - Reduced nesting

        """
        target_start = connector_info.target_position
        target_connector = None

        if connector_info.component:
            target_connector = connector_info.component.get_origin()

        # Case 1: Position reaches target directly
        if self._position_reaches_target(
            position, target_start, needed_path_length, available_period
        ):
            return DistanceInfo(
                position=position, target=target_start, needs_bridge=False
            )

        # Case 2: No connector target defined
        if target_connector is None:
            return DistanceInfo(
                position=position, target=target_start, needs_bridge=False
            )

        # Case 3: Position reaches connector target
        if self._position_reaches_target(
            position, target_connector, needed_path_length, available_period
        ):
            return DistanceInfo(
                position=position, target=target_connector, needs_bridge=False
            )

        # Case 4: Bridge needed
        return DistanceInfo(position=position, target=target_start, needs_bridge=True)

    def _position_reaches_target(
        self, position, target, needed_length, available_period
    ) -> bool:
        """Check if position can reach target."""
        if target is None:
            return False

        if not position.check_intersection_base_areas(target):
            return False

        period_length = (available_period[1] - available_period[0]) / np.timedelta64(
            1, "s"
        )
        return period_length >= needed_length

    def _evaluate_connector_consequences(
        self,
        frontier_node,
        entities_to_schedule,
        resources_preferences,
        analysis: ConnectorAnalysis,
    ) -> ConnectorEvaluationResult:
        """
        Evaluate consequences of connector analysis.

        Changes:
        - Clearer decision logic
        - Usage of Result object
        - Reduced nesting

        """
        result = ConnectorEvaluationResult()

        # Case 1: No distances found
        if not analysis.distances_by_entity:
            result.connector_needed = False
            return result

        # Case 2: Connector definitely not needed
        if self._is_connector_definitely_not_needed(
            analysis, entities_to_schedule, frontier_node
        ):
            result.connector_needed = False
            return result

        # Case 3: Connector possibly needed
        if analysis.possibly_needed:
            return self._handle_needed_connector(
                frontier_node, entities_to_schedule, resources_preferences, analysis
            )

        # Case 4: Uncertain case
        result.failed = True
        return result

    def _is_connector_definitely_not_needed(
        self, analysis: ConnectorAnalysis, entities_to_schedule, frontier_node
    ) -> bool:
        """Check if connector is definitely not needed."""
        if not analysis.possibly_not_needed:
            return False

        if analysis.possibly_needed:
            return False

        # Additional check when connector node exists
        if frontier_node.connector:
            return not self._any_connector_explicitly_needed(
                analysis.distances_by_entity, entities_to_schedule
            )

        return True

    def _any_connector_explicitly_needed(self, distances_by_entity, entities) -> bool:
        """Check if connector is explicitly needed for any entity."""
        for entity in entities:
            if entity not in distances_by_entity:
                continue

            entity_distances = distances_by_entity[entity]
            for _, info in entity_distances.not_to_bridge.items():
                if info.needs_bridge:
                    return True

        return False

    def _handle_needed_connector(
        self,
        frontier_node,
        entities_to_schedule,
        resources_preferences,
        analysis: ConnectorAnalysis,
    ) -> ConnectorEvaluationResult:
        """
        Handle case when connector is needed.

        Changes:
        - Clear separation of adapt/create
        - Early error handling

        """
        result = ConnectorEvaluationResult()
        connector_node = frontier_node.connector

        if connector_node:
            # Adapt existing connector
            success = self._adapt_existing_connector(
                analysis.distances_by_entity,
                entities_to_schedule,
                connector_node.leave.process_executions_components_parent,
                analysis.connector_preference,
                resources_preferences,
                frontier_node,
            )

            if success:
                result.nodes_to_schedule = [connector_node]
                result.connector_needed = True
            else:
                result.failed = True
        else:
            # No connector available but needed
            result.failed = True

        # Extract possible start timestamps
        result.possible_start_timestamps = self._extract_start_timestamps(
            analysis.distances_by_entity
        )

        return result

    def _extract_start_timestamps(self, distances_by_entity: Dict) -> List[datetime]:
        """Extract all possible start timestamps."""
        timestamps = []

        for entity_distances in distances_by_entity.values():
            timestamps.extend(entity_distances.not_to_bridge.keys())
            timestamps.extend(entity_distances.to_bridge.keys())

        return timestamps

    def _adapt_existing_connector(
        self,
        distances_by_entity,
        entities_to_schedule,
        connector_component,
        connector_preference,
        resources_preferences,
        frontier_node,
    ) -> bool:
        """
        Adapt existing connector.

        Changes:
        - Early return on errors
        - Clearer structure
        - Less nesting

        """
        for entity, entity_distances in distances_by_entity.items():
            # Check only "to_bridge" cases
            for timestamp, distance_info in entity_distances.to_bridge.items():
                # Try to create connector
                success, connector_prefs = self._create_connector(
                    entity,
                    distance_info.position,
                    distance_info.target,
                    resources_preferences,
                    connector_preference,
                    timestamp,
                    self._get_issue_execution_time_length(
                        connector_component, frontier_node
                    ),
                )

                if not success:
                    continue

                # Adapt component
                self._adapt_process_execution_component(
                    entities_to_schedule, connector_component, connector_prefs
                )

                # Adapt time periods if necessary
                self._adapt_time_periods_if_shorter(
                    connector_prefs, connector_preference, frontier_node, timestamp
                )

                return True  # Success on first successful connector

        return False  # No successful connector found

    def _adapt_time_periods_if_shorter(
        self, new_connector_prefs, old_preference, frontier_node, timestamp
    ):
        """Adapt time periods if new connector is shorter."""
        new_time = new_connector_prefs[0][1].expected_process_execution_time
        old_time = old_preference.expected_process_execution_time
        difference = new_time - old_time

        if difference >= 0:
            return  # No benefit

        # Adapt only relevant time periods
        accepted_periods = (
            frontier_node.leave.reference_preference.accepted_time_periods
        )
        mask = accepted_periods[:, 0] <= timestamp

        if not accepted_periods[mask].size:
            return

        accepted_periods[mask][0] += difference

    def _adapt_process_execution_component(
        self,
        entities_to_schedule,
        process_executions_component,
        connector_process_execution_preferences,
    ):
        """Adapt the process executions component."""
        if len(connector_process_execution_preferences) > 1:
            raise NotImplementedError("Multiple connectors not yet supported")

        for process_execution, preference in connector_process_execution_preferences:
            process_executions_component.update_connector(preference, process_execution)

    # ====================================================================================================
    # UTILITY METHODS
    # ====================================================================================================

    def _get_entity_positions(self, entity) -> Dict[datetime, Any]:
        """Get positions for entity with only the last position."""
        if entity not in self.non_stationary_resources_positions:
            return {}

        positions = self.non_stationary_resources_positions[entity].copy()
        if positions:
            # Use only last position
            return dict([positions.popitem()])
        return {}

    def _is_valid_timeframe(self, timestamp, accepted_time_periods) -> bool:
        """Check if timestamp is in accepted timeframe."""
        possible_periods = accepted_time_periods[
            accepted_time_periods[:, 1] >= timestamp
        ]
        return possible_periods.size > 0

    def _get_available_period(
        self, timestamp, resource_preference, needed_length, accepted_time_periods
    ):
        """Get available period for resource."""
        possible_periods = accepted_time_periods[
            accepted_time_periods[:, 1] >= timestamp
        ]

        if possible_periods.size == 0:
            return None

        # Adjust start time
        possible_periods = possible_periods.copy()
        possible_periods[0, 0] = max(possible_periods[0, 0], timestamp)

        start_time = possible_periods[0, 0]
        end_time = possible_periods[-1, 1]

        # Get free periods from resource
        free_periods = resource_preference.get_free_time_periods(
            time_slot_duration=needed_length.item(),
            start_time=start_time,
            end_time=end_time,
        )

        if free_periods.shape[0] == 0:
            return None

        period = free_periods[0]
        if period.size == 0:
            return None

        # Validate length
        period_length = (period[1] - period[0]) / np.timedelta64(1, "s")
        if period_length < needed_length:
            return None

        return period

    def _create_connector(
        self,
        resource,
        origin_resource,
        destination_resource,
        resources_preferences,
        process_execution_preference,
        time_stamp,
        needed_path_length,
    ):
        """Create a connector to cover the distance between origin and destination."""
        support_entity_type = resource.entity_type
        if isinstance(resource, NonStationaryResource):
            transport = False
        else:
            transport = True

        transport_processes = self.routing_service.get_transit_processes(
            origin_resource,
            destination_resource,
            support_entity_type=support_entity_type,
            transport=transport,
        )

        connector_process_execution_preferences, successful = (
            self._get_preferences_connector(
                resource,
                transport_processes,
                resources_preferences,
                process_execution_preference,
                time_stamp,
                needed_path_length,
            )
        )

        return successful, connector_process_execution_preferences

    def _get_preferences_connector(
        self,
        resource,
        transport_processes,
        resources_preferences,
        process_execution_preference,
        time_stamp,
        needed_path_length,
    ):
        """Get the preferences for the transport access (later used for scheduling)."""
        successful = True
        lead_time = {}
        follow_up_time = {}
        if resource in process_execution_preference.follow_up_time:
            follow_up_time[resource] = process_execution_preference.follow_up_time[
                resource
            ]
        if len(transport_processes) > 1:
            raise Exception("Multiple transport processes not supported")

        connector_process_execution_preferences = []
        for transport_process_d in transport_processes:
            process_execution = process_execution_preference.reference_objects[0]
            order = process_execution.order
            process = transport_process_d["process"]
            origin = self._get_possible_origin_by_resource(
                process, transport_process_d["origin"]
            )
            main_resource = self._get_possible_main_resource(process, resource)

            transport_access_process_execution = ProcessExecution(
                event_type=ProcessExecution.EventTypes.PLAN,
                process=process,
                executed_start_time=None,
                executed_end_time=None,
                parts_involved=None,
                resources_used=[(resource,)],
                main_resource=main_resource,
                origin=origin,
                destination=transport_process_d["destination"],
                resulting_quality=1,
                order=order,
                source_application="scheduling_coordinator",
            )
            expected_process_execution_time = int(
                np.ceil(transport_access_process_execution.get_max_process_time())
            )

            start_time = time_stamp
            max_time = process_execution_preference.accepted_time_periods[-1][1]
            max_time_to_correct = (
                process_execution_preference.expected_process_execution_time
                - expected_process_execution_time
            )
            new_end_time_stamp = max_time - pd.Timedelta(max_time_to_correct, "s")
            new_start_time_stamp = start_time - pd.Timedelta(max_time_to_correct, "s")
            needed_path_length = needed_path_length - max_time_to_correct

            if new_end_time_stamp >= self.start_time_time_stamp:
                max_time_adapted = new_end_time_stamp
            else:
                successful = False
                return [], successful

            if new_start_time_stamp >= self.start_time_time_stamp:
                start_time = new_start_time_stamp

            accepted_time_periods = resources_preferences[
                resource
            ].get_free_time_periods(
                start_time=start_time,
                end_time=max_time_adapted,
                time_slot_duration=needed_path_length,
            )
            if not accepted_time_periods.any():
                successful = False
                return [], successful

            accepted_time_periods = accepted_time_periods.astype("datetime64")

            if (
                accepted_time_periods[0][1] - accepted_time_periods[0][0]
            ).item().total_seconds() < expected_process_execution_time:
                successful = False
                return [], successful

            preference_values = resources_preferences[resource].get_preference_values(
                accepted_time_periods,
                expected_process_execution_time,
                transport_process_d["destination"],
                transport_process_d["process"],
                preference_function=resources_preferences[
                    resource
                ]._get_preference_value_timestamp,
                lead_times=lead_time,
                follow_up_times=follow_up_time,
            )

            connector_preference = ProcessExecutionPreference(
                reference_objects=[transport_access_process_execution],
                accepted_time_periods=accepted_time_periods.copy(),
                preference_values=preference_values,
                expected_process_execution_time=expected_process_execution_time,
                origin=transport_process_d["origin"],
                destination=transport_process_d["destination"],
                lead_time=lead_time,
                follow_up_time=follow_up_time,
            )

            connector_process_execution_preferences.append(
                (transport_access_process_execution, connector_preference)
            )

        return connector_process_execution_preferences, successful

    def _get_possible_origin_by_resource(self, process, origin):
        """Get the possible origin by resource."""
        possible_origins = process.get_possible_origins()

        if origin in possible_origins:
            return origin

        if origin.situated_in is not None:
            if origin.situated_in in possible_origins:
                return origin.situated_in

        raise NotImplementedError("No suitable origin found")

    def _get_possible_main_resource(self, process, resource):
        """Return the resource as main resource if it is able to perform the process."""
        if process.check_ability_to_perform_process_as_main_resource(resource):
            return resource

        raise NotImplementedError("Resource cannot perform process as main resource")

    def _set_long_time_reservation(
        self, process_executions_component, entities_to_schedule
    ):
        """
        Determine if a resource has a long time reservation duration.
        If this is the case the resource is usable only for one order.
        """
        sub_components = (
            process_executions_component.get_process_executions_components_lst()
        )
        for process_executions_component_resource in sub_components:
            entity_used = process_executions_component_resource.get_entity_used()
            if entity_used not in entities_to_schedule:
                continue

            if process_executions_component_resource.reference_preference.long_time_reservation_duration:
                process_execution = process_executions_component.goal_item
                if entity_used in self._resource_order_binding_batch:
                    if (
                        self._resource_order_binding_batch[entity_used]
                        != process_execution.order
                    ):
                        raise Exception("Resource already bound to different order")

                self._resource_order_binding_batch[entity_used] = (
                    process_execution.order
                )
                return

    def _update_resources_positions(
        self,
        process_executions_component,
        entities_to_schedule,
        best_matching_time_slot,
        successor_nodes,
        non_stationary_resource_positions_batch,
    ):
        """Update the position of the resources after a scheduling."""
        for entity_to_schedule in entities_to_schedule:
            if (
                entity_to_schedule in non_stationary_resource_positions_batch
                and not successor_nodes
            ):
                destination = process_executions_component.get_destination()
                if destination is None:
                    print("The destination is None which should not be possible...")
                non_stationary_resource_positions_batch[entity_to_schedule][
                    best_matching_time_slot[1]
                ] = destination

    def _get_issue_execution_time_length(
        self, process_executions_component, frontier_node
    ):
        """Return the execution time length for the issue."""
        issue_id = process_executions_component.issue_id

        deeper_node = frontier_node
        while True:
            higher_node = deeper_node.root
            if higher_node is None:
                break
            if higher_node.issue_id != issue_id:
                break

            deeper_node = higher_node
        issue_execution_time_length = deeper_node.branch_eval["expected_process_time"][
            0
        ]
        return issue_execution_time_length

    def _set_branch_not_possible_to_schedule(
        self, scheduled, frontier_node, resources_preferences
    ):
        """
        Because the frontier node is not schedulable, reset the branch
        up to the respective OR node.
        """
        if frontier_node.type == SchedulingNode.Type.ROOT:
            scheduling_totally_failed = True
            next_higher_level_node = None
            return scheduling_totally_failed, next_higher_level_node, scheduled

        if frontier_node.type != SchedulingNode.Type.LEAVE:
            leaves = frontier_node.get_leaves()
            if not leaves:
                scheduling_totally_failed = True
                next_higher_level_node = frontier_node
                return scheduling_totally_failed, next_higher_level_node, scheduled
            frontier_node = frontier_node.get_leaves()[0]

        next_higher_level_node = frontier_node.root
        nodes_to_reset = list(
            set(next_higher_level_node.branches).intersection(set(scheduled))
        )

        not_possible_to_schedule = True
        scheduling_totally_failed = False

        while not_possible_to_schedule:
            not_possible_to_schedule = True
            new_nodes_to_reset = []
            deeper_level_node = next_higher_level_node
            next_higher_level_node = next_higher_level_node.root

            if next_higher_level_node is None:
                scheduling_totally_failed = True
                if scheduling_totally_failed:
                    break

            if next_higher_level_node.type == SchedulingNode.Type.OR:
                new_nodes_to_reset.extend(deeper_level_node.get_leaves())
                next_higher_level_node.remove_branch(deeper_level_node)
                if not next_higher_level_node.branches:
                    not_possible_to_schedule = True

            elif next_higher_level_node.type == SchedulingNode.Type.AND:
                new_nodes_to_reset.extend(next_higher_level_node.get_leaves())
                next_higher_level_node.remove_branch(deeper_level_node)
                not_possible_to_schedule = True

            elif next_higher_level_node.type == SchedulingNode.Type.ROOT:
                next_higher_level_node.remove_branch(deeper_level_node)
                new_nodes_to_reset.extend(deeper_level_node.get_leaves())
                nodes_to_reset.extend(new_nodes_to_reset)
                break

            nodes_to_reset.extend(new_nodes_to_reset)

        nodes_to_reset = list(set(nodes_to_reset).intersection(set(scheduled)))
        scheduled_nodes_to_reset = nodes_to_reset.copy()
        for node_to_reset in nodes_to_reset:
            node_to_reset.reset_time_slot(resources_preferences)
            if node_to_reset.connector is not None:
                node_to_reset.connector.reset_time_slot(resources_preferences)
                scheduled_nodes_to_reset.append(node_to_reset.connector)

        scheduled = list(set(scheduled).difference(set(scheduled_nodes_to_reset)))

        if next_higher_level_node.type == SchedulingNode.Type.ROOT:
            scheduling_totally_failed = True
            next_higher_level_node = None

        return scheduling_totally_failed, next_higher_level_node, scheduled

    def get_process_executions_components(
        self, leave_nodes_scheduled, resources_preferences
    ):
        """
        Classify the process executions components according to categories
        {"REFUSED", "UPDATED", "UNCHANGED", "NEW"}.
        """
        process_executions_components_d = {
            "REFUSED": [],
            "UPDATED": [],
            "UNCHANGED": [],
            "NEW": [],
        }
        leave_nodes_scheduled = list(set(leave_nodes_scheduled))
        new_leave_nodes_scheduled = [
            leave_node for leave_node in leave_nodes_scheduled if leave_node.new
        ]

        if new_leave_nodes_scheduled:
            leave_nodes_scheduled = list(
                set(leave_nodes_scheduled).difference(set(new_leave_nodes_scheduled))
            )

        leaves_unscheduled = [
            leave_scheduled.leave
            for leave_scheduled in list(
                set(self.all_leave_nodes).difference(set(leave_nodes_scheduled))
            )
        ]
        process_executions_components_d["REFUSED"] = leaves_unscheduled

        self._adapt_process_executions_components(
            leave_nodes_scheduled, resources_preferences
        )
        leaves_scheduled = [
            leave_scheduled.leave for leave_scheduled in leave_nodes_scheduled
        ]
        process_executions_components_d["UPDATED"] = leaves_scheduled

        self._adapt_process_executions_components(
            new_leave_nodes_scheduled, resources_preferences
        )
        leaves_scheduled = [
            leave_scheduled.leave for leave_scheduled in new_leave_nodes_scheduled
        ]
        process_executions_components_d["NEW"] = leaves_scheduled

        return process_executions_components_d

    def _adapt_process_executions_components(
        self, leave_nodes_scheduled, resources_preferences
    ):
        """
        Adapt the accepted time periods of the process executions components
        because the scheduling process determines specific time slots.
        """
        process_executions_components_parents = {}
        for leave_node_scheduled in leave_nodes_scheduled:
            process_executions_component = leave_node_scheduled.leave

            parent = process_executions_component.process_executions_components_parent
            if parent:
                process_executions_components_parents.setdefault(parent, []).append(
                    process_executions_component
                )

            process_execution_id = leave_node_scheduled.process_execution_id

            resource = process_executions_component.get_entity_used()
            if resource not in resources_preferences:
                continue  # Parts

            resource_preference = resources_preferences[resource]
            successful, time_slot = resource_preference.get_time_slot(
                blocker_name="CentralCoordinator",
                process_execution_id=process_execution_id,
                issue_id=leave_node_scheduled.issue_id,
            )

            process_executions_component.reference_preference.accepted_time_periods_adapted = time_slot
            if not successful:
                raise Exception("Failed to get time slot")

            process_executions_component.reference_preference.accepted_time_periods_adapted = time_slot

            if not leave_node_scheduled.connector:
                continue

        for (
            parent,
            process_executions_components,
        ) in process_executions_components_parents.items():
            process_execution = parent.goal_item
            if not isinstance(process_execution, ProcessExecution):
                continue

            entities_to_schedule = [
                process_executions_component.get_entity_used()
                for process_executions_component in process_executions_components
            ]

            process_execution.resources_used += [
                (entity,)
                for entity in entities_to_schedule
                if entity not in process_execution.get_resources()
                and isinstance(entity, Resource)
            ]
            try:
                resources = [
                    resource_tuple[0]
                    for resource_tuple in process_execution.resources_used
                    if process_execution.process.check_ability_to_perform_process_as_main_resource(
                        resource_tuple[0]
                    )
                ]
                process_execution.main_resource = resources[0]
            except:
                print("Set Main Resource failed - after scheduling")
                print(
                    "Resources used: ",
                    process_execution.resources_used,
                    entities_to_schedule,
                    len(process_executions_components),
                    process_execution.get_process_name(),
                    process_executions_components[0].cfp_path,
                )

            process_execution.parts_involved += [
                (entity,)
                for entity in entities_to_schedule
                if entity not in process_execution.get_parts()
                and isinstance(entity, Part)
            ]

            possible_origins = process_execution.get_possible_origins()
            possible_destinations = process_execution.get_possible_destinations()

            if len(possible_origins) > 1 or len(possible_destinations) > 1:
                print("Scheduling Process Executions")
                raise Exception("Multiple origins/destinations not supported")

            if len(possible_origins) == 1:
                process_execution.origin = possible_origins[0]

            if len(possible_destinations) == 1:
                process_execution.destination = possible_destinations[0]

            process_execution: ProcessExecution

        for parent in list(process_executions_components_parents.keys()):
            if not parent.process_executions_components_parent:
                continue

            parent_parent = parent.process_executions_components_parent
            if not isinstance(parent_parent.goal_item, Part):
                continue
            elif parent_parent.process_executions_components_parent is None:
                print("When is this the case?")
                continue

            if (
                parent_parent.goal_item
                in parent_parent.process_executions_components_parent.goal_item.get_parts()
            ):
                continue

            parent_parent.process_executions_components_parent.goal_item.parts_involved += [
                (parent_parent.goal_item,)
            ]


# ====================================================================================================

# SCENARIO VARIATIONS

# ====================================================================================================


class LimitedHeuristicsSchedulingNode(HeuristicsSchedulingNode):
    """
    Extended heuristics node with limited resource considerations.
    Includes last stamp tracking for resources.
    """

    branch_eval_data_type = np.dtype(
        [
            ("resources_utilization", "float32"),
            ("last_stamp_resource", "datetime64[ns]"),
            ("resource_process_requests", "float32"),
            ("participating_resources", "<U256"),
            ("amount_predecessors", "float32"),
            ("first_accepted_time_stamp", "datetime64[ns]"),
            ("expected_process_time", "float32"),
            ("reachable_end_nodes", "float32"),
        ]
    )

    eval_methods = [
        ("resources_utilization", "MIN", 4),
        ("last_stamp_resource", "MIN", 3),
        ("resource_process_requests", "MIN", 1),
        ("participating_resources", "MAX", 1),
        ("amount_predecessors", "MIN", 13),
        ("first_accepted_time_stamp", "MIN", 3),
        ("expected_process_time", "-", 1),
        ("reachable_end_nodes", "MIN", 1),
    ]

    def add_branch_eval_higher_nodes(self):
        """Add heuristic value to higher nodes with last stamp consideration."""
        self.branch_eval = np.array(
            [
                (
                    self._get_resources_utilization_mean(),
                    self._get_last_stamp_combined(),
                    np.nan,
                    self._get_participating_resources_combined(),
                    self._get_amount_predecessors(),
                    self._get_first_accepted_time_stamp_first(),
                    self._get_expected_process_time_combined(),
                    self._get_reachable_end_nodes_combined(),
                )
            ],
            dtype=type(self).branch_eval_data_type,
        )

    def add_branch_eval_leave_node(
        self,
        resources_utilization,
        resources_number_components,
        resources_last_time_stamp,
    ):
        """Add heuristic value to leave nodes with last stamp consideration."""
        self.branch_eval = np.array(
            [
                (
                    self._get_resources_utilization(resources_utilization),
                    self._get_last_stamp(resources_last_time_stamp),
                    self._get_process_requests_resource(resources_number_components),
                    self._get_participating_resources(),
                    self._get_amount_predecessors_sub_nodes(),
                    self._get_first_accepted_time_stamp(),
                    self._get_expected_process_time(),
                    self._get_reachable_end_nodes(),
                )
            ],
            dtype=type(self).branch_eval_data_type,
        )

    def _get_last_stamp_combined(self):
        """Get combined last stamp from sub nodes."""
        first_accepted_time_stamps = [
            sub_node.branch_eval["first_accepted_time_stamp"]
            for sub_node in self.get_sub_nodes()
        ]
        first_accepted_time_stamps_first = min(first_accepted_time_stamps)
        return first_accepted_time_stamps_first[0]

    def _get_last_stamp(self, resources_last_time_stamp):
        """Get last stamp for entity."""
        if self.type != SchedulingNode.Type.LEAVE:
            raise Exception("Only applicable to LEAVE nodes")

        entity = self.leave.get_entity_used()
        if entity in resources_last_time_stamp:
            last_stamp = resources_last_time_stamp[entity]
        else:
            last_stamp = None

        return last_stamp

    def get_best_frontiers_branch(
        self,
        frontier_nodes,
        resources_utilization,
        resources_time_stamp,
        resource_order_binding,
    ):
        """Choose the best branch considering resource timestamps."""
        if not frontier_nodes:
            return [], None

        frontier_nodes = _consider_constraints(frontier_nodes, resource_order_binding)

        if not frontier_nodes:
            return [], None

        elif len(frontier_nodes) == 1:
            best_branch = frontier_nodes[0]
            frontier_nodes = []
            return frontier_nodes, best_branch

        branches_branch_eval = {
            frontier_node: frontier_node._get_branch_eval()
            for frontier_node in frontier_nodes
        }

        branch_evaluations = {
            (i, key): value
            for i, (key, value) in enumerate(list(branches_branch_eval.items()))
        }
        branches_eval_concatenated = np.concatenate(
            (list(branch_evaluations.values())), axis=0
        )

        winner_branches_identifications_a = np.zeros(
            branches_eval_concatenated.shape[0]
        )
        for record_name, evaluation_method, weighting_factor in type(self).eval_methods:
            if record_name == "participating_resources":
                continue

            if record_name == "resources_utilization":
                participating_resources = branches_eval_concatenated[
                    "participating_resources"
                ]

                resources_utilization_updated = v_get_resource_utilization_combined(
                    participating_resources,
                    np.repeat(resources_utilization, participating_resources.shape[0]),
                )
                branches_eval_concatenated["resources_utilization"] = (
                    resources_utilization_updated
                )

            if evaluation_method == "-":
                continue

            winner_branches_identifications = get_winner_branches_identification(
                branches_eval_concatenated, evaluation_method, record_name
            )
            winner_branches_identifications_a[winner_branches_identifications] += (
                weighting_factor
            )

        max_ = winner_branches_identifications_a.argmax(axis=0)

        best_branches = [x[1] for x in list(branch_evaluations.keys()) if max_ == x[0]]

        if len(best_branches) != 1:
            raise Exception("Expected exactly one best branch")

        best_branch = best_branches[0]
        frontier_nodes.remove(best_branch)
        return frontier_nodes, best_branch


def _get_last_time_stamp(entity, first_time_stamp):
    """Get the last timestamp for an entity."""
    last_time_stamp = entity.availability_plan.get_last_time_stamp()
    if last_time_stamp:
        return last_time_stamp
    else:
        return first_time_stamp
