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

from collections import defaultdict
from typing import TYPE_CHECKING

from ofact.env.data_integration.refinement_and_update.static_model_update.single_model_update import (
    StaticModelUpdate,
)
from ofact.twin.state_model.processes import ValueAddedProcess

if TYPE_CHECKING:
    pass


class SalesModelUpdate(StaticModelUpdate):
    def __init__(self, state_model_object_handling):
        self.state_model_object_handling = state_model_object_handling

    def create_model(self, _, process_executions_plan, state_model):
        # each value added process gets a feature and a feature cluster

        all_processes = list(set(state_model.get_all_processes()))
        orders = state_model.get_orders()

        order_process_executions = {}
        for process_execution in process_executions_plan:
            if isinstance(process_execution.process, ValueAddedProcess):
                order = process_execution.order
                order_process_executions.setdefault(order, []).append(process_execution)

        # last_process_executions = defaultdict(list)
        # for order, process_executions in order_process_executions.items():
        #     if process_executions:
        #         last_process_executions[process_executions[-1].process].append(process_executions[-1])
        #
        # product_class = None
        # if len(last_process_executions) == 1:  # ToDo: enhance the logic for different product classes ...
        #     last_process_execution = list(last_process_executions.values())[0][0]
        #     last_process_execution: ProcessExecution
        #     parts = last_process_execution.get_parts()
        #
        #     if len(parts) == 1:
        #         product_class = parts[0].entity_type  # ToDo: should be also in the orders
        #         for order in orders:
        #             order.product_class = product_class
        product_classes = {
            product_class for order in orders for product_class in order.product_classes
        }
        product_class = None
        if len(product_classes) == 1:
            product_class = list(product_classes)[0]

        # for order_object in orders:
        #
        #     process_executions = order_process_executions[order_object]
        #
        #     products = self._cache.get_object(class_name="Part", id_=order_id)
        #     if products:
        #         order_object.products = products
        #         order_object.product_classes = [product.entity_type
        #                                         for product in products]
        #     else:
        #         # first part
        #         part_column_names = _get_column_names(order_group.columns, EventLogStandardClasses.PART.string)
        #         if part_column_names:
        #             first_part_column_name = part_column_names[0]
        #             # assuming the first part is the product
        #             try:
        #                 product_part_name = order_group[first_part_column_name].iloc[0]
        #             except:
        #                 raise Exception(first_part_column_name, "\n", order_group, "\n", order_id)
        #
        #             products = self._cache.get_objects(class_name="Part", id_=product_part_name)
        #             if not products:
        #                 print(f"Product: {product_part_name}, {order_id}")
        #             order_object.products = products
        #             order_object.product_classes = [product.entity_type
        #                                             for product in products]

        # Step 1: Collect process names per order
        order_process_names = {}
        for order, process_executions in order_process_executions.items():
            process_names = [
                pe.process.name
                for pe in process_executions
                if isinstance(pe.process, ValueAddedProcess)
            ]
            order_process_names[order] = process_names

        # Step 2: Collect unique name sets (order-independent deduplication via frozenset)
        seen = set()
        name_sets = []
        for process_names in order_process_names.values():
            key = frozenset(process_names)
            if key not in seen:
                seen.add(key)
                name_sets.append(list(key))

        # Step 3: Cluster process names based on mutual exclusivity
        # Names that never co-occur are grouped into the same cluster
        def cluster_exclusive_names(name_sets):
            """Groups names that appear in exactly the same sets → becomes one Feature."""
            all_names = {n for ns in name_sets for n in ns}

            name_occurrences = {
                name: frozenset(idx for idx, ns in enumerate(name_sets) if name in ns)
                for name in all_names
            }

            groups = defaultdict(set)
            for name, occurrence in name_occurrences.items():
                groups[occurrence].add(name)

            return list(groups.values()), name_occurrences

        def group_into_feature_clusters(clusters, name_occurrences):
            """
            Groups Feature-clusters into FeatureClusters based on mutual exclusivity.
            Clusters that never co-occur (disjoint occurrences) → same FeatureCluster.
            Example: Feature2={0}, Feature3={1} → disjoint → same FeatureCluster
            """
            cluster_occurrences = [
                frozenset().union(*(name_occurrences[n] for n in cluster))
                for cluster in clusters
            ]

            # Union-Find: merge clusters with disjoint occurrence sets
            parent = list(range(len(clusters)))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    if (
                        not cluster_occurrences[i] & cluster_occurrences[j]
                    ):  # disjoint → alternatives
                        parent[find(i)] = find(j)

            fc_groups = defaultdict(list)
            for i in range(len(clusters)):
                fc_groups[find(i)].append(clusters[i])

            return list(fc_groups.values())

        # Step 3: Cluster names → Features
        clusters, name_occurrences = cluster_exclusive_names(name_sets)

        # Step 3b: Group Features → FeatureClusters
        feature_cluster_groups = group_into_feature_clusters(clusters, name_occurrences)

        # Helper: derive a single name from a cluster of process names
        def get_cluster_name(cluster):
            return "_".join(sorted(n.replace(" name", "").strip() for n in cluster))

        # Build process_name → process lookup
        process_name_to_process = {
            process.name: process
            for process in all_processes
            if isinstance(process, ValueAddedProcess)
        }

        process_name_to_feature = {}  # tracking dictionary

        # Step 4: Create FeatureClusters and assign Features (one Feature per cluster)
        for fc_group in feature_cluster_groups:
            fc_name = "_".join(
                sorted(get_cluster_name(cluster) for cluster in fc_group)
            )

            feature_cluster = state_model.get_object_by_external_identification(
                external_id=fc_name + "_fc",
                name_space="static_model",
                class_name="FeatureCluster",
            )
            if not feature_cluster:
                feature_cluster = self.state_model_object_handling.get_feature_cluster(
                    name=fc_name
                )
                if product_class:
                    feature_cluster.product_class = product_class
            elif product_class:
                feature_cluster.product_class = product_class

            state_model.add_feature_cluster(feature_cluster)

            for cluster in fc_group:  # each cluster = one Feature
                feature = state_model.get_object_by_external_identification(
                    external_id=get_cluster_name(cluster) + "_f",
                    name_space="static_model",
                    class_name="Feature",
                )
                if not feature:
                    feature = self.state_model_object_handling.get_feature(
                        name=get_cluster_name(cluster)
                    )
                    state_model.add_feature(feature)

                if feature.feature_cluster is None:
                    feature.feature_cluster = feature_cluster

                # Track and assign feature per process name
                for process_name in cluster:
                    process_name_to_feature[process_name] = feature
                    process = process_name_to_process.get(process_name)
                    if process and process.feature is None:
                        process.feature = feature

        # Step 5: Assign features_requested to orders (one Feature per cluster, deduplicated)
        for order, process_names in order_process_names.items():
            seen = set()
            features = []
            for name in process_names:
                feature = process_name_to_feature.get(name)
                if feature and id(feature) not in seen:
                    seen.add(id(feature))
                    features.append(feature)
            order.features_requested = features

    def update_model(self, _, process_executions_plan, state_model):
        pass
