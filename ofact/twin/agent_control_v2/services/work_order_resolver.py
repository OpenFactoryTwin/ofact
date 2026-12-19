# This file was developed with AI assistance.
"""This file is the Work Order Resolution service of the OrderAgent (Block 2).

It derives the Priority Chart (value added processes with their predecessors)
from the Feature Pool of an Order and caches it per product configuration, so
agents do not couple to the global StateModel.

Example:
    resolver = WorkOrderResolver(state_model)
    resolver.activate()  # used by OrderAgents of this simulation run
    priority_chart = resolver.resolve(order)
"""

# This file was developed with AI assistance.

# Imports Part 1: Standard Imports
import hashlib
from typing import ClassVar, Optional

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.twin.state_model.entities import StationaryResource
from ofact.twin.state_model.sales import Order, Feature
from ofact.twin.state_model.processes import WorkOrder, ValueAddedProcess
from ofact.twin.agent_control_v2.utils.messaging_models import (
    ValueAddedProcessNode,
    PriorityChart,
)
from ofact.helpers import setup_dual_logger

# setup
logging = setup_dual_logger()  # get (or setup) logger


class WorkOrderResolutionError(Exception):
    """Features of an Order cannot be derived into value added processes."""

    def __init__(self, features: list[Feature]) -> None:
        self.features = features
        names = ", ".join(sorted(f.name for f in features))
        super().__init__(f"no value added process for feature(s): {names}")


class WorkOrderResolver:
    """
    Caches and serves flattened Priority Charts per product configuration.
    """

    _active: ClassVar[Optional["WorkOrderResolver"]] = None

    def activate(self) -> None:
        """Make this resolver the one OrderAgents of this simulation run use."""
        WorkOrderResolver._active = self

    @classmethod
    def active(cls) -> "WorkOrderResolver":
        """Return the active resolver.

        Raises:
            RuntimeError: if no resolver was activated.
        """
        if cls._active is None:
            raise RuntimeError(
                "No WorkOrderResolver activated (call resolver.activate())"
            )
        return cls._active

    @classmethod
    def deactivate(cls) -> None:
        """Forget the active resolver (end of a simulation run or a test)."""
        cls._active = None

    def resolve(self, order: Order) -> PriorityChart:
        """Return the Priority Chart of the Order's product configuration.

        Features with ``is_not_chosen_option`` (e.g. "no print") need no value added
        process; the Order marks them as done for every order (also when the
        configuration is cached).

        Raises:
            WorkOrderResolutionError: if a chosen feature has no value added process.
        """
        return self.get_priority_chart(self.get_product_configuration_id(order))

    def __init__(self, state_model):
        """
        Initialize the WorkOrderResolver with access to the DigitalTwin State-Model.
        Note: A Configuration does NOT include any customer or other order-specific data!
        :param state_model: Reference to the DigitalTwin's state model provides feature_process_mapper
        """
        self.priority_charts: dict[
            str, PriorityChart
        ] = {}  # Priority Chart per product configuration
        self.state_model = state_model
        logging.debug("WorkOrderResolver initialized")

    @classmethod
    def _get_product_configuration_id(cls, product_configuration: list[Feature]) -> str:
        """
        Returns a unique id for a product configuration(list of features) by sorting and hashing them.
        unique: even with 10^12 configs it has a probability of 10^45:1 to return the same hash for different configs.
        :param product_configuration: list of Feature objects that describe the product.
        :return: hash value for the configuration of features
        """
        # Create a deterministic representation of a feature list.
        # Maybe use Feature.id and FeatureCluster.id instead of names,
        #  if they are not guaranteed to be unique combinations. (sorting probably still okay etc.?)
        canonical = "|".join(
            sorted(f.feature_cluster.name + ":" + f.name for f in product_configuration)
        )
        # return its hash-value
        return hashlib.sha256(canonical.encode()).hexdigest()

    def _get_vap_nodes(
        self, features_needing_value_added_processes: list[Feature]
    ) -> dict[int, ValueAddedProcessNode]:
        """
        Transform a SalesOrder's features into a flattened, deduplicated VAP dependency graph.

        Extracts all ValueAddedProcesses required by the SalesOrder's features,
        filters their predecessors and successors to only those relevant for this product configuration,
        and aggregates duplicate VAPs by counting their quantity_required.

        :param features_needing_value_added_processes: chosen features of the order
        :return: Dictionary mapping VAP identification -> ValueAddedProcessNode with deduplicated entries,
                 quantity tracking, and filtered dependencies (predecessors/successors)
        """
        feature_process_mapper = self.state_model.get_feature_process_mapper()
        # get VAPs for each Feature
        feats_vaps_required: dict[Feature, dict[int, list[ValueAddedProcess]]] = (
            WorkOrder.convert_features_to_value_added_processes_requested(
                features_needing_value_added_processes, feature_process_mapper
            )
        )
        not_derivable = [
            feature
            for feature, vap_dict in feats_vaps_required.items()
            if not any(vap_dict.values())
        ]
        if not_derivable:
            raise WorkOrderResolutionError(not_derivable)
        # ignore the features and build plain VAP-List
        vaps_required = [
            vap
            for feature, vap_dict in feats_vaps_required.items()
            for _, vap_list in vap_dict.items()
            for vap in vap_list
        ]

        # set of all vap.identifications used for this product configuration
        valid_ids = {vap.identification for vap in vaps_required}

        # transform ValueAddedProcesses -> Flat representation
        aggregated: dict[int, ValueAddedProcessNode] = {}
        for vap in vaps_required:
            if vap.identification not in aggregated:
                aggregated[vap.identification] = ValueAddedProcessNode(
                    id=vap.identification,
                    name=vap.name,
                    quantity_required=1,
                    quantity_executed=0,
                    predecessors=[
                        p.identification
                        for tup in vap.predecessors
                        for p in tup
                        if p.identification in valid_ids
                    ],  # maybe set instead of list?
                    successors=[],  # derived from the predecessors below (ADR 0030)
                )
            else:
                aggregated[vap.identification].quantity_required += 1
        # successors as the inverse of the predecessors: model successor lists may be
        # inconsistent and are not used by the WorkOrder either
        for node in aggregated.values():
            for predecessor_id in node.predecessors:
                successors = aggregated[predecessor_id].successors
                if node.id not in successors:
                    successors.append(node.id)

        return aggregated

    def work_order(self, order: Order) -> WorkOrder:
        """StateModel WorkOrder of the Order's chosen features (ADR 0030).

        It decides which ValueAddedProcesses are possible (predecessors only,
        alternatives per tuple) and completes them with their ProcessExecutions.
        """
        if getattr(self, "_feature_process_mapper", None) is None:
            self._feature_process_mapper = self.state_model.get_feature_process_mapper()
        requested = WorkOrder.convert_features_to_value_added_processes_requested(
            order.get_features_with_value_added_processes(),
            self._feature_process_mapper,
        )
        return WorkOrder(
            value_added_processes_completed={},
            value_added_processes_requested=requested,
            order=order,
        )

    def final_destination_ids(self, order: Order) -> list[int]:
        """Resources where the Order's last VAPs can end: the destination of its release (ADR 0064).

        Read without changing the Order (not chosen features stay requested) and cached
        per product configuration.

        Args:
            order: the Order to release.

        Returns:
            Identifications of the stationary resources, sorted; empty if the
            configuration cannot be resolved.
        """
        chosen = [f for f in order.features_requested if not f.is_not_chosen_option]
        configuration_id = self._get_product_configuration_id(chosen)
        cache = self.__dict__.setdefault("_final_destinations", {})
        if configuration_id in cache:
            return cache[configuration_id]
        chart = self.priority_charts.get(configuration_id)
        try:
            nodes = chart.vaps if chart is not None else self._get_vap_nodes(chosen)
        except WorkOrderResolutionError:
            nodes = {}
        if nodes and getattr(self, "_vaps_by_id", None) is None:
            self._vaps_by_id = {
                p.identification: p
                for p in self.state_model.get_value_added_processes()
            }
        destinations = set()
        for node in nodes.values():
            process = self._vaps_by_id.get(node.id) if not node.successors else None
            if process is None:
                continue
            destinations.update(
                d.identification
                for d in process.get_possible_destinations()
                if isinstance(d, StationaryResource)
            )
        cache[configuration_id] = sorted(destinations)
        return cache[configuration_id]

    def get_product_configuration_id(self, sales_order: Order) -> str:
        """
        Fetches a unique configuration-identifier for a given sales order, which is used to query the service for
         a connected Priority Chart (APC).
        Internally it looks up if an APC was already created for the feature-list of the sales order.
        If not it determines the Priority Chart and stores it using the returned identifier.
        :param sales_order: Order containing the feature-list, that describes the product.
        :return: unique configuration-identifier.
        """
        # only chosen features count; not chosen options are marked done on the order
        chosen_features = sales_order.get_features_with_value_added_processes()
        product_config = self._get_product_configuration_id(chosen_features)
        if product_config not in self.priority_charts:
            # generate blueprint from sales order
            vap_nodes = self._get_vap_nodes(chosen_features)
            priority_chart = PriorityChart(
                product_configuration_id=product_config, vaps=vap_nodes
            )
            self.priority_charts[product_config] = priority_chart
            logging.debug(
                f"new configuration #{product_config} generated for sales order #{sales_order.identification}"
            )
        return product_config

    def get_priority_chart(self, configuration_identifier: str) -> PriorityChart | None:
        """
        :param configuration_identifier: Value used in agent-communication to refer to a specific product configuration.
        :return: Priority Chart for the given configuration-identifier. None if not found.
        """
        if configuration_identifier in self.priority_charts:
            logging.debug(f"Fetched Priority Chart for {configuration_identifier}")
            return self.priority_charts[configuration_identifier]
        else:
            logging.error(
                f"Unknown configuration_identifier '{configuration_identifier}'"
            )
            return None
