"""
Used by agents to retrieve flattened VAP dependency graphs without coupling to the global DigitalTwin State-Model.

Example:
    config_hash = provider.fetch_config_hash_by_sales_order(order)
    flat_apc = provider.fetch_flat_apc_by_product_class(config_hash)
"""

# Imports Part 1: Standard Imports
import hashlib
# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.twin.state_model.sales import Order, Feature
from ofact.twin.state_model.processes import WorkOrder, ValueAddedProcess
from ofact.twin.agent_control_v2.utils.messaging_models import FlatVAP, FlatAPC
from ofact.helpers import setup_dual_logger

# setup
logging = setup_dual_logger()  # get (or setup) logger


class ConfigurationProvider:
    """
    Caches and serves flattened Assembly-Priority-Charts per product configuration.
    """

    def __init__(self, state_model):
        """
        Initialize the ConfigurationProvider with access to the DigitalTwin State-Model.
        Note: A Configuration does NOT include any customer or other order-specific data!
        :param state_model: Reference to the DigitalTwin's state model provides feature_process_mapper
        """
        self.product_configurations: dict[
            str, FlatAPC
        ] = {}  # stores an Assembly-Priority-Chart (apc) per configuration
        self.state_model = state_model
        logging.debug("ConfigurationProvider initialized")

    @classmethod
    def _get_config_hash(cls, product_configuration: list[Feature]) -> str:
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

    def _get_flat_vaps(self, sales_order: Order) -> dict[int, FlatVAP]:
        """
        Transform a SalesOrder's features into a flattened, deduplicated VAP dependency graph.

        Extracts all ValueAddedProcesses required by the SalesOrder's features,
        filters their predecessors and successors to only those relevant for this product configuration,
        and aggregates duplicate VAPs by counting their quantity_required.

        :param sales_order: The incoming customer order containing feature requirements
        :return: Dictionary mapping VAP identification -> FlatVAP with deduplicated entries,
                 quantity tracking, and filtered dependencies (predecessors/successors)
        """
        feature_process_mapper = self.state_model.get_feature_process_mapper()
        # get only those features that need value added processing
        features_needing_value_added_processes = (
            sales_order.get_features_with_value_added_processes()
        )
        # get VAPs for each Feature
        feats_vaps_required: dict[Feature, dict[int, list[ValueAddedProcess]]] = (
            WorkOrder.convert_features_to_value_added_processes_requested(
                features_needing_value_added_processes, feature_process_mapper
            )
        )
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
        aggregated: dict[int, FlatVAP] = {}
        for vap in vaps_required:
            if vap.identification not in aggregated:
                aggregated[vap.identification] = FlatVAP(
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
                    successors=[
                        p.identification
                        for p in vap.successors
                        if p.identification in valid_ids
                    ],  # maybe set instead of list?
                )
            else:
                aggregated[vap.identification].quantity_required += 1

        return aggregated

    def fetch_config_hash_by_sales_order(self, sales_order: Order) -> str:
        """
        Fetches a unique configuration-identifier for a given sales order, which is used to query the service for
         a connected Assembly-Priority-Chart (APC).
        Internally it looks up if an APC was already created for the feature-list of the sales order.
        If not it determines the flat-apc and stores it using the returned identifier.
        :param sales_order: Order containing the feature-list, that describes the product.
        :return: unique configuration-identifier.
        """
        product_config = self._get_config_hash(sales_order.features_requested)
        if product_config not in self.product_configurations:
            # generate blueprint from sales order
            flat_vaps = self._get_flat_vaps(sales_order)
            flat_apc = FlatAPC(config_hash=product_config, vaps=flat_vaps)
            self.product_configurations[product_config] = flat_apc
            logging.debug(
                f"new configuration #{product_config} generated for sales order #{sales_order.identification}"
            )
        return product_config

    def fetch_flat_apc_by_product_class(
        self, configuration_identifier: str
    ) -> FlatAPC | None:
        """
        :param configuration_identifier: Value used in agent-communication to refer to a specific product configuration.
        :return: flat assembly-priority-chart for the given configuration-identifier. None if not found.
        """
        if configuration_identifier in self.product_configurations:
            logging.debug(f"Fetched flat-apc for {configuration_identifier}")
            return self.product_configurations[configuration_identifier]
        else:
            logging.error(
                f"Unknown configuration_identifier '{configuration_identifier}'"
            )
            return None
