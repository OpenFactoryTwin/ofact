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

Encapsulates all classes concerning the sales view of the digital twin model

Classes:
    Customer: Customer that buys products
    FeatureCluster: A product is described by Features organized in feature clusters
    Feature: Features of a product from a customer perspective (e.g., sport drive)
    Order: the concrete customer order that specifies the product class the features and the delivery date

@contact persons: Christian Schwede & Adrian Freiter
@last update: 14.05.2024
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from copy import copy
from datetime import datetime
from typing import TYPE_CHECKING, Optional, Union, Any

# Imports Part 2: PIP Imports
import numpy as np

# Imports Part 3: Project Imports
from ofact.twin.state_model.basic_elements import (
    DigitalTwinObject,
    DynamicDigitalTwinObject,
)
from ofact.twin.state_model.entities import EntityType, Part, PartType
from ofact.twin.state_model.helpers.helpers import convert_to_datetime
from ofact.twin.state_model.probabilities import SingleValueDistribution

if TYPE_CHECKING:
    from ofact.twin.state_model.probabilities import ProbabilityDistribution
    from ofact.twin.state_model.processes import ProcessExecution
else:
    # Fallback to keep runtime import safe; py2puml still sees the names
    ProbabilityDistribution = Any  # type: ignore
    ProcessExecution = Any  # type: ignore


class Customer(DigitalTwinObject):
    def __init__(
        self,
        name: str,
        location: Optional[str] = None,
        e_mail_address: Optional[str] = None,
        identification: Optional[int] = None,
        external_identifications: Optional[dict[object, list[object]]] = None,
        domain_specific_attributes: Optional[dict[str, Optional[object]]] = None,
    ):
        """
        Customers buy products.

        Parameters
        ----------
        name: Name of the customer
        location: location of the customer, may be used to consolidate products with the same location
        e_mail_address: e-mail address from the customer
        """
        super().__init__(
            identification=identification,
            external_identifications=external_identifications,
            domain_specific_attributes=domain_specific_attributes,
        )
        self.name: str = name
        self.location: Optional[str] = location
        self.e_mail_address: Optional[str] = e_mail_address

    def copy(self):
        customer_copy = super(Customer, self).copy()

        return customer_copy

    def completely_filled(self):
        not_completely_filled_attributes = []
        if self.identification is None:
            not_completely_filled_attributes.append("identification")
        if not isinstance(self.name, str):
            not_completely_filled_attributes.append("name")
        if not isinstance(self.location, str):
            not_completely_filled_attributes.append("location")
        if not isinstance(self.e_mail_address, str):
            not_completely_filled_attributes.append("e_mail_address")

        if not_completely_filled_attributes:
            completely_filled = False
        else:
            completely_filled = True
        return completely_filled, not_completely_filled_attributes

    def __str__(self):
        return (
            f"Customer with ID '{self.identification}' and name '{self.name}'; "
            f"'{self.location}', '{self.e_mail_address}'"
        )


class FeatureCluster(DigitalTwinObject):
    def __init__(
        self,
        name: str,
        product_class: Union[PartType, EntityType],
        identification: Optional[int] = None,
        external_identifications: Optional[dict[object, list[object]]] = None,
        domain_specific_attributes: Optional[dict[str, Optional[object]]] = None,
    ):
        """
        Feature cluster belongs to a product class and consists of mutually exclusive features.

        For each cluster of a product class, one feature has to be selected to specify
        the product.

        Parameters
        ----------
        name : str
            Name of the feature cluster.
        product_class : PartType or EntityType
            The entity type or part type of the (final) product this feature cluster
            belongs to. Since a digital twin can have multiple finalized products, the
            product class specifies to which finalized product this feature cluster belongs.
            This should not be set to a component of a product.
        identification : int, optional
            Unique identification number for the feature cluster.
        external_identifications : dict[object, list[object]], optional
            External identifications of the entity type in other systems.
        domain_specific_attributes : dict[str, object], optional
            Additional domain-specific attributes for the feature cluster.
        """

        super().__init__(
            identification=identification,
            external_identifications=external_identifications,
            domain_specific_attributes=domain_specific_attributes,
        )
        self.name: str = name
        self.product_class: Union[PartType, EntityType] = product_class

    def copy(self):
        feature_cluster_copy = super(FeatureCluster, self).copy()

        return feature_cluster_copy

    def __str__(self):
        return (
            f"FeatureCluster with ID '{self.identification}' and name '{self.name}'; "
            f"'{self.product_class}'"
        )


class Feature(DigitalTwinObject):
    def __init__(
        self,
        name: str,
        feature_cluster: FeatureCluster,
        price: Optional[float] = 0.0,
        selection_probability_distribution: ProbabilityDistribution = SingleValueDistribution(
            1
        ),
        is_not_chosen_option: bool = False,
        identification: Optional[int] = None,
        external_identifications: Optional[dict[object, list[object]]] = None,
        domain_specific_attributes: Optional[dict[str, Optional[object]]] = None,
    ):
        """
        Feature is a selectable feature for a product class in an order.

        Parameters
        ----------
        name : str
            Name of the feature.
        feature_cluster : FeatureCluster
            The corresponding feature cluster this feature belongs to.
        price : float, optional
            The market price of the feature. The sum of all feature prices is the
            product price.
        selection_probability_distribution : ProbabilityDistribution, optional
            The probability distribution describing how likely the feature is chosen.
            For a product configurator, probabilities should sum to one over all possible
            features of a feature cluster.
            For a shopping basket, the probability represents how many customers are
            expected to select this feature.
        is_not_chosen_option : bool, optional
            True if the feature is not chosen (no process is associated with the feature).
        identification : int, optional
            Unique identification number for the feature.
        external_identifications : dict[object, list[object]], optional
            External identifications of the entity type in other systems.
        domain_specific_attributes : dict[str, object], optional
            Additional domain-specific attributes for the feature.
        """
        super().__init__(
            identification=identification,
            external_identifications=external_identifications,
            domain_specific_attributes=domain_specific_attributes,
        )
        self.name: str = name
        self.is_not_chosen_option: bool = is_not_chosen_option
        self.feature_cluster: FeatureCluster = feature_cluster
        self.price: Optional[float] = price
        self.selection_probability_distribution: ProbabilityDistribution = (
            selection_probability_distribution
        )

    def __str__(self):
        return (
            f"Feature with ID '{self.identification}' and name '{self.name}'; "
            f"'{self.is_not_chosen_option}', '{self.feature_cluster}', '{self.price}', "
            f"'{self.selection_probability_distribution}'"
        )

    def copy(self):
        feature_copy = super(Feature, self).copy()

        return feature_copy

    def get_expected_selection_probability(self):
        """
        Returns
        -------
        the expected selection probability from the selection_probability distribution,
        which is equal or higher as zero
        """
        expected_selection_probability = (
            self.selection_probability_distribution.get_expected_value()
        )
        return expected_selection_probability

    def get_selection_probability(self):
        """
        Returns
        -------
        a selection probability sampled from the selection_probability distribution,
        which is equal or higher as zero
        """
        selection_probability = (
            self.selection_probability_distribution.get_random_number()
        )
        selection_probability_non_negative = max(0, selection_probability)
        return selection_probability_non_negative

    def get_price(self) -> float:
        """Return a price value as float (None is converted to 0)"""
        if self.price is not None:
            price = self.price
        else:
            price = 0
        return price


class Order(DynamicDigitalTwinObject):
    def __init__(
        self,
        identifier: Optional[str] = None,
        product_classes: list[Union[EntityType, PartType]] = None,
        features_requested: Optional[list[Feature]] = None,
        customer: Optional[Customer] = None,
        order_date: Optional[Union[int, datetime]] = None,
        release_date_planned: Optional[Union[int, datetime]] = None,
        release_date_actual: Optional[Union[int, datetime]] = None,
        start_time_planned: Optional[Union[int, datetime]] = None,
        start_time_actual: Optional[Union[int, datetime]] = None,
        end_time_planned: Optional[Union[int, datetime]] = None,
        end_time_actual: Optional[Union[int, datetime]] = None,
        delivery_date_requested: Optional[Union[int, datetime]] = None,
        delivery_date_planned: Optional[Union[int, datetime]] = None,
        delivery_date_actual: Optional[Union[int, datetime]] = None,
        urgent: Optional[int] = None,
        features_completed: Optional[list[Feature]] = None,
        products: list[Part] = None,
        price: Optional[float] = 0,
        identification: Optional[int] = None,
        process_execution: Optional[ProcessExecution] = None,
        current_time: datetime = datetime(1970, 1, 1),
        external_identifications: Optional[dict[object, list[object]]] = None,
        domain_specific_attributes: Optional[dict[str, Optional[object]]] = None,
    ):
        """
        (Sales-)Order is an order from a customer.

        The order object is associated with a specific product (part), specified by the
        product_class (entity_type/part_type). Several datetime values describe the
        chronological progress of the order.

        Parameters
        ----------
        identifier : str, optional
            External identifier for the order (human-readable, e.g., order ID for the
            analytics dashboard).
        product_classes : list of EntityType or PartType, optional
            List of part or entity types that specify the products processed by the order.
            Usually only one product_class per order, but can be multiple for stocking orders.
        features_requested : list of Feature, optional
            Features requested by the customer (one per each feature cluster).
        customer : Customer, optional
            Customer who bought the product.
        order_date : int or datetime, optional
            Datetime when the product was ordered.
        release_date_planned : int or datetime, optional
            Planned datetime when the order should be released to process.
        release_date_actual : int or datetime, optional
            Actual datetime when the order was released to process.
        start_time_planned : int or datetime, optional
            Planned datetime when the order should be started to process.
        start_time_actual : int or datetime, optional
            Actual datetime when the order started to process.
        end_time_planned : int or datetime, optional
            Planned datetime when the order should be finished.
        end_time_actual : int or datetime, optional
            Actual datetime when the order finished.
        delivery_date_requested : int or datetime, optional
            Requested delivery date from the customer (should match planned if possible).
        delivery_date_planned : int or datetime, optional
            Planned delivery date.
        delivery_date_actual : int or datetime, optional
            Actual delivery date.
        urgent : int, optional
            Urgency flag (0: not urgent; 1: urgent; >1: more urgent).
        features_completed : list of Feature, optional
            Features of the requested features that have already been completed in production.
        products : list of Part, optional
            List of physical products as concrete parts. Usually one product per order,
            but can be multiple for stocking orders.
        price : float, optional
            Market price of the order; sum of all feature prices is the product price.
        identification : int, optional
            Internal identification for the digital twin model.
        process_execution : ProcessExecution, optional
            Process execution associated with the order.
        current_time : datetime, optional
            Current time (default: 1970-01-01).
        external_identifications : dict[object, list[object]], optional
            External identifications of the order in other systems.
        domain_specific_attributes : dict[str, object], optional
            Additional domain-specific attributes for the order.

        Notes
        -----
        The attribute `feature_process_execution_match` matches process_executions with
        the features of the order. Process_executions not directly mapped to a feature
        are mapped to the feature ``None``. This allows determining the progress of the
        order in a more detailed way.
        """
        if features_completed is None:
            features_completed = []
        self.features_completed: list[Feature] = features_completed

        super().__init__(
            identification=identification,
            process_execution=process_execution,
            current_time=current_time,
            external_identifications=external_identifications,
            domain_specific_attributes=domain_specific_attributes,
        )
        self.identifier = identifier

        if product_classes is None:
            product_classes = []
        self.product_classes: list[Union[EntityType, PartType]] = product_classes

        if features_requested is None:
            features_requested = []
        self.features_requested: list[Feature] = features_requested

        self.price: Optional[float] = price

        if not isinstance(customer, Customer):
            customer = None
        self.customer: Optional[Customer] = customer

        if products is None:
            products = []
        self.products: list[Part] = products

        self.urgent: Optional[int] = urgent

        # order progress timeline
        # order date
        if isinstance(order_date, str):
            order_date = convert_to_datetime(order_date)
        self.order_date: Optional[int | datetime] = order_date

        # release date
        if isinstance(release_date_planned, str):
            release_date_planned = convert_to_datetime(release_date_planned)
        self.release_date_planned: Optional[int | datetime] = release_date_planned

        if isinstance(release_date_actual, str):
            release_date_actual = convert_to_datetime(release_date_actual)
        self.release_date_actual: Optional[int | datetime] = release_date_actual

        # start time
        if isinstance(start_time_planned, str):
            start_time_planned = convert_to_datetime(start_time_planned)
        self.start_time_planned: Optional[int | datetime] = start_time_planned

        # Note: actual should be derivable from the first process execution
        # should be set when the first process_execution is completed
        if isinstance(start_time_actual, str):
            start_time_actual = convert_to_datetime(start_time_actual)
        self.start_time_actual: Optional[int | datetime] = start_time_actual

        # end time
        if isinstance(end_time_planned, str):
            end_time_planned = convert_to_datetime(end_time_planned)
        self.end_time_planned: Optional[int | datetime] = end_time_planned

        # Note: actual should be derivable from the last process execution
        # should be set when all features are completed
        if isinstance(end_time_actual, str):
            end_time_actual = convert_to_datetime(end_time_actual)
        self.end_time_actual: Optional[int | datetime] = end_time_actual

        # delivery date
        if isinstance(delivery_date_requested, str):
            delivery_date_requested = convert_to_datetime(delivery_date_requested)
        self.delivery_date_requested: Optional[int | datetime] = delivery_date_requested

        if isinstance(delivery_date_planned, str):
            delivery_date_planned = convert_to_datetime(delivery_date_planned)
        self.delivery_date_planned: Optional[int | datetime] = delivery_date_planned

        if isinstance(delivery_date_actual, str):
            delivery_date_actual = convert_to_datetime(delivery_date_actual)
        self.delivery_date_actual: Optional[int | datetime] = delivery_date_actual

        # run time variable
        self.feature_process_execution_match: dict[Feature, list[ProcessExecution]] = {}

    def __str__(self):
        return (
            f"Order with ID '{self.identification}' from customer '{self.get_customer_name()}'; "
            f"'{self.price}', '{self.get_product_names()}', '{self.get_product_class_names()}', "
            f"'{self.get_feature_requested_names()}', '{self.get_feature_completed_names()}', "
            f"'{self.order_date}', '{self.release_date_actual}', '{self.delivery_date_requested}', "
            f"'{self.delivery_date_planned}', '{self.delivery_date_actual}', '{self.urgent}', "
            f"'{self.feature_process_execution_match}'"
        )

    def copy(self):
        order_copy: Order = super(Order, self).copy()
        order_copy.features_completed = order_copy.features_completed.copy()
        order_copy.features_requested = order_copy.features_requested.copy()
        order_copy.feature_process_execution_match = (
            order_copy.feature_process_execution_match.copy()
        )

        return order_copy

    def get_identifier(self):
        return self.identifier

    def get_progress_status(self):
        """
        Determine the status information according to the progress of the order
        Based on the available order datetime (release date / delivery date) and the features
        (requested and completed)
        """
        number_features_requested = len(self.features_completed)
        number_features_completed = len(self.features_completed)

        if self.delivery_date_actual:
            progress_status = 100

        elif not number_features_completed:
            if self.release_date_actual:
                # case: order started, but no features finished - providing small progress of max 1 %
                progress_of_one_feature = int(100 / (number_features_requested * 2))
                progress_status = min(1, progress_of_one_feature)

            else:
                progress_status = 0

        else:
            progress_status = (number_features_completed + 1e-9) / (
                number_features_requested + number_features_completed + 1e-9
            )

        return progress_status

    def get_feature_requested_names(self):
        return [feature.name for feature in self.features_requested]

    def get_feature_completed_names(self):
        feature_completed_names = [feature.name for feature in self.features_completed]
        return feature_completed_names

    def get_product_names(self):
        """Names of the products already processed in the order"""
        product_names = [product.name for product in self.products]

        return product_names

    def get_customer_name(self):
        if self.customer is not None:
            customer_name = self.customer.name
        else:
            customer_name = None
        return customer_name

    def get_product_class_names(self):
        """Names of the product classes to be processed in the order"""
        product_class_names = [
            product_class.name for product_class in self.product_classes
        ]

        return product_class_names

    def get_value_added_process_executions(self):
        """Returns the value_added_process_executions associated with the order"""

        process_executions_dict = self.feature_process_execution_match.copy()
        if None in process_executions_dict:
            process_executions_dict.pop(None)
        value_added_process_executions_nested = list(process_executions_dict.values())
        value_added_process_executions_completed = [
            process_execution
            for process_execution_lst in value_added_process_executions_nested
            for process_execution in process_execution_lst
        ]

        return value_added_process_executions_completed

    def get_process_executions(self):
        """Returns the process_executions associated with the order"""
        process_executions_nested = list(self.feature_process_execution_match.values())
        process_executions_completed = [
            process_execution
            for process_execution_lst in process_executions_nested
            for process_execution in process_execution_lst
        ]

        return process_executions_completed

    def get_sorted_process_executions(self):
        """Sort the process executions according their time stamps (executed start time stamp)"""
        process_executions = self.get_process_executions()

        process_executions_sorted = sorted(
            process_executions,
            key=lambda process_execution: (
                process_execution.executed_start_time,
                process_execution.get_process_lead_time(),
            ),
        )

        return process_executions_sorted

    def get_features_with_value_added_processes(self):
        """
        Get the features of the order that need to be completed through value added processes.
        The other features are marked as done.
        """

        features_with_value_added_processes = [
            feature
            for feature in self.features_requested
            if not feature.is_not_chosen_option
        ]
        features_without_value_added_processes = [
            feature
            for feature in self.features_requested
            if feature.is_not_chosen_option
        ]

        self.mark_features_without_value_added_processes_as_done(
            features_without_value_added_processes
        )

        return features_with_value_added_processes

    def release(self, release_date_actual: Optional[datetime] = None):
        """
        Release the order.
        Tasks: Set the release date of the order

        Parameters
        ----------
        release_date_actual: The release date of the order
        """
        if release_date_actual is None:
            release_date_actual = datetime.now()

        self.release_date_actual = release_date_actual

    def complete(self, delivery_date_actual: Optional[datetime] = None):
        """
        Complete the order.
        Tasks: Set the delivery date actual of the order

        Parameters
        ----------
        delivery_date_actual: The delivery date actual of the order
        """
        if self.features_requested:
            print(
                f"Warning: The order {self.identifier} is completed, but not all features have been completed"
            )

        if delivery_date_actual is None:
            delivery_date_actual = datetime.now()

        self.end_time_actual = (
            delivery_date_actual  # ToDo: is the differentiation relevant?
        )
        self.delivery_date_actual = delivery_date_actual

    def add_process_execution(self, process_execution: ProcessExecution):
        """Add a process_execution that is associated with the order"""
        self.feature_process_execution_match.setdefault(None, []).append(
            process_execution
        )

    def mark_features_without_value_added_processes_as_done(
        self, features_without_value_added_processes
    ):
        """
        Used to mark features in the current_order as done which do not need any value_added_process.
        For example, the features no_ring describes only that no ring is chosen.

        Parameters
        ----------
        features_without_value_added_processes: a list of features that did not have any value_added_processes
        """
        self.features_requested = [
            feature_requested
            for feature_requested in self.features_requested
            if feature_requested not in features_without_value_added_processes
        ]

    def remove_feature(self, feature: Feature):
        """
        Remove a feature from the features requested because, e.g.,
        the feature is detected as impossible to execute anymore (data source inconsistencies etc.)
        Parameters
        ----------
        feature: feature that should be removed from the features requested
        """

        if feature in self.features_requested:
            self.features_requested.remove(feature)

    def complete_feature(
        self,
        feature_completed: Feature,
        process_executions: Optional[list[ProcessExecution] | ProcessExecution] = None,
        sequence_already_ensured: bool = False,
    ):
        """
        Complete the feature based on all process_executions that are responsible for the feature completion

        Parameters
        ----------
        feature_completed: feature that should be marked as completed
        process_executions: process_executions that is responsible for the change
        sequence_already_ensured: used in the dynamic attributes for higher performance by assuming
        that the execution of the process is performed sequentially in a time chronological order
        """
        if process_executions is None:
            process_executions = []
        elif not isinstance(process_executions, list):
            process_executions = [process_executions]
        process_executions: list[ProcessExecution]

        feature_founded = [
            feature_requested
            for feature_requested in self.features_requested
            if feature_requested.identification == feature_completed.identification
        ]

        # exceptions
        if len(feature_founded) == 0 and not feature_completed.is_not_chosen_option:
            feature_already_completed = [
                feature
                for feature in self.features_completed
                if feature.identification == feature_completed.identification
            ]
            if not len(feature_already_completed) > 0:
                raise ValueError(
                    f"[{self.__class__.__name__}] complete_feature from the order '{self.identification}' "
                    f"/ '{self.external_identifications}' cannot be conducted "
                    f"because the feature '{feature_completed.name}' is not requested"
                )

        # complete feature
        self.features_requested.remove(feature_completed)
        # .append leads to a not understandable behavior
        # because copy is related to the list - the feature remains the same object
        self.features_completed = copy(self.features_completed) + [feature_completed]

        # update the dynamic attribute
        if process_executions:
            self.match_feature_process_executions(feature_completed, process_executions)
            # find the last process_execution
            last_process_execution_idx = np.argmax(
                [
                    process_execution.executed_end_time
                    for process_execution in process_executions
                ]
            )
            current_time = process_executions[
                last_process_execution_idx
            ].get_latest_available_time_stamp()
            self.update_attributes(
                process_execution=process_executions[last_process_execution_idx],
                current_time=current_time,
                features_completed=feature_completed,
                sequence_already_ensured=sequence_already_ensured,
                change_type="ADD",
            )

    def update_feature(
        self,
        feature: Feature,
        process_executions: Optional[list[ProcessExecution]] = None,
    ):
        """
        Complete the feature based on all process_executions that are responsible for the feature completion

        Parameters
        ----------
        feature: to the feature the process_executions are mapped
        process_executions: process_executions that are responsible for the change
        """
        if feature in self.features_requested or feature in self.features_completed:
            self.match_feature_process_executions(feature, process_executions)

    def get_release_date_from_process_executions(self):
        """
        Determine the release date based on the process executions (chronological first process execution)
        Note: this could be an incorrect if a process is executed before the order is released
        but give an insight if the "real" release date is not set.
        """
        order_process_executions = self.get_sorted_process_executions()
        if order_process_executions:
            # assuming that the first element in the process_executions has the earliest executed start time
            first_process_execution: ProcessExecution = order_process_executions[0]
            if first_process_execution.executed_start_time is not None:
                return first_process_execution.executed_start_time

        return None

    def get_delivery_date_actual_from_process_executions(self):
        """Determine the delivery_date_actual based on the process executions if no feature is requested anymore"""
        order_process_executions = self.get_sorted_process_executions()
        if order_process_executions and not self.features_requested:
            # assuming that the first element in the process_executions has the earliest executed start time
            first_process_execution: ProcessExecution = order_process_executions[0]
            if first_process_execution.executed_start_time is not None:
                return first_process_execution.executed_start_time

        return None

    def add_product(self, part: Part):
        """Add a part as product"""
        for product_class in self.product_classes:
            if part.entity_type.check_entity_type_match(product_class):
                self.products.append(part)
                return

        raise ValueError(
            f"[{self.__class__.__name__}] add_product cannot be conducted "
            f"because the part has a wrong entity_type"
        )

    def add_delivery_date_actual(self, delivery_date):
        """Add the delivery_date_actual"""
        # check if the order is already completed
        if not self.features_requested:
            self.delivery_date_actual = delivery_date
        else:
            raise ValueError(
                f"[{self.__class__.__name__}] add_delivery_date_actual cannot be conducted "
                f"because not all features_requested are executed"
            )

    def match_feature_process_executions(
        self, feature: Feature, process_executions: list[ProcessExecution]
    ):
        """Map a new process_execution to the feature (needed for the kpi calculation)"""
        # ToDo: the order request more than one equal feature - the assignment of the process_executions
        #  to the right feature is currently not implemented, which means: all process_executions
        #  of different features (which are equal) are mapped to the same feature
        if not self.feature_process_execution_match:
            if len(process_executions) > 1:
                process_execution = sorted(
                    process_executions,
                    key=lambda process_execution: process_execution.executed_start_time,
                )[0]
            else:
                process_execution = process_executions[0]
            self.start_time_actual = process_execution.executed_start_time

        self.feature_process_execution_match.setdefault(feature, []).extend(
            process_executions
        )

    def get_lead_time(self):
        if self.delivery_date_actual is None or self.release_date_actual is None:
            return None
        return self.delivery_date_actual - self.release_date_actual

    def get_reliability_status(self, current_time: Optional[datetime] = None):
        """
        Determine the reliability status of the order.

        Parameters
        ----------
        current_time: current time

        Returns
        -------
        bool: True means the order is reliable and False means the order is not reliable
        """
        if self.delivery_date_planned is None:
            return True
        elif self.delivery_date_actual is None:
            if current_time is not None:
                if current_time > self.delivery_date_planned:
                    return False
            return True
        elif self.delivery_date_actual > self.delivery_date_planned:
            return False
        return True

    def is_finished(self):
        return self.delivery_date_actual is not None

    def completely_filled(self) -> (bool, list):
        """
        Check if the Order object can be filled.
        It does not mean that the order object is filled, it can only review the minimum requirements
        Like orders should have at least one feature that should be completed and so on.
        It also doesn't determine if the order is completed/ end.
        """

        not_completely_filled_attributes = []
        if self.identification is None:
            not_completely_filled_attributes.append("identification")
        if not isinstance(self.customer, Customer):
            not_completely_filled_attributes.append("customer")
        if not isinstance(self.products, list):
            not_completely_filled_attributes.append("product")
        if not isinstance(self.product_classes, list):
            not_completely_filled_attributes.append("product_class")
        if not isinstance(self.price, float):
            not_completely_filled_attributes.append("price")
        if not isinstance(self.features_requested, list):
            not_completely_filled_attributes.append("features_requested")
        elif not self.features_requested:
            not_completely_filled_attributes.append("features_requested")
        if not isinstance(self.features_completed, list):
            not_completely_filled_attributes.append("features_completed")
        if not (
            isinstance(self.order_date, datetime) or isinstance(self.order_date, int)
        ):
            not_completely_filled_attributes.append("order_date")
        if not (
            isinstance(self.delivery_date_requested, datetime)
            or isinstance(self.delivery_date_requested, int)
        ):
            not_completely_filled_attributes.append("delivery_date_requested")
        if not (
            isinstance(self.delivery_date_planned, datetime)
            or isinstance(self.delivery_date_planned, int)
        ):
            not_completely_filled_attributes.append("delivery_date_planned")
        if not (
            isinstance(self.delivery_date_actual, datetime)
            or isinstance(self.delivery_date_actual, int)
        ):
            not_completely_filled_attributes.append("delivery_date_actual")

        if not_completely_filled_attributes:
            completely_filled = False
        else:
            completely_filled = True
        return completely_filled, not_completely_filled_attributes
