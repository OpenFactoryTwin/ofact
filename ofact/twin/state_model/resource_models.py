# This file was developed with AI assistance.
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

Contains resource-specific models that describe the behavior of stationary and non-stationary resources.

The module follows the same Controller/Model pattern established in process_models.py and processes.py:
each model (DTModel subclass) holds the probability distributions and domain logic,
while the corresponding controller (ProcessController subclass) manages the lifecycle and exposes
the model to the rest of the system.

Classes:
    ResourceFailureModel: Describes the failure behavior of a resource via MTTF and MTTR distributions
    ResourceFailureController: Manages the ResourceFailureModel and tracks the failure lifecycle

ToDo Planned / Future Classes:
    MaintenanceModel: Describes planned (preventive) maintenance intervals for a stationary resource,
        complementing the reactive failure behavior of ResourceFailureModel
    MaintenanceController: Manages the MaintenanceModel and triggers maintenance events in the simulation
ToDo
    DegradationModel: Describes the wear and degradation of a resource over time,
        potentially reducing efficiency (analogous to _efficiency in StationaryResource)
    DegradationController: Manages the DegradationModel and applies degradation effects to the resource
ToDo
    EnergyModel: Describes the energy consumption, capacity and charging behavior of an ActiveMovingResource,
        replacing the current primitive attributes (energy_consumption, energy_capacity, energy_level)
    EnergyController: Manages the EnergyModel and tracks the energy lifecycle of the resource
ToDo
    SpeedModel: Describes the speed behavior of an ActiveMovingResource as a ProbabilityDistribution,
        replacing the current primitive speed attribute to align with the efficiency pattern of StationaryResource
    SpeedController: Manages the SpeedModel and exposes speed sampling to the process lead time calculation

@contact persons: Christian Schwede & Adrian Freiter
@last update: 10.07.2026
"""

# Imports Part 1: Standard Imports
from __future__ import annotations

from typing import TYPE_CHECKING, Optional
from datetime import datetime, timedelta

# Imports Part 2: PIP Imports

# Imports Part 3: Project Imports
from ofact.twin.state_model.probabilities import ProbabilityDistribution
from ofact.twin.state_model.dt_models import DTModel, StaticModelController

if TYPE_CHECKING:
    pass


class ResourceFailureModel(DTModel):
    """
    Describes the failure behavior of a stationary resource.

    The model is parameterized by two key reliability distributions:
    - Mean Time To Failure (MTTF): expected operating time between consecutive failures
    - Mean Time To Repair (MTTR): expected duration to restore the resource after a failure

    Both are represented as ProbabilityDistribution instances to allow stochastic behavior.
    """

    def __init__(
        self,
        mean_time_to_failure: ProbabilityDistribution,
        mean_time_to_repair: ProbabilityDistribution,
        is_re_trainable: bool = False,
        identification: Optional[int] = None,
        external_identifications: Optional[dict[object, list[object]]] = None,
        domain_specific_attributes: Optional[dict[str, Optional[object]]] = None,
    ):
        """
        Parameters
        ----------
        mean_time_to_failure: probability distribution representing the operating time until the next failure (MTTF)
        mean_time_to_repair: probability distribution representing the time required to repair the resource (MTTR)
        is_re_trainable: whether the model supports re-training from new observations
        identification: optional unique identifier; auto-generated if not provided
        external_identifications: mapper for external system identifiers
        domain_specific_attributes: optional domain-specific attribute extensions
        """
        DTModel.__init__(
            self,
            is_re_trainable=is_re_trainable,
            identification=identification,
            external_identifications=external_identifications,
            domain_specific_attributes=domain_specific_attributes,
        )

        # distribution used to sample the operating time until the next failure
        self._mean_time_to_failure: ProbabilityDistribution = mean_time_to_failure
        # distribution used to sample the repair duration after a failure
        self._mean_time_to_repair: ProbabilityDistribution = mean_time_to_repair

    def get_time_to_next_failure(self) -> float:
        """
        Sample the time (in seconds) until the next failure occurs.

        Should be called at initialization and after each completed repair cycle
        to determine the next failure point.

        Returns
        -------
        float: sampled operating time until next failure based on the MTTF distribution
        """
        return self._mean_time_to_failure.get_random_number()

    @property
    def mean_time_to_failure(self) -> ProbabilityDistribution:
        """Distribution of the operating time to the next failure (MTTF) in seconds."""
        return self._mean_time_to_failure

    @property
    def mean_time_to_repair(self) -> ProbabilityDistribution:
        """Distribution of the repair duration (MTTR) in seconds."""
        return self._mean_time_to_repair

    def get_expected_repair_duration(self) -> float:
        """Return the expected repair duration in seconds (mean of the MTTR distribution).

        Returns:
            The expected value of the repair duration distribution.
        """
        return self._mean_time_to_repair.get_expected_value()

    def get_repair_duration(self) -> float:
        """
        Sample the repair duration (in seconds) after a failure has occurred.

        Should be called when a failure is triggered to determine how long
        the resource will be unavailable.

        Returns
        -------
        float: sampled repair time based on the MTTR distribution
        """
        return self._mean_time_to_repair.get_random_number()

    def copy(self):
        """Copy the object with the same identification."""
        resource_failure_model_copy = super(ResourceFailureModel, self).copy()
        resource_failure_model_copy._mean_time_to_failure = (
            self._mean_time_to_failure.copy()
        )
        resource_failure_model_copy._mean_time_to_repair = (
            self._mean_time_to_repair.copy()
        )
        return resource_failure_model_copy

    def __str__(self):
        return (
            f"ResourceFailureModel with ID '{self.identification}'; "
            f"MTTF: '{self._mean_time_to_failure}', MTTR: '{self._mean_time_to_repair}'"
        )


class ResourceFailureController(StaticModelController):
    """
    Controls the failure and repair lifecycle of a stationary resource.

    The controller manages two phases of the resource lifecycle:
    - Operating phase: the resource works until _time_to_next_failure elapses
    - Repair phase: after a failure, the resource is unavailable for _repair_duration seconds

    Lifecycle:
        Initialization
            → _time_to_next_failure sampled from MTTF distribution

        Resource operates ...
            → failure occurs → get_repair_duration() to determine downtime

        Repair completes
            → resample_time_to_next_failure() called to re-enter the operating phase

        Resource operates again ...
    """

    def __init__(
        self,
        resource_failure_model: ResourceFailureModel,
        identification: Optional[int] = None,
        external_identifications: Optional[dict[object, list[object]]] = None,
        domain_specific_attributes: Optional[dict[str, Optional[object]]] = None,
    ):
        """
        Parameters
        ----------
        resource_failure_model: the underlying failure model providing MTTF and MTTR distributions
        identification: optional unique identifier; auto-generated if not provided
        external_identifications: mapper for external system identifiers
        domain_specific_attributes: optional domain-specific attribute extensions
        """
        super().__init__(
            identification=identification,
            external_identifications=external_identifications,
            domain_specific_attributes=domain_specific_attributes,
        )

        # the failure model holding MTTF and MTTR distributions
        self._resource_failure_model: ResourceFailureModel = resource_failure_model

        # sample the initial time until the first failure at controller creation
        self._time_to_next_failure: Optional[float] = None
        self._fc_state: str = "OPERATING"  # "OPERATING" | "REPAIRING"
        self._next_event_time: Optional[datetime] = None  # lazy-init at the first call

    def get_next_available_time(self, time_now: datetime) -> Optional[datetime]:
        """
        Fall A – Start Time Shift.
        Advances the failure/repair state machine to `time_now`.

        Returns
        -------
        datetime  – resource is in repair; returns repair completion time
        None      – resource is operating and available right now
        """
        # Lazy init: anchor failure timeline at first simulation call
        if self._next_event_time is None:
            if self._time_to_next_failure is not None:
                time_to_next_failure = self._time_to_next_failure
            else:
                time_to_next_failure = self.resample_time_to_next_failure()
            self._next_event_time = time_now + timedelta(seconds=time_to_next_failure)
            self._fc_state = "OPERATING"

        # Fast-forward through all completed failure/repair cycles up to time_now
        while self._next_event_time <= time_now:
            if self._fc_state == "OPERATING":
                self._next_event_time += timedelta(seconds=self.get_repair_duration())
                self._fc_state = "REPAIRING"
            else:  # REPAIRING → done
                self._next_event_time += timedelta(
                    seconds=self.resample_time_to_next_failure()
                )
                self._fc_state = "OPERATING"

        return self._next_event_time if self._fc_state == "REPAIRING" else None

    def get_repair_downtime_during_window(
        self, start_time: datetime, window_seconds: float
    ) -> float:
        """
        Fall B – Endzeitverlängerung.
        Simulates failures within [start_time, start_time + window_seconds].
        Must be called after get_next_available_time(start_time) returned None
        (i.e. resource is confirmed OPERATING at start_time).

        Advances the internal state machine as a side-effect.

        Returns
        -------
        float  – total repair downtime in seconds caused by failures during the window
        """
        total_repair_s = 0.0
        remaining_work = window_seconds
        current_time = start_time

        while remaining_work > 0 and self._fc_state == "OPERATING":
            time_to_failure = (self._next_event_time - current_time).total_seconds()

            if time_to_failure >= remaining_work:
                break  # no failure within the remaining work window

            # Failure occurs before work is finished
            remaining_work -= time_to_failure
            current_time = self._next_event_time

            repair_s = self.get_repair_duration()
            total_repair_s += repair_s

            # OPERATING → REPAIRING → OPERATING
            self._next_event_time = current_time + timedelta(seconds=repair_s)
            self._fc_state = "REPAIRING"
            current_time = self._next_event_time  # repair complete

            self._next_event_time = current_time + timedelta(
                seconds=self.resample_time_to_next_failure()
            )
            self._fc_state = "OPERATING"

        return total_repair_s

    def get_model(self) -> ResourceFailureModel:
        """Returns the underlying ResourceFailureModel."""
        return self._resource_failure_model

    def get_time_to_next_failure(self) -> float:
        """
        Returns the pre-sampled time (in seconds) until the next failure occurs.

        The value is set at initialization and re-sampled after each repair cycle
        via resample_time_to_next_failure().

        Returns
        -------
        float: pre-sampled time until next failure
        """
        if self._time_to_next_failure is None:
            return self.resample_time_to_next_failure()
        return self._time_to_next_failure

    def resample_time_to_next_failure(self) -> float:
        """
        Re-samples the time until the next failure after a repair has been completed.

        Should be called at the end of every repair cycle to restart the operating phase.

        Returns
        -------
        float: newly sampled time until the next failure
        """
        self._time_to_next_failure = (
            self._resource_failure_model.get_time_to_next_failure()
        )
        return self._time_to_next_failure

    def get_repair_duration(self) -> float:
        """
        Samples the repair duration (in seconds) from the MTTR distribution.

        Should be called when a failure occurs to determine the resource downtime.

        Returns
        -------
        float: sampled repair duration
        """
        return self._resource_failure_model.get_repair_duration()

    def copy(self):
        controller_copy = super(ResourceFailureController, self).copy()
        controller_copy._resource_failure_model = (
            controller_copy._resource_failure_model.copy()
        )
        controller_copy._time_to_next_failure = (
            controller_copy._resource_failure_model.get_time_to_next_failure()
        )
        controller_copy._fc_state = "OPERATING"
        controller_copy._next_event_time = None
        return controller_copy

    def __str__(self):
        return (
            f"ResourceFailureController with ID '{self.identification}'; "
            f"time_to_next_failure: '{self._time_to_next_failure}', "
            f"model: '{self._resource_failure_model}'"
        )
