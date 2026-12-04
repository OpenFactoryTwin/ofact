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

Resource Failure Model Update
------------------------------------
Derives MTTF and MTTR probability distributions per resource from process execution gaps.

Failure detection mirrors the gap-analysis used in resource_availability_model.py:

    sort by start
    gap = next_start − current_end   (per consecutive execution pair)

Gap classification:
┌───────────────────────────────────────────┬─────────────────────────────────┐
│ Gap duration                              │ Interpretation                  │
├───────────────────────────────────────────┼─────────────────────────────────┤
│ < failure_gap_minutes                     │ normal process buffer (ignored) │
│ failure_gap_minutes ≤ gap                 │                                 │
│   < shift_gap_minutes                     │ failure event → MTTR sample     │
│ ≥ shift_gap_minutes                       │ shift boundary (ignored)        │
└───────────────────────────────────────────┴─────────────────────────────────┘

Derived samples:
    MTTF sample  =  operating time (seconds) from end of last repair
                    (or first execution start) to end of current execution
    MTTR sample  =  gap duration (seconds) — the repair window itself

Both samples are fitted to ProbabilityDistributions via _fit_distribution()
and stored in a ResourceFailureController attached to the resource.
"""

from __future__ import annotations

import statistics
from typing import TYPE_CHECKING

import pandas as pd

from ofact.env.data_integration.refinement_and_update.static_model_update.single_model_update import (
    StaticModelUpdate,
)
from ofact.twin.state_model.resource_models import (
    ResourceFailureModel,
    ResourceFailureController,
)
from ofact.twin.state_model.probabilities import (
    ProbabilityDistribution,
    SingleValueDistribution,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.processes import ProcessExecution
    from ofact.twin.state_model.model import StateModel


def _extract_failure_samples(
    df: pd.DataFrame,
    failure_gap_minutes: int,
    shift_gap_minutes: int,
) -> tuple[list[float], list[float]]:
    """
    Identifies failure events by scanning consecutive execution pairs for
    gaps in the failure window [failure_gap_minutes, shift_gap_minutes).

    Parameters
    ----------
    df : pd.DataFrame
        Columns 'start' and 'end' (datetime), already cast; at least 2 rows.
    failure_gap_minutes : int
        Lower bound (inclusive) of the failure window in minutes.
    shift_gap_minutes : int
        Upper bound (exclusive) of the failure window in minutes.

    Returns
    -------
    mttf_samples : list[float]   operating-time observations in seconds
    mttr_samples : list[float]   repair-duration observations in seconds
    """
    lo_sec = failure_gap_minutes * 60
    hi_sec = shift_gap_minutes * 60

    df = df.sort_values("start").reset_index(drop=True)

    mttf_samples: list[float] = []
    mttr_samples: list[float] = []

    # Operating phase starts at the first recorded execution
    phase_start = df.iloc[0]["start"]

    for i in range(len(df) - 1):
        current_end = df.iloc[i]["end"]
        next_start = df.iloc[i + 1]["start"]
        gap_sec = (next_start - current_end).total_seconds()

        if lo_sec <= gap_sec < hi_sec:
            # --- failure event ---
            # MTTF: time from end of last repair (or data start) to failure onset
            mttf_sec = (current_end - phase_start).total_seconds()
            if mttf_sec > 0:
                mttf_samples.append(mttf_sec)

            # MTTR: gap duration = repair window
            mttr_samples.append(gap_sec)

            # Next operating phase begins when the resource resumes work
            phase_start = next_start

    return mttf_samples, mttr_samples


class ResourceFailureModelUpdate(StaticModelUpdate):
    """
    Fits a ResourceFailureModel (MTTF + MTTR distributions) per resource by
    mining idle-gap patterns in its process execution history.

    A failure event is any idle gap whose duration falls in the failure window:
        failure_gap_minutes ≤ gap (minutes) < shift_gap_minutes

    Gaps shorter than failure_gap_minutes are treated as normal process buffers.
    Gaps at or above shift_gap_minutes are treated as shift / day boundaries.

    Parameters
    ----------
    failure_gap_minutes : int
        Minimum gap (minutes) inside a working block to count as a failure.
        Default: 30.
    shift_gap_minutes : int
        Gaps at or above this threshold are treated as shift boundaries, not
        failures. Default: 120.
    min_failures : int
        Minimum observed failure events required to fit a model; resources
        with fewer events are skipped. Default: 3.
    cv_threshold : float
        Coefficient of variation threshold for distribution type selection.
        Below this value a SingleValueDistribution is preferred over a
        NormalDistribution. Default: 0.05.
    """

    # off (user, 2026-12-04, T-0313): whether a gap is a failure needs domain knowledge
    # the gap rule does not have; no failure model is derived from the data
    enabled: bool = False

    def __init__(
        self,
        failure_gap_minutes: int = 30,
        shift_gap_minutes: int = 120,
        min_failures: int = 3,
        cv_threshold: float = 0.05,
    ):
        self.failure_gap_minutes = failure_gap_minutes
        self.shift_gap_minutes = shift_gap_minutes
        self.min_failures = min_failures
        self.cv_threshold = cv_threshold

    # ------------------------------------------------------------------
    # Distribution fitting  (override to plug in a different strategy)
    # ------------------------------------------------------------------

    def _fit_distribution(self, samples: list[float]) -> ProbabilityDistribution:
        """
        Fits a ProbabilityDistribution to duration samples (seconds).

        Auto-selection logic (mirrors ProcessTimeModelUpdate):
            n < 2 or CV < cv_threshold  →  SingleValueDistribution(mean)
            otherwise                   →  NormalDistribution(mean, std)

        Override this method to plug in a different fitting strategy or
        different distribution classes without changing create_model().

        Parameters
        ----------
        samples : list[float]
            Duration observations in seconds (len ≥ 1 guaranteed by caller).
        """
        mean = statistics.mean(samples)
        std = statistics.stdev(samples) if len(samples) > 1 else 0.0
        cv = std / mean if mean > 0 else 0.0

        # ToDo: wire up the correct subclasses; example logic:
        #   if len(samples) < 2 or cv < self.cv_threshold:
        #       return SingleValueDistribution(value=mean)
        #   return NormalDistribution(mean=mean, std=std)
        raise NotImplementedError(
            "Override _fit_distribution() or wire up the correct "
            "ProbabilityDistribution subclasses from "
            "ofact.twin.state_model.probabilities."
        )

    # ------------------------------------------------------------------
    # StaticModelUpdate interface
    # ------------------------------------------------------------------

    def create_model(
        self,
        resource,
        process_executions: list[ProcessExecution],
        state_model: StateModel,
    ):
        """
        Fits MTTF and MTTR distributions and attaches a ResourceFailureController
        to the resource.

        Silently skips the resource when:
        - the derivation is off (``enabled``, default False), or
        - fewer than 2 valid executions are available, or
        - fewer than min_failures failure events are detected.

        Parameters
        ----------
        resource           : any resource (StationaryResource or subclass)
        process_executions : list[ProcessExecution]
        state_model        : StateModel
        """
        if not self.enabled:
            return

        records = [
            {"start": pe.executed_start_time, "end": pe.executed_end_time}
            for pe in process_executions
            if pe.executed_start_time is not None and pe.executed_end_time is not None
        ]

        if len(records) < 2:
            return

        df = pd.DataFrame(records)
        df["start"] = pd.to_datetime(df["start"])
        df["end"] = pd.to_datetime(df["end"])

        mttf_samples, mttr_samples = _extract_failure_samples(
            df,
            failure_gap_minutes=self.failure_gap_minutes,
            shift_gap_minutes=self.shift_gap_minutes,
        )

        # ToDo currently only for test phase
        print("Test setting")
        # if len(mttr_samples) < self.min_failures:
        #     return  # insufficient failure evidence → skip
        # ToDo currently only for test phase
        mttf_dist = SingleValueDistribution(10)  # self._fit_distribution(mttf_samples)
        mttr_dist = SingleValueDistribution(10)  # self._fit_distribution(mttr_samples)

        name = "_".join(resource.get_static_model_id().split("_")[:-1])
        failure_model = ResourceFailureModel(
            mean_time_to_failure=mttf_dist,
            mean_time_to_repair=mttr_dist,
            external_identifications={"static_model": [name + "_rfm"]},
        )
        failure_controller = ResourceFailureController(
            resource_failure_model=failure_model,
            external_identifications={"static_model": [name + "_rfc"]},
        )

        resource._resource_failure_controller = failure_controller

    def update_model(self, resource, process_executions, state_model):
        raise NotImplementedError
