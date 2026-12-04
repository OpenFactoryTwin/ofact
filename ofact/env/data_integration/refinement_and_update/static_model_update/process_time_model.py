# Process Time Model Update
#
# This program and the accompanying materials are made available under the
# terms of the Apache License, Version 2.0 which is available at
# https://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations
# under the License.
#
# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the Process Time Model update of the static model update.

It selects and fits statistical Process Time Models (SingleValue,
NormalDistribution, AdvancedModel) from observed process execution data and —
with a review artifact path wired in — freezes its decisions per Process into
that artifact and applies reviewed overrides (ADR 0048).

Usage example:
    from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model import (
        ProcessTimeModelUpdate,
    )
    update = ProcessTimeModelUpdate(review_overrides_path=artifact_path)
    update.create_model(process=process, process_executions=executions,
                        state_model=state_model)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd

from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model_review import (
    load_process_time_model_overrides,
    save_model_proposals,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.single_model_update import (
    ProcessSubModelUpdate,
)
from ofact.twin.state_model.entities import NonStationaryResource
from ofact.twin.state_model.process_models import (
    SimpleNormalDistributedProcessTimeModel,
    _get_distance,
    _get_lead_time_factor,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.processes import Process, ProcessExecution
    from ofact.twin.state_model.model import StateModel


def _drive_factor(process_execution: ProcessExecution) -> float:
    """Return the factor the simulation applies to the time of a free drive (T-0310).

    The time model multiplies the time by distance / speed when a moving main resource
    drives between two different positions. A measured drive is divided by the same
    factor, so the simulation reproduces the measured time on the measured route and
    scales it for other distances. Handling (origin or destination is a moving resource
    or a conveyor belt) and distance 0 keep the factor 1: the time is learned as is.

    Args:
        process_execution: The measured Process Execution.

    Returns:
        The factor, 1.0 if the execution is no free drive.
    """
    main_resource = process_execution.main_resource
    origin = process_execution.origin
    destination = process_execution.destination
    if not isinstance(main_resource, NonStationaryResource):
        return 1.0
    if origin is None or destination is None:
        return 1.0
    # handling has no distance (see _get_distance)
    if _get_distance(origin, destination, main_resource) <= 0:
        return 1.0
    factor = _get_lead_time_factor(
        process_execution.process, main_resource, origin, destination, expectation=True
    )
    return factor if factor > 0 else 1.0


def _jarque_bera_test(data: np.ndarray) -> float:
    """
    Jarque-Bera normality test.
    Returns p-value > 0.05 → likely normal distribution.
    """
    n = len(data)
    s = pd.Series(data)
    skewness = s.skew()
    kurtosis = s.kurtosis()  # excess kurtosis (normal = 0)

    jb_stat = (n / 6) * (skewness**2 + (kurtosis**2) / 4)
    p_value = np.exp(-jb_stat / 2)  # chi² approximation with df=2
    return float(p_value)


def select_model_type(process_times: list[float]) -> str:
    """
    Automatically selects the best-fitting model type for the given process times.

    Rules:
        n < 10 or CV < 0.05  → SingleValue
        Jarque-Bera p > 0.05 → NormalDistribution
        else                 → AdvancedModel
    """
    n = len(process_times)
    arr = np.array(process_times)

    if n < 10:
        return "SingleValue"

    cv = np.std(arr) / (np.mean(arr) + 1e-9)
    if cv < 0.05:
        return "SingleValue"

    p_value = _jarque_bera_test(arr)
    if p_value > 0.05:
        return "NormalDistribution"

    return "AdvancedModel"


def _check_strong_outliers(process_times: list[float], threshold: float = 3.5) -> dict:
    """
    Detects strong outliers via Modified Z-Score (MAD-based).
    More robust than standard Z-Score for non-normal data.

    threshold: 3.5 recommended by Iglewicz & Hoaglin (1993).

    Returns dict with: has_strong_outliers, outlier_ratio, outliers, modified_z_scores.
    """
    arr = np.array(process_times)
    median = np.median(arr)
    mad = np.median(np.abs(arr - median))

    if mad == 0:
        return {
            "has_strong_outliers": False,
            "outlier_ratio": 0.0,
            "outliers": [],
            "modified_z_scores": np.zeros(len(arr)),
        }

    modified_z_scores = 0.6745 * (arr - median) / mad
    outlier_mask = np.abs(modified_z_scores) > threshold

    return {
        "has_strong_outliers": bool(np.any(outlier_mask)),
        "outlier_ratio": round(float(np.sum(outlier_mask) / len(arr)), 4),
        "outliers": arr[outlier_mask].tolist(),
        "modified_z_scores": modified_z_scores,
    }


def _clean_outliers(float_list: list[float]) -> list[float]:
    """Removes outliers using the IQR method (Tukey fences: Q1/Q3 ± 1.5 * IQR)."""
    q1 = np.percentile(float_list, 25)
    q3 = np.percentile(float_list, 75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    return [x for x in float_list if lower_bound <= x <= upper_bound]


# a dominant value: this share of the times lies within the band around the median
# (user, 2026-12-04, T-0321, ADR 0057)
DOMINANCE_BAND = 0.05
DOMINANCE_SHARE = 0.9


def dominant_times(
    process_times: list[float], band: float = DOMINANCE_BAND
) -> tuple[list[float], list[float]]:
    """Split the process times into those near the median and the others.

    Args:
        process_times: The measured process times.
        band: Relative half width of the band around the median (0.05 = ±5 %).

    Returns:
        The times within the band and the others (outliers), each in input order.

    Usage example:
        near, outliers = dominant_times([420.0] * 9 + [3120.0])
    """
    if not process_times:
        return [], []
    median = float(np.median(process_times))
    tolerance = abs(median) * band
    near = [t for t in process_times if abs(t - median) <= tolerance]
    others = [t for t in process_times if abs(t - median) > tolerance]
    return near, others


def _fitted_parameters(model_type: str, process_times: list[float]) -> dict:
    """The parameters fitted for a model type from the observed process times.

    SingleValue and the AdvancedModel fallback share the arithmetic mean;
    NormalDistribution is fitted with (μ, σ).
    """
    arr = np.asarray(process_times, dtype=float)
    if model_type == "NormalDistribution":
        return {
            "mue": round(float(np.mean(arr)), 6),
            "sigma": round(float(np.std(arr)), 6),
        }
    return {"value": round(float(np.mean(arr)), 6)}


class ProcessTimeModelUpdate(ProcessSubModelUpdate):
    """
    Creates and updates process time models from historical execution data.

    Args:
        model_type: Fixed model type, or None for automatic selection.
        outlier_handling: If True, applies IQR-based cleaning before fitting.
        review_overrides_path: Artifact path beside the pipeline spec (ADR
            0046); when given, the computed proposal is frozen into the
            artifact per Process and reviewed overrides win over it.
    """

    DISTRIBUTION_TYPES = ["SingleValue", "NormalDistribution", "AdvancedModel"]

    def __init__(
        self,
        model_type: Optional[str] = None,
        outlier_handling: Optional[bool] = True,
        review_overrides_path=None,
        dominance_band: float = DOMINANCE_BAND,
        dominance_share: float = DOMINANCE_SHARE,
    ):
        self.model_type: Optional[str] = model_type
        self.outlier_handling: Optional[bool] = outlier_handling
        self.review_overrides_path = review_overrides_path
        self.dominance_band: float = dominance_band
        self.dominance_share: float = dominance_share

    def create_model(
        self,
        process: Process,
        process_executions: list[ProcessExecution],
        state_model: StateModel,
    ):
        """
        Extracts process times, checks for outliers, selects and fits a model.

        With a review artifact path wired in (ADR 0048), the selection
        (model type, fitted parameters, evidence) is frozen into the artifact
        first; a reviewed override of this Process then wins over the proposal.

        Raises:
            NotImplementedError: If an unsupported model_type is specified.
        """
        # free drives are learned per distance unit (T-0310), everything else in seconds
        measured = [
            (
                process_execution.get_process_lead_time(),
                _drive_factor(process_execution),
            )
            for process_execution in process_executions
            if process_execution.get_process_lead_time() > 0
        ]
        process_times = [lead_time / factor for lead_time, factor in measured]
        unit = (
            "s per distance / speed"
            if any(factor != 1.0 for _, factor in measured)
            else None
        )

        if not process_times:
            print(
                f"No valid process times found for process '{process.name}'. Skipping update."
            )
            return

        # Warn if strong outliers are present before cleaning
        outlier_info = _check_strong_outliers(process_times)
        if outlier_info["has_strong_outliers"]:
            print(
                f"⚠ Strong outliers detected in '{process.name}': "
                f"{outlier_info['outlier_ratio'] * 100:.1f}% of samples "
                f"→ {outlier_info['outliers']}"
            )

        # a dominant value makes SingleValue; the others are reported, not fitted
        # (ADR 0057); an explicit model type wins
        near, dominance_outliers = dominant_times(process_times, self.dominance_band)
        dominant = not self.model_type and len(near) >= self.dominance_share * len(
            process_times
        )
        if dominant:
            process_times = near
        elif self.outlier_handling:
            dominance_outliers = []
            process_times = _clean_outliers(process_times)
        else:
            dominance_outliers = []

        if not process_times:
            print(
                f"No process times remaining after outlier cleaning for '{process.name}'. Skipping update."
            )
            return

        if dominant:
            model_type = "SingleValue"
        else:
            model_type = (
                self.model_type if self.model_type else select_model_type(process_times)
            )

        review_override = None
        if self.review_overrides_path:
            review_override = self._freeze_and_load_review_override(
                process,
                model_type,
                process_times,
                outlier_info["outlier_ratio"],
                unit=unit,
                dominance_outliers=dominance_outliers,
            )
            if review_override:
                reviewed_type = self._override_model_type(review_override)
                if reviewed_type:
                    model_type = reviewed_type
                print(
                    f"Reviewed process time model for process '{process.name}': "
                    f"'{model_type}' (ADR 0048)."
                )

        print(f"Model type '{model_type}' is chosen for process '{process.name}'.")

        if model_type == "SingleValue":
            self._set_single_value_model(process, process_times, review_override)
        elif model_type == "NormalDistribution":
            self._set_normal_distribution_model(process, process_times, review_override)
        elif model_type == "AdvancedModel":
            self._set_advanced_model(
                process, state_model, process_times, review_override
            )
        else:
            raise NotImplementedError(f"Model type '{model_type}' is not supported.")

    def update_model(
        self,
        process: Process,
        process_executions: list[ProcessExecution],
        state_model: StateModel,
    ):
        """To be implemented for incremental / online model updates."""
        raise NotImplementedError

    def _freeze_and_load_review_override(
        self,
        process: Process,
        proposed_type: str,
        process_times: list[float],
        outlier_ratio: float,
        unit: Optional[str] = None,
        dominance_outliers: Optional[list[float]] = None,
    ) -> Optional[dict]:
        """Freeze this Process's proposal into the artifact (ADR 0048).

        A unit is stated only for times learned per distance (T-0310). Times left
        out by the dominant value rule are listed as outliers (ADR 0057).

        Returns the reviewed override entry of this Process, if one exists.
        """
        evidence = {
            "executions": len(process_times),
            "mean": round(float(np.mean(process_times)), 3),
            "std": round(float(np.std(process_times)), 3),
            "min": round(float(np.min(process_times)), 3),
            "max": round(float(np.max(process_times)), 3),
            "outlier_ratio": outlier_ratio,
        }
        if unit:
            evidence["unit"] = unit
        if dominance_outliers:
            evidence["outliers"] = sorted(
                round(float(t), 3) for t in dominance_outliers
            )
        save_model_proposals(
            self.review_overrides_path,
            {
                process.name: {
                    "model_type": proposed_type,
                    "parameters": _fitted_parameters(proposed_type, process_times),
                    "evidence": evidence,
                }
            },
        )
        artifact = load_process_time_model_overrides(self.review_overrides_path)
        override = (artifact.get("overrides") or {}).get(process.name)
        if isinstance(override, dict) and override:
            return override
        return None

    @staticmethod
    def _override_model_type(review_override: dict) -> Optional[str]:
        """Reviewed model type of an override entry, if one is set."""
        if not isinstance(review_override, dict):
            return None
        model_type = review_override.get("model_type")
        return model_type if isinstance(model_type, str) else None

    def _set_single_value_model(
        self, process: Process, process_times: list[float], review_override=None
    ):
        """Sets the process time model to the arithmetic mean of process_times."""
        reviewed_parameters = (
            review_override.get("parameters") if review_override else None
        ) or {}
        if "value" in reviewed_parameters:
            single_value = float(reviewed_parameters["value"])
        else:
            try:
                single_value = (sum(process_times) + 1e-9) / (len(process_times) + 1e-9)
            except Exception:
                single_value = 0

        process_time_model = process.lead_time_controller.process_time_model
        process_time_model.value = single_value

    def _set_normal_distribution_model(
        self, process: Process, process_times: list[float], review_override=None
    ):
        """Fits a normal distribution (μ, σ) to process_times."""
        arr = np.array(process_times)

        reviewed_parameters = (
            review_override.get("parameters") if review_override else None
        ) or {}
        mue = float(reviewed_parameters.get("mue", float(np.mean(arr))))
        sigma = float(reviewed_parameters.get("sigma", float(np.std(arr))))
        old_external_identifications = (
            process.lead_time_controller.process_time_model.external_identifications
        )
        process.lead_time_controller.process_time_model = (
            SimpleNormalDistributedProcessTimeModel(
                mue=mue,
                sigma=sigma,
                external_identifications=old_external_identifications,
            )
        )

    def _set_advanced_model(
        self,
        process: Process,
        state_model: StateModel,
        process_times: list[float],
        review_override=None,
    ):
        """ToDo: Implement KDE or feature-based ML model (e.g. PyTorch MLP)."""
        self._set_single_value_model(process, process_times, review_override)
        print(
            "Warning: The process times indicate a more complex behavior than single value."
        )
