# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the availability mode decision module of the static model update (ADR 0045).

It derives, per resource and deterministically, whether the characterized availability blocks
support a recurring weekday pattern (Week), concrete dated availability (Single) or no derivation
at all (skipped). Thresholds are constructor parameters so a project can calibrate them;
reviewed overrides from the availability artifact always win over the computed proposal.

Usage example:
    decision = AvailabilityModeDecision()
    mode = decision.decide(characteristics, override=overrides.get(resource.name))
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import yaml

from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
    load_availability_overrides,
)

MODE_WEEK = "Week"  # Settings-sheet spelling of the schedule file layout
MODE_SINGLE = "Single"
MODE_SKIPPED = "skipped"


class AvailabilityModeDecision:
    """Decides the availability mode per resource from its characteristics (ADR 0045).

    The first matching rule wins; a resource matching no rule is skipped entirely
    (no fallback schedule write — user decision 2026-11-26).

    Parameters
    ----------
    min_days_per_weekday: int
        Observed days required for every covered weekday before a recurring
        Week pattern may be derived. Default: 3 (ADR 0045; unvalidated proposal —
        calibrate with a multi-week dataset).
    max_dispersion_min: float
        Maximum start/end time-of-day standard deviation per covered weekday,
        in minutes. Default: 30 (ADR 0045; unvalidated proposal).
    min_week_jaccard: float
        Minimum mean week-over-week slot Jaccard per covered weekday.
        Default: 0.7 (ADR 0045; unvalidated proposal).
    min_observed_days_single: int
        Observed days required in total before concrete dated availability
        (Single) may be derived. Default: 5 (ADR 0045). Midnight-spanning
        blocks do not change the decision — the R-25 day-boundary split is the
        export's concern (E-026, T-0246).
    """

    def __init__(
        self,
        min_days_per_weekday: int = 3,
        max_dispersion_min: float = 30.0,
        min_week_jaccard: float = 0.7,
        min_observed_days_single: int = 5,
    ):
        self.min_days_per_weekday = min_days_per_weekday
        self.max_dispersion_min = max_dispersion_min
        self.min_week_jaccard = min_week_jaccard
        self.min_observed_days_single = min_observed_days_single

    def _is_week(self, characteristics: dict) -> bool:
        """Whether every covered weekday has enough, stable evidence for a pattern.

        A weekday with data must show the required observation count, computable
        dispersion inside the limit and computable stability inside the limit —
        missing evidence counts as unstable, not as pass.
        """
        days_per_weekday = characteristics.get("days_per_weekday") or {}
        covered = [weekday for weekday, count in days_per_weekday.items() if count > 0]
        if not covered:
            return False

        dispersion = characteristics.get("weekday_dispersion_min") or {}
        jaccard = characteristics.get("week_jaccard") or {}

        for weekday in covered:
            if days_per_weekday[weekday] < self.min_days_per_weekday:
                return False
            spread = dispersion.get(weekday)
            if spread is None:
                return False
            start_std = spread.get("start_std_min")
            end_std = spread.get("end_std_min")
            if start_std is None or end_std is None:
                return False
            if start_std > self.max_dispersion_min or end_std > self.max_dispersion_min:
                return False
            stability = jaccard.get(weekday)
            if stability is None or stability < self.min_week_jaccard:
                return False
        return True

    def _is_single(self, characteristics: dict) -> bool:
        return characteristics.get("observed_days", 0) >= self.min_observed_days_single

    def decide(self, characteristics: dict, override: str = None) -> str:
        """Return the availability mode for one resource.

        A reviewed override (mode string from the artifact) always wins over the
        computed proposal; anything but the known modes is ignored defensively.
        """
        if override in (MODE_WEEK, MODE_SINGLE):
            return override
        if self._is_week(characteristics):
            return MODE_WEEK
        if self._is_single(characteristics):
            return MODE_SINGLE
        return MODE_SKIPPED


def save_mode_proposals(
    path: Union[str, Path],
    proposals_by_resource: dict[str, dict],
) -> None:
    """Upsert per-resource mode proposals into the artifact.

    Existing proposals of other resources and other artifact sections (characteristics,
    reviewed overrides, reviewed_at) are preserved untouched (ADR 0041 mechanics).
    """
    artifact = load_availability_overrides(path)
    artifact.setdefault("proposal", {}).update(proposals_by_resource)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        yaml.safe_dump(artifact, file, sort_keys=False, allow_unicode=True)
