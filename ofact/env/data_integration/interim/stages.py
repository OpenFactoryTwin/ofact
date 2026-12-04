# data_integration/interim/stages.py
# This file was developed with AI assistance.
"""Pipeline stages whose output can be persisted as an interim result.

Example: stages_upto(InterimStage.STANDARDIZATION)
         -> (ADAPTER, RAW_PREPROCESSING, STANDARDIZATION)
"""

from __future__ import annotations

from enum import Enum


class InterimStage(str, Enum):
    ADAPTER = "01_adapter"
    RAW_PREPROCESSING = "02_raw_preprocessing"
    STANDARDIZATION = "03_standardization"
    PREPROCESSING = "04_preprocessing"
    AGGREGATION = "05_aggregation"
    OBJECT_COLLECTION = "06_object_collection"

    @classmethod
    def from_string(cls, string: str) -> "InterimStage":
        return cls[string.upper()]


STAGE_ORDER: tuple[InterimStage, ...] = (
    InterimStage.ADAPTER,
    InterimStage.RAW_PREPROCESSING,
    InterimStage.STANDARDIZATION,
    InterimStage.PREPROCESSING,
    InterimStage.AGGREGATION,
    InterimStage.OBJECT_COLLECTION,
)

ALL_STAGES: frozenset = frozenset(InterimStage)


def stages_upto(stage: InterimStage) -> tuple[InterimStage, ...]:
    """All stages from ADAPTER up to and including `stage`."""
    return STAGE_ORDER[: STAGE_ORDER.index(stage) + 1]


def stages_after(stage: InterimStage) -> tuple[InterimStage, ...]:
    """All stages strictly downstream of `stage` — used by resume."""
    return STAGE_ORDER[STAGE_ORDER.index(stage) + 1 :]
