# data_integration/pipeline_type.py
"""Pipeline lifecycle mode — domain constant, independent of editor config.

Example: PipelineType.MODEL_GENERATION -> bootstrap a state model from event logs
"""

from __future__ import annotations

from enum import Enum


class PipelineType(Enum):
    MODEL_GENERATION = "Model Generation"
    DATA_INTEGRATION = "Data Integration"

    @classmethod
    def from_label(cls, label: str) -> "PipelineType":
        for member in cls:
            if label in (member.name, member.value):
                return member
        raise ValueError(f"Unknown pipeline type: {label!r}")
