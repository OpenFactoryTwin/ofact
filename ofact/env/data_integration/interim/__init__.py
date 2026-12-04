# data_integration/interim/__init__.py
"""Interim-result persistence for the data-integration pipeline.

Example: from ofact.env.data_integration.interim import InterimStage, InterimResultWriter
"""

from ofact.env.data_integration.interim.config import InterimResultsConfig
from ofact.env.data_integration.interim.fingerprint import mapper_fingerprint
from ofact.env.data_integration.interim.stages import (
    ALL_STAGES,
    STAGE_ORDER,
    InterimStage,
    stages_after,
    stages_upto,
)
from ofact.env.data_integration.interim.store import (
    InterimResultReader,
    InterimResultWriter,
)

__all__ = [
    "ALL_STAGES",
    "STAGE_ORDER",
    "InterimStage",
    "stages_after",
    "stages_upto",
    "InterimResultsConfig",
    "InterimResultReader",
    "InterimResultWriter",
    "mapper_fingerprint",
]
