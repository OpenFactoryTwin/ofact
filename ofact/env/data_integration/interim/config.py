# data_integration/interim/config.py
"""Export settings for interim pipeline results.

Two use cases, separated by `file_format` vs. `checkpoint_format`:
  * xlsx / csv → human inspection
  * parquet    → dtype-safe checkpoint for resume

Example: InterimResultsConfig.from_flag(True, base_path=project / "data/interim")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from ofact.env.data_integration.interim.stages import ALL_STAGES


@dataclass
class InterimResultsConfig:
    enabled: bool = False
    base_path: Union[str, Path] = Path("data/interim")
    file_format: str = "xlsx"
    stages: frozenset = ALL_STAGES
    single_workbook_per_stage: bool = True
    run_subfolder: bool = False
    max_rows: Optional[int] = None
    checkpoint: bool = False
    checkpoint_format: str = "parquet"
    run_dir: Optional[Union[str, Path]] = None

    @classmethod
    def from_flag(cls, value, **overrides) -> "InterimResultsConfig":
        """Accept a ready-made config, a bool or None (backwards compatible)."""
        if isinstance(value, cls):
            return value
        return cls(enabled=bool(value), **overrides)
