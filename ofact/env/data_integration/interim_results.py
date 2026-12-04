# ofact/env/data_integration/interim_results.py
# This file was developed with AI assistance.
"""
Central interim-result persistence for the data-integration pipeline.

Two use cases, deliberately separated by `file_format`:
  * "xlsx" / "csv"  → human inspection / debugging (default)
  * "parquet"       → machine-readable checkpoint (dtype-safe, resumable)
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Union
import hashlib

import pandas as pd

logger = logging.getLogger(__name__)


class InterimStage(str, Enum):
    """Pipeline stages whose output can be exported."""

    ADAPTER = "01_adapter"
    RAW_PREPROCESSING = "02_raw_preprocessing"
    STANDARDIZATION = "03_standardization"
    PREPROCESSING = "04_preprocessing"
    AGGREGATION = "05_aggregation"
    GROUPING_ANALYSIS = "06_grouping_analysis"

    @classmethod
    def from_string(cls, string: str) -> "InterimStage":
        return cls[string.upper()]


CHECKPOINT_SUBDIR = "_checkpoint"
MANIFEST_NAME = "manifest.json"

# Execution order — required for "all stages up to X" queries.
STAGE_ORDER: tuple = (
    InterimStage.ADAPTER,
    InterimStage.RAW_PREPROCESSING,
    InterimStage.STANDARDIZATION,
    InterimStage.PREPROCESSING,
    InterimStage.AGGREGATION,
    InterimStage.GROUPING_ANALYSIS,
)

ALL_STAGES: frozenset = frozenset(InterimStage)


def stages_upto(stage: InterimStage) -> tuple:
    """Return all stages from ADAPTER up to and including `stage`."""
    return STAGE_ORDER[: STAGE_ORDER.index(stage) + 1]


def mapper_fingerprint(source_modules) -> str:
    """Stable hash over all DataEntryMappings.

    Interim column names embed `identification`, which is auto-incremented from a
    class-level counter. A changed fingerprint means stored interim results are
    NOT compatible with the current configuration.
    """
    parts: list[str] = []
    for module in sorted(source_modules, key=lambda m: str(m.source_name)):
        for mapping in getattr(module, "data_entry_mapper", None) or []:
            parts.append(
                "|".join(
                    str(x)
                    for x in (
                        module.source_name,
                        mapping.external_name,
                        mapping.get_new_column_name(),
                        mapping.identification,
                        mapping.reference_identification,
                        mapping.state_model_class,
                        mapping.state_model_attribute,
                        mapping.handling,
                    )
                )
            )
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:12]


def _restore_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Re-cast time/date columns — safety net for csv/xlsx round-trips."""
    for column in [c for c in df.columns if "time" in str(c) or "date" in str(c)]:
        df[column] = pd.to_datetime(df[column], errors="coerce")
    return df


# ── InterimResultsConfig: new fields ─────────────────────────────────────────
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
        """Accept bool (backwards compatible), None or a ready-made config."""
        if isinstance(value, cls):
            return value
        return cls(enabled=bool(value), **overrides)


_SHEET_INVALID = re.compile(r"[\[\]:*?/\\']")
_FILE_INVALID = re.compile(r"[^A-Za-z0-9_.-]+")


def _sheet_name(name: str) -> str:
    return _SHEET_INVALID.sub("_", str(name))[:31] or "sheet"


def _file_name(name: str) -> str:
    return _FILE_INVALID.sub("_", str(name))


class InterimResultWriter:
    """Writes (and reads back) interim DataFrames per stage and source."""

    def __init__(self, config=None) -> None:
        self.config = InterimResultsConfig.from_flag(config)
        self._run_dir: Optional[Path] = (
            Path(self.config.run_dir) if self.config.run_dir else None
        )
        self._run_context: dict = {}

    def set_run_context(self, **context) -> None:
        """Run-level metadata stored in the manifest (pipeline type, datetimes, …)."""
        self._run_context.update({k: v for k, v in context.items() if v is not None})

    @property
    def run_dir(self) -> Optional[Path]:
        return self._run_dir

    def _checkpoint_dir(self) -> Path:
        path = self._dir() / CHECKPOINT_SUBDIR
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ── state ────────────────────────────────────────────────────────────────
    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def enable(self, enabled: bool = True) -> None:
        self.config.enabled = enabled

    def _active(self, stage: InterimStage) -> bool:
        return self.config.enabled and stage in self.config.stages

    def _dir(self) -> Path:
        if self._run_dir is None:
            base = Path(self.config.base_path)
            if self.config.run_subfolder:
                base = base / datetime.now().strftime("%Y%m%d_%H%M%S")
            base.mkdir(parents=True, exist_ok=True)
            self._run_dir = base
        return self._run_dir

    # ── write ────────────────────────────────────────────────────────────────
    def write(
        self,
        stage: InterimStage,
        source_name: str,
        df: pd.DataFrame,
        meta: Optional[dict] = None,
    ) -> Optional[Path]:
        """Write a single source DataFrame for the given stage."""
        if not self._active(stage) or df is None:
            return None
        return self.write_many(
            stage, {source_name: df}, meta={source_name: meta} if meta else None
        )

    def write_many(
        self,
        stage: InterimStage,
        dfs: dict[str, pd.DataFrame],
        meta: Optional[dict] = None,
    ) -> Optional[Path]:
        """Write all sources of one stage (xlsx: into one workbook by default)."""
        if not self._active(stage) or not dfs:
            return None

        target_dir = self._dir()
        fmt = self.config.file_format.lower()
        last_path: Optional[Path] = None

        if fmt == "xlsx" and self.config.single_workbook_per_stage:
            last_path = target_dir / f"{stage.value}.xlsx"
            with pd.ExcelWriter(last_path, engine="openpyxl") as writer:
                for source_name, df in dfs.items():
                    self._prepare(df).to_excel(
                        writer, sheet_name=_sheet_name(source_name), index=False
                    )
        else:
            for source_name, df in dfs.items():
                stem = f"{stage.value}__{_file_name(source_name)}"
                if fmt == "csv":
                    last_path = target_dir / f"{stem}.csv"
                    self._prepare(df).to_csv(last_path, index=False)
                elif fmt == "parquet":
                    last_path = target_dir / f"{stem}.parquet"
                    df.to_parquet(last_path, index=False)  # no dtype loss
                else:
                    last_path = target_dir / f"{stem}.xlsx"
                    self._prepare(df).to_excel(last_path, index=False)

        for source_name, payload in (meta or {}).items():
            if payload:
                meta_path = (
                    target_dir / f"{stage.value}__{_file_name(source_name)}__meta.json"
                )
                meta_path.write_text(
                    json.dumps(payload, indent=2, default=str), encoding="utf-8"
                )

        if self.config.checkpoint:
            self._write_checkpoints(stage, dfs)
        self._update_manifest(stage, dfs)
        logger.info(
            "[Interim] %s → %s (%d source(s))", stage.value, last_path, len(dfs)
        )

        return last_path

    # ── read (for the "resume" use case) ─────────────────────────────────────
    def read(self, stage: InterimStage, source_name: str) -> Optional[pd.DataFrame]:
        target_dir = self._dir()
        fmt = self.config.file_format.lower()
        stem = f"{stage.value}__{_file_name(source_name)}"

        if fmt == "parquet" and (target_dir / f"{stem}.parquet").exists():
            return pd.read_parquet(target_dir / f"{stem}.parquet")
        if fmt == "csv" and (target_dir / f"{stem}.csv").exists():
            return pd.read_csv(target_dir / f"{stem}.csv")
        workbook = target_dir / f"{stage.value}.xlsx"
        if workbook.exists():
            return pd.read_excel(workbook, sheet_name=_sheet_name(source_name))
        single = target_dir / f"{stem}.xlsx"
        return pd.read_excel(single) if single.exists() else None

    def read_meta(self, stage: InterimStage, source_name: str) -> Optional[dict]:
        path = self._dir() / f"{stage.value}__{_file_name(source_name)}__meta.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    # ── helper ───────────────────────────────────────────────────────────────
    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Make a DataFrame Excel-safe (tz-naive datetimes, row limit)."""
        out = df.head(self.config.max_rows) if self.config.max_rows else df
        out = out.copy()
        for column in out.columns:
            series = out[column]
            if isinstance(series.dtype, pd.DatetimeTZDtype):
                out[column] = series.dt.tz_localize(None)
        return out

    def _write_checkpoints(
        self, stage: InterimStage, dfs: dict[str, pd.DataFrame]
    ) -> None:
        """Write a dtype-preserving copy used by `InterimResultReader`."""
        target_dir = self._checkpoint_dir()
        for source_name, df in dfs.items():
            stem = f"{stage.value}__{_file_name(source_name)}"
            if self.config.checkpoint_format == "parquet":
                try:
                    df.to_parquet(target_dir / f"{stem}.parquet")
                    continue
                except Exception as exc:
                    # Mixed-dtype object columns are common after standardization.
                    logger.warning(
                        "[Interim] Parquet failed for %s (%s) — "
                        "falling back to pickle.",
                        stem,
                        exc,
                    )
            df.to_pickle(target_dir / f"{stem}.pkl")

    def _update_manifest(
        self, stage: InterimStage, dfs: dict[str, pd.DataFrame]
    ) -> None:
        manifest_path = self._dir() / MANIFEST_NAME
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else {"stages": {}}
        )
        manifest.update(self._run_context)
        manifest.setdefault("created", datetime.now().isoformat(timespec="seconds"))
        manifest["file_format"] = self.config.file_format
        manifest["checkpoint_format"] = (
            self.config.checkpoint_format if self.config.checkpoint else None
        )
        manifest["stages"][stage.value] = {
            "sources": list(dfs.keys()),
            "rows": {name: int(len(df)) for name, df in dfs.items()},
            "written": datetime.now().isoformat(timespec="seconds"),
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )


# ── InterimResultReader — the resume counterpart ──────────────────────────────
class InterimResultReader:
    """Reads interim results of one run back into memory.

    Example: reader = InterimResultReader.latest(project_path / "data/interim")
             dfs    = reader.read_all(InterimStage.STANDARDIZATION)
    """

    def __init__(
        self, run_dir: Union[str, Path], restore_datetimes: bool = True
    ) -> None:
        self.run_dir = Path(run_dir)
        if not self.run_dir.is_dir():
            raise FileNotFoundError(f"Interim run directory not found: {self.run_dir}")
        self.restore_datetimes = restore_datetimes
        self.manifest: dict = self._read_manifest()

    @classmethod
    def latest(cls, base_path: Union[str, Path], **kwargs) -> "InterimResultReader":
        """Resolve `base_path` itself or its most recent run subfolder."""
        base = Path(base_path)
        if (base / MANIFEST_NAME).exists():
            return cls(base, **kwargs)
        candidates = sorted(
            (p for p in base.glob("*") if (p / MANIFEST_NAME).exists()),
            key=lambda p: p.stat().st_mtime,
        )
        if not candidates:
            raise FileNotFoundError(f"No interim run with a manifest under {base}")
        return cls(candidates[-1], **kwargs)

    def _read_manifest(self) -> dict:
        path = self.run_dir / MANIFEST_NAME
        return (
            json.loads(path.read_text(encoding="utf-8"))
            if path.exists()
            else {"stages": {}}
        )

    @property
    def fingerprint(self) -> Optional[str]:
        return self.manifest.get("mapper_fingerprint")

    def available_stages(self) -> list[InterimStage]:
        stored = self.manifest.get("stages", {})
        return [stage for stage in STAGE_ORDER if stage.value in stored]

    def source_names(self, stage: InterimStage) -> list[str]:
        return list(
            self.manifest.get("stages", {}).get(stage.value, {}).get("sources", [])
        )

    def read(self, stage: InterimStage, source_name: str) -> Optional[pd.DataFrame]:
        """Checkpoint first (dtype-safe), then the human-readable exports."""
        stem = f"{stage.value}__{_file_name(source_name)}"
        checkpoint = self.run_dir / CHECKPOINT_SUBDIR
        for path, loader in (
            (checkpoint / f"{stem}.parquet", pd.read_parquet),
            (checkpoint / f"{stem}.pkl", pd.read_pickle),
            (self.run_dir / f"{stem}.parquet", pd.read_parquet),
            (self.run_dir / f"{stem}.csv", pd.read_csv),
            (self.run_dir / f"{stem}.xlsx", pd.read_excel),
        ):
            if path.exists():
                return self._post(loader(path))

        workbook = self.run_dir / f"{stage.value}.xlsx"
        if workbook.exists():
            return self._post(
                pd.read_excel(workbook, sheet_name=_sheet_name(source_name))
            )
        return None

    def read_all(self, stage: InterimStage) -> dict[str, pd.DataFrame]:
        result = {}
        for source_name in self.source_names(stage):
            df = self.read(stage, source_name)
            if df is not None:
                result[source_name] = df
        return result

    def read_meta(self, stage: InterimStage, source_name: str) -> Optional[dict]:
        path = self.run_dir / f"{stage.value}__{_file_name(source_name)}__meta.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def _post(self, df: pd.DataFrame) -> pd.DataFrame:
        return _restore_datetimes(df) if self.restore_datetimes else df
