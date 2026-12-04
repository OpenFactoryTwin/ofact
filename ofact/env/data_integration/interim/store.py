# data_integration/interim/store.py
"""Interim-result persistence: one writer, one reader, one path layout.

Writer writes, reader reads — the layout below is the single owner of all
file and sheet naming, so both sides cannot drift apart.

Example: writer.write_many(InterimStage.ADAPTER, {"ShopFloor": df})
         InterimResultReader.latest(base).read_all(InterimStage.ADAPTER)
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from ofact.env.data_integration.interim.config import InterimResultsConfig
from ofact.env.data_integration.interim.stages import STAGE_ORDER, InterimStage

logger = logging.getLogger(__name__)


class _InterimLayout:
    """Path and name conventions shared by writer and reader.

    Example: LAYOUT.stem(InterimStage.ADAPTER, "Shop Floor") -> "01_adapter__Shop_Floor"
    """

    MANIFEST_NAME = "manifest.json"
    CHECKPOINT_SUBDIR = "_checkpoint"

    _SHEET_INVALID = re.compile(r"[\[\]:*?/\\']")
    _FILE_INVALID = re.compile(r"[^A-Za-z0-9_.-]+")

    def sheet_name(self, source_name: str) -> str:
        return self._SHEET_INVALID.sub("_", str(source_name))[:31] or "sheet"

    def file_name(self, source_name: str) -> str:
        return self._FILE_INVALID.sub("_", str(source_name))

    def stem(self, stage: InterimStage, source_name: str) -> str:
        return f"{stage.value}__{self.file_name(source_name)}"

    def workbook(self, run_dir: Path, stage: InterimStage) -> Path:
        return run_dir / f"{stage.value}.xlsx"

    def meta(self, run_dir: Path, stage: InterimStage, source_name: str) -> Path:
        return run_dir / f"{self.stem(stage, source_name)}__meta.json"

    def manifest(self, run_dir: Path) -> Path:
        return run_dir / self.MANIFEST_NAME

    def checkpoint_dir(self, run_dir: Path) -> Path:
        return run_dir / self.CHECKPOINT_SUBDIR


LAYOUT = _InterimLayout()


def _restore_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Re-cast time/date columns — safety net for csv/xlsx round-trips."""
    for column in [c for c in df.columns if "time" in str(c) or "date" in str(c)]:
        df[column] = pd.to_datetime(df[column], errors="coerce")
    return df


class InterimResultWriter:
    """Write-only side of the interim store."""

    def __init__(self, config=None) -> None:
        self.config = InterimResultsConfig.from_flag(config)
        self._run_dir: Optional[Path] = (
            Path(self.config.run_dir) if self.config.run_dir else None
        )
        self._run_context: dict = {}

    # ── state ────────────────────────────────────────────────────────────────
    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def enable(self, enabled: bool = True) -> None:
        self.config.enabled = enabled

    @property
    def run_dir(self) -> Optional[Path]:
        return self._run_dir

    def use_run_dir(self, run_dir: Union[str, Path]) -> None:
        """Continue writing into an existing run directory (resume)."""
        self._run_dir = Path(run_dir)
        self.config.run_dir = self._run_dir

    def set_run_context(self, **context) -> None:
        """Run-level metadata stored in the manifest (pipeline type, datetimes, …)."""
        self._run_context.update({k: v for k, v in context.items() if v is not None})

    def _active(self, stage: InterimStage) -> bool:
        return self.config.enabled and stage in self.config.stages

    def _dir(self) -> Path:
        if self._run_dir is None:
            base = Path(self.config.base_path)
            if self.config.run_subfolder:
                base = base / datetime.now().strftime("%Y%m%d_%H%M%S")
            self._run_dir = base
        self._run_dir.mkdir(parents=True, exist_ok=True)
        return self._run_dir

    # ── write ────────────────────────────────────────────────────────────────
    def write(
        self,
        stage: InterimStage,
        source_name: str,
        df: pd.DataFrame,
        meta: Optional[dict] = None,
    ) -> Optional[Path]:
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
        if not self._active(stage) or not dfs:
            return None

        target_dir = self._dir()
        file_format = self.config.file_format.lower()
        last_path: Optional[Path] = None

        if file_format == "xlsx" and self.config.single_workbook_per_stage:
            last_path = LAYOUT.workbook(target_dir, stage)
            with pd.ExcelWriter(last_path, engine="openpyxl") as writer:
                for source_name, df in dfs.items():
                    self._prepare(df).to_excel(
                        writer, sheet_name=LAYOUT.sheet_name(source_name), index=False
                    )
        else:
            for source_name, df in dfs.items():
                stem = LAYOUT.stem(stage, source_name)
                if file_format == "csv":
                    last_path = target_dir / f"{stem}.csv"
                    self._prepare(df).to_csv(last_path, index=False)
                elif file_format == "parquet":
                    last_path = target_dir / f"{stem}.parquet"
                    df.to_parquet(last_path, index=False)
                else:
                    last_path = target_dir / f"{stem}.xlsx"
                    self._prepare(df).to_excel(last_path, index=False)

        for source_name, payload in (meta or {}).items():
            if payload:
                LAYOUT.meta(target_dir, stage, source_name).write_text(
                    json.dumps(payload, indent=2, default=str), encoding="utf-8"
                )

        if self.config.checkpoint:
            self._write_checkpoints(stage, dfs)
        self._update_manifest(stage, dfs)
        logger.info(
            "[Interim] %s → %s (%d source(s))", stage.value, last_path, len(dfs)
        )
        return last_path

    # ── helper ───────────────────────────────────────────────────────────────
    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Make a DataFrame Excel-safe (tz-naive datetimes, row limit)."""
        out = (df.head(self.config.max_rows) if self.config.max_rows else df).copy()
        for column in out.columns:
            if isinstance(out[column].dtype, pd.DatetimeTZDtype):
                out[column] = out[column].dt.tz_localize(None)
        return out

    def _write_checkpoints(
        self, stage: InterimStage, dfs: dict[str, pd.DataFrame]
    ) -> None:
        """Write a dtype-preserving copy used by InterimResultReader."""
        target_dir = LAYOUT.checkpoint_dir(self._dir())
        target_dir.mkdir(parents=True, exist_ok=True)
        for source_name, df in dfs.items():
            stem = LAYOUT.stem(stage, source_name)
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
        manifest_path = LAYOUT.manifest(self._dir())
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


class InterimResultReader:
    """Read-only side of the interim store — the resume counterpart."""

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
        if LAYOUT.manifest(base).exists():
            return cls(base, **kwargs)
        candidates = sorted(
            (path for path in base.glob("*") if LAYOUT.manifest(path).exists()),
            key=lambda path: path.stat().st_mtime,
        )
        if not candidates:
            raise FileNotFoundError(f"No interim run with a manifest under {base}")
        return cls(candidates[-1], **kwargs)

    def _read_manifest(self) -> dict:
        path = LAYOUT.manifest(self.run_dir)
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
        stem = LAYOUT.stem(stage, source_name)
        checkpoint = LAYOUT.checkpoint_dir(self.run_dir)
        for path, loader in (
            (checkpoint / f"{stem}.parquet", pd.read_parquet),
            (checkpoint / f"{stem}.pkl", pd.read_pickle),
            (self.run_dir / f"{stem}.parquet", pd.read_parquet),
            (self.run_dir / f"{stem}.csv", pd.read_csv),
            (self.run_dir / f"{stem}.xlsx", pd.read_excel),
        ):
            if path.exists():
                return self._post(loader(path))

        workbook = LAYOUT.workbook(self.run_dir, stage)
        if workbook.exists():
            return self._post(
                pd.read_excel(workbook, sheet_name=LAYOUT.sheet_name(source_name))
            )
        return None

    def read_all(self, stage: InterimStage) -> dict[str, pd.DataFrame]:
        result: dict[str, pd.DataFrame] = {}
        for source_name in self.source_names(stage):
            df = self.read(stage, source_name)
            if df is not None:
                result[source_name] = df
        return result

    def read_meta(self, stage: InterimStage, source_name: str) -> Optional[dict]:
        path = LAYOUT.meta(self.run_dir, stage, source_name)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def _post(self, df: pd.DataFrame) -> pd.DataFrame:
        return _restore_datetimes(df) if self.restore_datetimes else df
