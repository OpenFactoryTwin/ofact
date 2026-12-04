"""
Image Knowledge Adapter — JPEG, PNG, TIFF, BMP, WebP.

Dependencies:
    pip install Pillow
    pip install pytesseract   # optional — requires Tesseract binary
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    KnowledgeSourceAdapter,
    SourceModality,
    SourceSummary,
)

logger = logging.getLogger(__name__)


class ImageKnowledgeAdapter(KnowledgeSourceAdapter):
    """
    Adapter for raster image files (JPEG, PNG, TIFF, BMP, WebP).

    Extracts:
    - Dimensions, colour mode, and format via Pillow.
    - EXIF metadata (if present).
    - Optional OCR text via pytesseract.

    Populated SourceSummary fields:
        metadata : width, height, mode, format, exif (if available)
        raw_text : OCR result (empty string if OCR disabled / unavailable)
    """

    SUPPORTED_SUFFIXES: tuple[str, ...] = (
        ".jpg",
        ".jpeg",
        ".png",
        ".tiff",
        ".tif",
        ".bmp",
        ".webp",
    )

    def extract(self, path: str | Path, *, ocr: bool = True, **kwargs) -> SourceSummary:
        """
        Read image metadata and optionally run OCR on *path*.

        Args:
            path: Path to the image file.
            ocr:  Attempt pytesseract OCR.  Default: True.

        Returns:
            SourceSummary with modality=IMAGE.
        """
        path = Path(path)

        try:
            from PIL import ExifTags, Image  # noqa: PLC0415
        except ImportError:
            return SourceSummary(
                source_path=str(path),
                modality=SourceModality.IMAGE,
                error="Pillow is not installed. Run: pip install Pillow",
            )

        try:
            with Image.open(path) as img:
                img.load()  # force full read — catches corrupt files early

                metadata: dict[str, Any] = {
                    "width": img.width,
                    "height": img.height,
                    "mode": img.mode,
                    "format": img.format or path.suffix.lstrip(".").upper(),
                }

                exif = self._extract_exif(img, ExifTags)
                if exif:
                    metadata["exif"] = exif

                raw_text = self._run_ocr(img, path) if ocr else ""

            return SourceSummary(
                source_path=str(path),
                modality=SourceModality.IMAGE,
                raw_text=raw_text,
                metadata=metadata,
            )

        except Exception as exc:  # noqa: BLE001
            logger.exception("ImageKnowledgeAdapter failed for '%s'", path)
            return SourceSummary(
                source_path=str(path),
                modality=SourceModality.IMAGE,
                error=str(exc),
            )

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _extract_exif(img: Any, ExifTags: Any) -> dict[str, str]:
        """Return human-readable EXIF tags, or {} if unavailable."""
        try:
            raw = img._getexif()  # None for non-JPEG / no EXIF
            if not raw:
                return {}
            return {
                ExifTags.TAGS.get(tag_id, str(tag_id)): str(value)
                for tag_id, value in raw.items()
                if tag_id in ExifTags.TAGS
            }
        except Exception:  # noqa: BLE001
            return {}

    @staticmethod
    def _run_ocr(img: Any, path: Path) -> str:
        """Run pytesseract; return empty string if unavailable or failed."""
        try:
            import pytesseract  # noqa: PLC0415

            text = pytesseract.image_to_string(img).strip()
            logger.debug("OCR: %d chars extracted from '%s'.", len(text), path.name)
            return text
        except ImportError:
            logger.debug("pytesseract not installed — OCR skipped for '%s'.", path.name)
            return ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("OCR failed for '%s': %s", path.name, exc)
            return ""
