"""Shared favicon setup — ensures the browser tab icon is served by every app.

The canonical favicon lives at ``ofact_ui/assets/favicon.ico`` — the single
served assets folder of every entry point. ``ensure_favicon`` is a no-op
when it already sits there; it exists so freshly generated environments
recover it from the favicon source next to the Shared State Model import.

Example::

    from modules.shared.favicon import ensure_favicon
    ensure_favicon()
"""

from __future__ import annotations

import shutil
from pathlib import Path

_OFACT_UI_DIR = Path(__file__).resolve().parent.parent.parent
# The canonical favicon — ofact_ui/assets/favicon.ico, the single served
# assets folder of every entry point (the only remaining copy target).
_FAVICON_SRC = _OFACT_UI_DIR / "assets" / "favicon.ico"


def ensure_favicon(assets_dir: Path | None = None) -> None:
    """Make sure *assets_dir* holds the canonical favicon.

    A no-op today: the served assets folder is ``ofact_ui/assets`` for
    every entry point, so the icon lives there natively. The copy only
    guards callers that pass a different folder.
    """
    if assets_dir is None:
        assets_dir = _OFACT_UI_DIR / "assets"
    dst = assets_dir / "favicon.ico"
    if _FAVICON_SRC == dst or dst.exists():
        return
    if not _FAVICON_SRC.exists():
        return
    assets_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_FAVICON_SRC, dst)
