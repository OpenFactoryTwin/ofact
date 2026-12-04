# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Shared CallbackFactory — creates the Ctx passed to feature callback modules.

Each module's ``register_callbacks(app)`` instantiates this factory to obtain
a ``Ctx``, then calls ``register(ctx)`` on its own callback modules directly.
The factory does NOT import any feature modules (avoids shared->module imports
that would break the layering or create cycles).

Usage example:
    from ofact_ui.modules.shared.callback_factory import CallbackFactory

    factory = CallbackFactory(app, config, project_root, engine)
    ctx = factory.ctx
    project.register(ctx)
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from .context import Ctx
from .helpers import find_projects_base

# Number of scenario columns a page can hold; the one place it is set
# (scenario_analytics.utils.colors re-exports it, user 2026-12-02)
MAX_SCENARIOS = 15

_DEFAULT_PREFIXES = [f"sa-s{i}" for i in range(1, MAX_SCENARIOS + 1)]


def _create_logger(name: str) -> logging.Logger:
    """Create a console logger; guard against duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    return logger


class CallbackFactory:
    """Creates the Ctx dataclass consumed by feature callback modules.

    Each module instantiates the factory to obtain ``self.ctx`` and then
    calls ``register(ctx)`` on its own callback modules directly.
    """

    def __init__(
        self,
        app: Any,
        config: Dict[str, Any],
        project_root: Path,
        engine: Any,
        projects_base: Optional[Path] = None,
        prefixes: Optional[List[str]] = None,
        standalone: bool = True,
    ):
        logger = _create_logger(self.__class__.__name__)
        proj_root = Path(project_root)
        proj_base = (
            Path(projects_base)
            if projects_base
            else find_projects_base(proj_root, logger)
        )

        self.ctx = Ctx(
            app=app,
            config=config,
            logger=logger,
            project_root=proj_root,
            projects_base=proj_base,
            engine=engine,
            prefixes=prefixes if prefixes is not None else list(_DEFAULT_PREFIXES),
            standalone=standalone,
        )
