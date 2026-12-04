# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the shared callback context (Ctx dataclass).

Import: from ofact_ui.modules.shared.context import Ctx
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List


@dataclass
class Ctx:
    app: Any
    config: Dict[str, Any]
    logger: Any
    project_root: Path
    projects_base: Path
    engine: Any
    prefixes: List[str] = field(default_factory=list)
    standalone: bool = True

    @property
    def funcs(self) -> Dict[str, Callable]:
        """Resolve project functions lazily on first access."""
        return self.engine.project_functions
