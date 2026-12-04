# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

import functools

import dash
import dash_bootstrap_components as dbc
import yaml
from typing import Dict, Any, Optional, Callable, Protocol
from pathlib import Path
from importlib import import_module

from .utils.logger import setup_logger
from .config.schema import Config
from pydantic import ValidationError


class ConfigLoader(Protocol):
    def load(self, path: Path) -> Dict[str, Any]: ...


class YAMLConfigLoader:
    def load(self, path: Path) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)


class DashboardEngine:
    def __init__(
        self,
        config_path: str,
        workspace_root: str = None,
        config_loader: Optional[ConfigLoader] = None,
        app_factory: Optional[Callable] = None,
    ):
        self.config_path = Path(config_path)
        self.project_root = self.config_path.parent
        self.logger = setup_logger(__name__)

        # ── Resolve projects base path ────────────────────────────────────────
        if workspace_root:
            self.workspace_root = Path(workspace_root)
        else:
            self.workspace_root = self._find_workspace_root()

        self.projects_base = self.workspace_root / "projects"
        self.logger.info(f"🌍 Workspace root : {self.workspace_root}")
        self.logger.info(f"📁 Projects base  : {self.projects_base}")

        self.config_loader = config_loader or YAMLConfigLoader()
        self.app_factory = app_factory or dash.Dash

        if config_loader:
            self.config = config_loader.load(self.config_path)
        else:
            self.config = self._load_config()

        # Inject projects_base into workspace config for factory to use
        if "workspace" not in self.config:
            self.config["workspace"] = {}
        self.config["workspace"]["_projects_base"] = str(self.projects_base)

        self.app = self._create_app()

    @functools.cached_property
    def project_functions(self) -> Dict[str, Callable]:
        """Load project functions on first access (deferred from __init__).

        The functions import heavy ``ofact`` modules (persistence, schedule,
        matplotlib) that are only needed when a simulation actually runs, not
        at app startup or layout-build time.
        """
        return self._load_project_functions()

    def _find_workspace_root(self) -> Path:
        """
        Walk up from config location to find workspace root.
        Looks for a folder that contains a 'projects' subdirectory.
        """
        current = self.config_path.parent
        for _ in range(6):
            if (current / "projects").exists():
                return current
            current = current.parent
        # Fallback: up from modules/scenario_analytics to the workspace root
        return self.config_path.parent.parent.parent.parent

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config not found: {self.config_path}")

        self.logger.info(f"Loading config from: {self.config_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            raw_config = yaml.safe_load(f)

        try:
            validated_config = Config(**raw_config)
            self.logger.info("✅ Config validation successful")
            return validated_config.dict()
        except ValidationError as e:
            self.logger.error(f"❌ Config validation failed: {e}")
            raise

    def _load_project_functions(self) -> Dict[str, Callable]:
        """
        Load default project functions at startup.
        When project changes, factory.py reloads them dynamically.
        """
        functions = {}
        base_module = self.config["project"]["base_module"]

        self.logger.info(f"Loading functions from: {base_module}")

        for name, path in self.config["project"]["functions"].items():
            try:
                if "." not in path or path.startswith("ofact"):
                    module_path = path
                else:
                    module_path = f"{base_module}.{path}"

                module_name, func_name = module_path.rsplit(".", 1)
                module = import_module(module_name)
                functions[name] = getattr(module, func_name)
                self.logger.debug(f"✓ Loaded: {name}")
            except Exception as e:
                self.logger.error(f"❌ Failed to load {name}: {e}")
                raise

        return functions

    def _create_app(self) -> dash.Dash:
        from ofact_ui.modules.shared.favicon import ensure_favicon

        theme = getattr(dbc.themes, self.config["dashboard"]["theme"])
        icons = getattr(dbc.icons, self.config["dashboard"]["icons"])

        # the single served assets folder of every entry point
        # (ofact_ui/assets — brand assets, favicon and the agent
        # illustrations live there)
        assets_folder = str(Path(__file__).resolve().parents[2] / "assets")
        ensure_favicon(Path(assets_folder))

        app = self.app_factory(
            __name__,
            external_stylesheets=[theme, icons],
            suppress_callback_exceptions=True,
            assets_folder=assets_folder,
        )
        app.title = self.config["dashboard"]["title"]

        self.logger.info(f"✅ Created app: {app.title}")
        return app

    def build(self):
        self.logger.info("Building layout...")
        self.app.layout = self._create_layout()

        self.logger.info("Registering callbacks...")
        self._register_callbacks()

        self.logger.info("✅ Build complete")
        return self.app

    def _create_layout(self) -> dbc.Container:
        from .layouts.builder import LayoutBuilder

        builder = LayoutBuilder(self.config, None)
        return builder.build()

    def _register_callbacks(self):
        # ADR 0007: registration lives in the SM+AN plugin pair, factotum via AN
        from .register import register_callbacks

        register_callbacks(self.app, standalone=True)

    def run(self, **kwargs):
        port = kwargs.pop("port", self.config["dashboard"].get("port", 8050))
        debug = kwargs.pop("debug", self.config["dashboard"].get("debug", False))

        import platform

        if "microsoft" in platform.uname().release.lower():
            host = "localhost"
        else:
            host = "127.0.0.1"

        self.logger.info(f"➡️  Open: http://{host}:{port}")

        self.app.run(
            debug=debug,
            host=host,
            port=port,
            threaded=True,
            use_reloader=False,
            **kwargs,
        )
