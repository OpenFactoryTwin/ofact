# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
OFacT Operator View — Combined single-app entry point.

Run:  OFACT_UI_PASSWORD=... python app.py  →  http://localhost:8050

Access is protected by HTTP Basic Auth (dash-auth). Credentials come from the
environment: OFACT_UI_USER (default "ofact") and OFACT_UI_PASSWORD (required).
"""

import os
import sys
import webbrowser
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from dash_auth import BasicAuth

BASE = Path(__file__).parent
REPO_ROOT = BASE.parent

# ── Credentials (fail fast before the expensive imports) ─────────────────────
UI_USER = os.environ.get("OFACT_UI_USER", "ofact")
UI_PASSWORD = os.environ.get("OFACT_UI_PASSWORD")
if not UI_PASSWORD:
    sys.exit(
        "OFACT_UI_PASSWORD is not specified – App does not start without password."
    )

# Dash 4 serves exactly one assets_folder, fixed at construction in
# dash_app.py. That folder is ofact_ui/assets itself — the single point of
# truth for brand assets, the global stylesheet and the agent
# illustrations — so no entry point copies files around anymore.
SERVED_ASSETS = BASE / "assets"

# sys.path layout:
#   REPO_ROOT           -> ofact, projects, ofact_ui (as packages)
#   BASE (ofact_ui/)       -> bare modules, index, layout, styles
for _path in (REPO_ROOT, BASE):
    _str = str(_path)
    while _str in sys.path:
        sys.path.remove(_str)
    sys.path.insert(0, _str)

from ofact_ui.modules.data_driven_model_generation.dash_app import app  # noqa: E402
from layout import create_layout  # noqa: E402
from ofact_ui.modules.data_driven_model_generation import (
    register_callbacks as register_mg,
)  # noqa: E402
from ofact_ui.modules.scenario_analytics import register_callbacks as register_sa  # noqa: E402
from ofact_ui.modules.shared.favicon import ensure_favicon  # noqa: E402
import index  # noqa: E402


# ── App init ──────────────────────────────────────────────────────────────────
# Single Dash instance: reuse data_driven_model_generation's app. Its callbacks bind
# to it via relative imports (..dash_app); scenario_analytics and the shell
# callbacks register on the same instance afterwards.
# No logo/favicon copying anymore: the served assets folder IS ofact_ui/assets
# (single point of truth), the icons live there natively.
ensure_favicon(assets_dir=SERVED_ASSETS)

app.title = "OFacT — Operator View"
app.config["meta_tags"] = [
    {"name": "viewport", "content": "width=device-width, initial-scale=1"}
]

# ── Password gate ─────────────────────────────────────────────────────────────
# Hooks into the Flask server's before_request, so every route is protected —
# Dash pages, assets and the FV React bundle under /fv/react/ alike.
BasicAuth(app, {UI_USER: UI_PASSWORD})

app.layout = create_layout()
register_mg(app, standalone=False)

from ofact_ui.modules.manual_model_generation import register_callbacks as register_mad  # noqa: E402

register_mad(app, standalone=False)

register_sa(app, standalone=False)

from ofact_ui.modules.agent_model_adaption import (  # noqa: E402
    register_callbacks as register_ama,
)

# The Control tab of Data-Driven Model Generation mounts the agent model
# adaption editor only ("mg-ctl", ADR 0039); the "Save scenario" buttons of
# the Run Simulation cards are registered with the Scenario Analytics module
# (analytics.callbacks.simulation), which writes the scenario column.
register_ama(app, standalone=False)

from ofact_ui.modules.factory_visualization import register_callbacks as register_fv  # noqa: E402

register_fv(app)

index.register_callbacks(app)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    webbrowser.open("http://localhost:8050")
    print("  Landing page       : http://localhost:8050")
    print("  Ctrl+C to stop\n")
    app.run(debug=False, port=8050)
