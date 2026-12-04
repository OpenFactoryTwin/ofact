# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the static bundle server of the factory_visualization plugin.

Serves the built React microfrontend (``react/dist``) under ``/fv/react/`` so
the iframe works without the Vite dev server (production first, ADR 0015).
The routes are registered from ``register_callbacks`` — the single activation
point both shells (combined app, standalone wrapper) already call — with
``FV_REACT_DEV=1`` the layout switches the iframe back to the dev server.

Usage example:
    from ofact_ui.modules.factory_visualization.static import register_static_routes

    register_static_routes(app)
"""

from pathlib import Path

import dash
from flask import Response, send_from_directory

ENDPOINT = "fv-serve-react"
ENDPOINT_INDEX = "fv-serve-react-index"
URL_PREFIX = "/fv/react"
DIST_DIR = Path(__file__).resolve().parent / "react" / "dist"

_MISSING_HINT = (
    "React bundle not built. Run "
    "'python -m ofact_ui.modules.factory_visualization.react_build' "
    "(requires the [fv-build] extra or npm on the PATH), or start the dev "
    "server and set FV_REACT_DEV=1."
)


def register_static_routes(app: dash.Dash, dist_dir: Path | None = None) -> None:
    """Serve the built React bundle of the module under ``/fv/react/``.

    Registers the Flask rules once per app; *dist_dir* overrides the default
    ``react/dist`` location (used by tests). The index rule gets its own
    endpoint because two rules sharing an endpoint with ``defaults`` make
    Werkzeug answer ``/fv/react/index.html`` with a canonicalization 308.
    """
    dist = Path(dist_dir) if dist_dir is not None else DIST_DIR
    server = app.server
    if any(
        endpoint in server.view_functions for endpoint in (ENDPOINT, ENDPOINT_INDEX)
    ):
        return

    def _serve(filename: str) -> Response:
        if not (dist.is_dir() and (dist / filename).is_file()):
            return Response(_MISSING_HINT, status=404, mimetype="text/plain")
        return send_from_directory(dist, filename)

    def _serve_index() -> Response:
        return _serve("index.html")

    server.add_url_rule(
        f"{URL_PREFIX}/",
        endpoint=ENDPOINT_INDEX,
        view_func=_serve_index,
    )
    server.add_url_rule(
        f"{URL_PREFIX}/<path:filename>",
        endpoint=ENDPOINT,
        view_func=_serve,
    )
