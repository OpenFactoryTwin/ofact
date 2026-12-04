# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the fv React bundle serving (ADR 0015).

Exercises the Flask routes registered by ``register_static_routes`` with a
temporary dist directory, so the tests do not depend on a local build.
"""

import dash
from dash import html

from ofact_ui.modules.factory_visualization.static import register_static_routes


def _make_app() -> dash.Dash:
    app = dash.Dash("test-fv-static")
    # Dash validates the layout on the first request; a bare app has none
    app.layout = html.Div("test")
    return app


def test_serves_index_html_from_dist(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>bundle</html>")

    app = _make_app()
    register_static_routes(app, dist_dir=dist)

    response = app.server.test_client().get("/fv/react/index.html")
    assert response.status_code == 200
    assert b"bundle" in response.data


def test_serves_index_at_prefix_root(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>bundle</html>")

    app = _make_app()
    register_static_routes(app, dist_dir=dist)

    response = app.server.test_client().get("/fv/react/")
    assert response.status_code == 200
    assert b"bundle" in response.data


def test_serves_hashed_asset_file(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "assets" / "index-abc123.js").write_text("console.log(1)")

    app = _make_app()
    register_static_routes(app, dist_dir=dist)

    response = app.server.test_client().get("/fv/react/assets/index-abc123.js")
    assert response.status_code == 200
    assert b"console.log(1)" in response.data


def test_missing_build_returns_hint_404(tmp_path):
    app = _make_app()
    register_static_routes(app, dist_dir=tmp_path)

    response = app.server.test_client().get("/fv/react/index.html")
    assert response.status_code == 404
    assert b"react_build" in response.data


def test_registration_is_idempotent(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html></html>")

    app = _make_app()
    register_static_routes(app, dist_dir=dist)
    register_static_routes(app, dist_dir=dist)

    response = app.server.test_client().get("/fv/react/index.html")
    assert response.status_code == 200
