# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the fv React bundle build helper.

Uses a fake npm runner or a fake nodejs_wheel module so the tests never
execute a real build.
"""

import sys
import types
from pathlib import Path

import pytest

import ofact_ui.modules.factory_visualization.react_build as react_build
from ofact_ui.modules.factory_visualization.react_build import build_react_bundle


def _fake_npm(dist: Path, calls: list[list[str]]):
    def run(args):
        calls.append(list(args))
        if "build" in args:
            dist.mkdir(parents=True, exist_ok=True)
            (dist / "index.html").write_text("<html>bundle</html>")
        return 0

    return run


def test_existing_bundle_is_kept(tmp_path, capsys):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>existing</html>")
    calls: list[list[str]] = []

    result = build_react_bundle(react_dir=tmp_path, run_npm=_fake_npm(dist, calls))

    assert result == dist
    assert calls == []
    assert "already built" in capsys.readouterr().out


def test_build_runs_ci_then_build(tmp_path):
    calls: list[list[str]] = []

    result = build_react_bundle(
        react_dir=tmp_path, run_npm=_fake_npm(tmp_path / "dist", calls)
    )

    assert calls == [["ci"], ["run", "build"]]
    assert (result / "index.html").is_file()


def test_failed_step_raises(tmp_path):
    def run(args):
        return 1

    with pytest.raises(RuntimeError, match="npm install failed"):
        build_react_bundle(react_dir=tmp_path, run_npm=run)


def test_force_rebuilds_existing_bundle(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>stale</html>")
    calls: list[list[str]] = []

    _ = build_react_bundle(
        force=True, react_dir=tmp_path, run_npm=_fake_npm(dist, calls)
    )

    assert calls == [["ci"], ["run", "build"]]


def test_missing_production_raises(tmp_path):
    def run(args):
        return 0

    with pytest.raises(RuntimeError, match="did not produce"):
        build_react_bundle(react_dir=tmp_path, run_npm=run)


def test_resolve_npm_runner_raises_without_npm(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "nodejs_wheel", None)
    monkeypatch.setattr(react_build.shutil, "which", lambda _: None)

    with pytest.raises(RuntimeError, match="No npm found"):
        react_build._resolve_npm_runner(tmp_path)


def test_resolve_npm_runner_prefers_wheel(tmp_path, monkeypatch):
    calls: list[tuple[list[str], Path]] = []

    def wheel_npm(args, cwd=None):
        calls.append((list(args), cwd))
        return 0

    fake_module = types.SimpleNamespace(npm=wheel_npm)
    monkeypatch.setitem(sys.modules, "nodejs_wheel", fake_module)

    runner = react_build._resolve_npm_runner(tmp_path)
    runner(["ci"])

    assert calls == [(["ci"], tmp_path)]
