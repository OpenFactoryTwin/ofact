# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the React bundle build helper of the factory_visualization plugin.

Builds the React microfrontend (``react/dist``) so the Dash server can serve
it under ``/fv/react/`` (ADR 0015). npm is resolved from the ``[fv-build]``
extra (``nodejs-wheel``) when installed, otherwise from the system ``PATH``;
either way no manual npm walkthrough is required. An existing build is kept
unless ``force`` is set, so re-runs are idempotent.

Usage example:
    python -m ofact_ui.modules.factory_visualization.react_build
"""

import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

REACT_DIR = Path(__file__).resolve().parent / "react"

_NPM_MISSING_HINT = (
    "No npm found. Install the [fv-build] extra "
    '(uv pip install -e ".[fv-build]", ships npm via nodejs-wheel) '
    "or install Node.js/npm on the system PATH."
)


def _resolve_npm_runner(cwd: Path) -> Callable[[Sequence[str]], int]:
    """Return a callable running npm with the given arguments inside *cwd*.

    Prefers the npm of the ``[fv-build]`` extra (``nodejs_wheel``) and falls
    back to a system npm on the ``PATH``.

    Args:
        cwd: Directory the npm process runs in (the react/ project).

    Returns:
        A callable mapping npm arguments to the process return code.

    Raises:
        RuntimeError: If neither nodejs-wheel nor a system npm is available.
    """
    try:
        from nodejs_wheel import npm as wheel_npm
    except ImportError:
        wheel_npm = None

    if wheel_npm is not None:

        def run(args: Sequence[str]) -> int:
            return wheel_npm(args, cwd=cwd)

        return run

    npm_path = shutil.which("npm")
    if npm_path is None:
        raise RuntimeError(_NPM_MISSING_HINT)

    def run(args: Sequence[str]) -> int:
        return subprocess.run([npm_path, *args], cwd=cwd).returncode

    return run


def build_react_bundle(
    force: bool = False,
    react_dir: Path | None = None,
    run_npm: Callable[[Sequence[str]], int] | None = None,
) -> Path:
    """Build the React bundle into ``<react_dir>/dist`` (idempotent).

    Runs ``npm ci`` followed by ``npm run build``. An existing
    ``dist/index.html`` is kept unless *force* is set.

    Args:
        force: Rebuild even if the bundle already exists.
        react_dir: Override of the react/ project directory (used by tests).
        run_npm: Override of the npm runner (used by tests).

    Returns:
        The dist directory that was built or kept.

    Raises:
        RuntimeError: If npm is missing or a build step fails.
    """
    react_dir = Path(react_dir) if react_dir is not None else REACT_DIR
    dist = react_dir / "dist"

    if not force and (dist / "index.html").is_file():
        print(f"  React bundle already built → {dist} (--force to rebuild)")
        return dist

    run = run_npm if run_npm is not None else _resolve_npm_runner(react_dir)

    for step, args in (("install", ["ci"]), ("build", ["run", "build"])):
        if run(args) != 0:
            raise RuntimeError(f"npm {step} failed (npm {' '.join(args)})")
        print(f"  npm {step} ok")

    if not (dist / "index.html").is_file():
        raise RuntimeError(f"npm run build did not produce {dist / 'index.html'}")

    print(f"  React bundle ready → {dist}")
    return dist


if __name__ == "__main__":
    build_react_bundle(force="--force" in sys.argv[1:])
