<!-- This file was developed with AI assistance. -->

# How to create a class diagram

[pyreverse](https://pylint.readthedocs.io/en/latest/pyreverse.html) (part of
[pylint](https://pylint.org)) generates PlantUML class and package diagrams
from Python source code. It is included in the `[dev]` extra.

## Prerequisites

Install the dev dependencies (pylint ships pyreverse):

```bash
uv pip install -e ".[dev]"
```

pyreverse is then available at `.venv-wsl/bin/pyreverse` (or `pyreverse` when
the venv is active).

## Generating the state model class diagram

pyreverse analyses the package statically (no imports are executed). Run it
from the repository root with `PYTHONPATH=.` so the `ofact` package resolves:

```bash
PYTHONPATH=. .venv-wsl/bin/pyreverse -o puml \
    --ignore=test,development,docs,helpers,logs \
    ofact/twin/state_model
```

This produces two files in the working directory:

- `classes.puml` — all classes with attributes, methods and inheritance
  relationships.
- `packages.puml` — package-level dependency diagram.

Move them to the shared image folder with descriptive names:

```bash
mv classes.puml docs/assets/imgs/state_model_classes.puml
mv packages.puml docs/assets/imgs/state_model_packages.puml
```

## Rendering to PNG/SVG

The `.puml` files are PlantUML source. To render them, a PlantUML renderer
(Java + `plantuml.jar`, or the `plantuml` CLI) is required — neither is
currently installed in the repo. See [plantuml.com](https://plantuml.com/) for
setup.

## Notes

- pyreverse works on any package, not just `ofact/twin/state_model`. Adjust
  the target path and the `--ignore` list as needed.
- Use `--ignore` to skip test, development and helper subpackages so the
  diagram stays focused on the domain core.
