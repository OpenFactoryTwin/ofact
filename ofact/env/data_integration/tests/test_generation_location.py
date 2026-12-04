# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the location of the model generation in the data integration (ADR 0047).

The generation modules live next to ``integration/`` in ``generation_and_integration``,
the generation pipeline next to ``DataIntegrationPipeline``; the former building block
``env/auto_model_generation`` is gone.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_generation_location.py
"""

import importlib
import importlib.util
from pathlib import Path

import pytest

_GENERATION = "ofact.env.data_integration.generation_and_integration.generation"
_FOLDER = Path(__file__).resolve().parents[1] / "generation_and_integration/generation"


@pytest.mark.parametrize(
    "module, name",
    [
        (f"{_GENERATION}.state_model_creation", "StateModelCreation"),
        (f"{_GENERATION}.sm_object_generation", "StateModelObjectGeneration"),
        (
            "ofact.env.data_integration.pipeline.environment",
            "AutoModelGenerationPipeline",
        ),
        ("ofact.env.data_integration.pipeline", "AutoModelGenerationPipeline"),
    ],
)
def test_public_name_at_its_location(module, name):
    assert hasattr(importlib.import_module(module), name)


def test_every_generation_module_imports():
    modules = sorted(_FOLDER.glob("*.py"))
    assert {m.stem for m in modules} >= {"state_model_creation", "sm_object_generation"}
    for path in modules:
        name = path.stem
        importlib.import_module(
            _GENERATION if name == "__init__" else f"{_GENERATION}.{name}"
        )


def test_the_former_building_block_is_gone():
    assert importlib.util.find_spec("ofact.env.auto_model_generation") is None
