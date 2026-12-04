# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026
"""This file is the pytest module for the lazy torch import of process_models_advanced.

Usage example::

    python -m pytest ofact/twin/model_learning/tests/test_process_models_advanced.py -q
"""

import subprocess
import sys

import torch

from ofact.twin.model_learning import process_models_advanced


def _torch_imported_after(module: str) -> bool:
    code = f"import sys, {module}; print('torch' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return result.stdout.strip().splitlines()[-1] == "True"


def test_class_mapping_maps_adam_to_the_optimizer_class():
    assert process_models_advanced.class_mapping["Adam"] is torch.optim.Adam


def test_class_mapping_maps_mse_loss_to_a_loss_instance():
    assert isinstance(
        process_models_advanced.class_mapping["MSELoss"], torch.nn.MSELoss
    )


def test_class_mapping_is_built_once():
    first = process_models_advanced.class_mapping["MSELoss"]
    assert process_models_advanced.class_mapping["MSELoss"] is first


def test_importing_the_state_model_persistence_does_not_import_torch():
    assert not _torch_imported_after(
        "ofact.planning_services.model_generation.persistence"
    )


def test_importing_process_models_advanced_does_not_import_torch():
    assert not _torch_imported_after(
        "ofact.twin.model_learning.process_models_advanced"
    )
