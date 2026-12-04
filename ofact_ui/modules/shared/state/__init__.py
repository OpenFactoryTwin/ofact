# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Shared state package — dcc.Store IDs + pipeline state shape.

This package holds two concerns, kept together to avoid a split:

* **ADR 0003** (store IDs): ``store.py`` declares the shared ``dcc.Store``
  IDs (``STORE_PROJECT``, ``STORE_STATE_MODEL_REF``) used across modules.
* **ADR 0006** (pipeline state shape): ``base.py`` defines the
  ``PipelineState`` TypedDict — the single source of truth for the active
  pipeline. Per-pipeline variants (``state_generation`` for MG,
  ``state_adaption`` for MAD) extend it in T-0034.
"""
