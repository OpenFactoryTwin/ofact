# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the Raw Preprocessing editor group.

Raw preprocessing has no per-source building block anymore: the step executor
derives the raw preprocessor from the adapter type, so the editor group shows
an info line instead of the removed legacy "Process Mining" input. Importing
the module also registers all callbacks, so collection doubles as an
app-import smoke test (same pattern as ``test_source_upload.py``).

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_rawpreprocessing_group.py
"""

import pandas as pd

from ofact_ui.modules.data_driven_model_generation.ui.panels.pipeline_panel import (
    _src_editor_panel,
)


def _collect(node, ids=None, texts=None):
    """Walk the layout tree and collect component ids and text snippets."""
    # identity checks, not `or []`: an empty list must keep its object
    # identity so nested frames append into the list the caller receives
    ids = [] if ids is None else ids
    texts = [] if texts is None else texts
    nid = getattr(node, "id", None)
    if nid:
        ids.append(nid)
    children = getattr(node, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            _collect(child, ids, texts)
    elif children is not None:
        _collect(children, ids, texts)
    if isinstance(children, str):
        texts.append(children)
    return ids, texts


def _rawpreprocessing_group(panel):
    for child in _walk(panel):
        if getattr(child, "id", None) == "mg-div-src-rawpreprocessing":
            return child
    raise AssertionError("raw preprocessing group not found")


def _walk(node):
    yield node
    children = getattr(node, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            yield from _walk(child)
    elif children is not None:
        yield from _walk(children)


def test_process_mining_input_is_gone():
    panel = _src_editor_panel(pd.DataFrame())
    ids, _ = _collect(panel)

    assert "mg-edit-src-processming" not in ids


def test_rawpreprocessing_group_shows_the_adapter_info_line():
    group = _rawpreprocessing_group(_src_editor_panel(pd.DataFrame()))
    _, texts = _collect(group)

    assert any("adapter type" in str(text) for text in texts)
