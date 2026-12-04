# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the add-source row layout of the MG panel.

The Upload Data button must sit directly after the adapter type dropdown and
before the path controls, so the recommended flow reads
name → adapter type → upload data → path.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_add_source_row_layout.py
"""

import pandas as pd

from ofact_ui.modules.data_driven_model_generation.ui.panels.pipeline_panel import (
    _src_editor_panel,
)


def _add_source_row(panel):
    for child in panel.children:
        kids = getattr(child, "children", None)
        if (
            isinstance(kids, list)
            and getattr(kids[0], "id", None) == "mg-input-src-name"
        ):
            return kids
    raise AssertionError("add-source row not found")


def _ids(children):
    # The upload wrapper div carries its id on the nested dcc.Upload
    return [
        getattr(child, "id", None)
        or getattr(getattr(child, "children", None), "id", None)
        for child in children
    ]


def test_upload_button_sits_directly_after_the_adapter_dropdown():
    panel = _src_editor_panel(pd.DataFrame())
    ids = _ids(_add_source_row(panel))

    adapter = ids.index("mg-dd-src-add-adapter")
    upload = ids.index("mg-upload-src-data")

    assert 0 < adapter < upload
    assert upload == adapter + 1
    assert upload < ids.index("mg-dd-src-add-path")
