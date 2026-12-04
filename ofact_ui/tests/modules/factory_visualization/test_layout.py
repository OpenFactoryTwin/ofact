# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the fv iframe source selection (ADR 0015).

Production first: the built bundle under ``/fv/react/`` is the default;
``FV_REACT_DEV=1`` switches the iframe to the Vite dev server. The speed
slider in the control bar is logarithmic with factor marks from 0.1× to 1000×
real time (T-0023).
"""

import pytest

from ofact_ui.modules.factory_visualization.callbacks import (
    SIM_STEP,
    speed_from_slider,
)
from ofact_ui.modules.factory_visualization.layout import (
    REACT_DEV_URL,
    REACT_STATIC_URL,
    create_layout,
    react_iframe_url,
)


def _find_by_id(node, component_id):
    """Return the first component in *node*'s tree carrying *component_id*.

    Children may be a bare component, a string, or arbitrarily nested lists;
    strings carry no id and no children.
    """
    if isinstance(node, (list, tuple)):
        for item in node:
            found = _find_by_id(item, component_id)
            if found is not None:
                return found
        return None
    if getattr(node, "id", None) == component_id:
        return node
    children = getattr(node, "children", None)
    if children is None or isinstance(children, str):
        return None
    return _find_by_id(children, component_id)


def test_default_src_is_static_bundle(monkeypatch):
    monkeypatch.delenv("FV_REACT_DEV", raising=False)
    assert react_iframe_url() == REACT_STATIC_URL


def test_dev_env_switches_to_dev_server(monkeypatch):
    monkeypatch.setenv("FV_REACT_DEV", "1")
    assert react_iframe_url() == REACT_DEV_URL


def test_layout_iframe_uses_selected_src(monkeypatch):
    monkeypatch.delenv("FV_REACT_DEV", raising=False)
    iframe = create_layout().children[1]
    assert iframe.src == REACT_STATIC_URL


def test_speed_slider_spans_factor_range_logarithmically():
    slider = _find_by_id(create_layout(), "fv-speed-slider")
    assert slider is not None
    assert slider.min == -1.0
    assert slider.max == 3.0
    assert slider.step == 0.01
    assert speed_from_slider(slider.value) == pytest.approx(SIM_STEP, rel=0.01)


def test_speed_slider_marks_show_realtime_factors():
    slider = _find_by_id(create_layout(), "fv-speed-slider")
    assert slider.marks == {
        -1: "0.1×",
        0: "1×",
        1: "10×",
        2: "100×",
        3: "1000×",
    }
    assert slider.tooltip == {"placement": "bottom", "always_visible": False}
