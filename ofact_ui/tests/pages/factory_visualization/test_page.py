# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the factory_visualization page declaration.

The bare ``pages.*`` / ``modules.*`` imports resolve via the ``sys.path``
bootstrap in ``../conftest.py`` (see there for the rationale).

Usage example:
    pytest -q ofact_ui/tests/pages/factory_visualization/test_page.py
"""

from pages.factory_visualization import (
    IS_DEFAULT,
    NAV_ID,
    ROUTES,
    create_layout,
)


def _component_ids(node) -> set[str]:
    """Collect the ids of *node* and every component in its children tree.

    Children may be a bare component, a string, or arbitrarily nested lists;
    strings are ignored (no id, no children).
    """
    ids: set[str] = set()
    if isinstance(node, (list, tuple)):
        for item in node:
            ids |= _component_ids(item)
        return ids
    component_id = getattr(node, "id", None)
    if isinstance(component_id, str):
        ids.add(component_id)
    children = getattr(node, "children", None)
    if children is not None and not isinstance(children, str):
        ids |= _component_ids(children)
    return ids


def test_routes_and_nav_id():
    assert ROUTES == ("/factory-visualization",)
    assert NAV_ID == "nav-factory-visualization"
    assert IS_DEFAULT is False


def test_layout_embeds_fv_iframe():
    assert "fv-iframe" in _component_ids(create_layout())
