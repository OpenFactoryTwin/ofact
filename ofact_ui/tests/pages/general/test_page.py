# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the landing page of the app.

The bare ``pages.*`` imports resolve via the ``sys.path`` set up by the
ofact_ui test configuration.

Usage example:
    pytest -q ofact_ui/tests/pages/general/test_page.py
"""

from pathlib import Path

from pages.general import (
    BACKGROUND_IMAGE,
    IS_DEFAULT,
    NAV_ID,
    ROUTES,
    create_layout,
    project_counts,
    project_dir_of,
)

_PROJECTS = Path(__file__).resolve().parents[4] / "projects"


def _ids(node, found=None):
    found = set() if found is None else found
    if isinstance(node, (list, tuple)):
        for item in node:
            _ids(item, found)
        return found
    if isinstance(getattr(node, "id", None), str):
        found.add(node.id)
    children = getattr(node, "children", None)
    if children is not None and not isinstance(children, str):
        _ids(children, found)
    return found


def test_the_landing_page_is_the_default_route():
    assert NAV_ID == "nav-home"
    assert "/" in ROUTES
    assert IS_DEFAULT is True


def test_the_landing_page_shows_the_two_workflow_steps():
    ids = _ids(create_layout())

    assert {"home-count-model-generation", "home-count-scenario-analytics"} <= ids
    assert "home-count-factory-visualization" not in ids


def test_the_counts_of_a_project_are_its_saved_models():
    counts = project_counts(project_dir_of(_PROJECTS, "t_shirt"))

    assert counts["state_models"] == len(
        list((_PROJECTS / "t_shirt/models/state").glob("*.xlsx"))
    )
    assert counts["scenarios"] == len(
        list((_PROJECTS / "t_shirt/models/scenarios").glob("*.yaml"))
    )


def test_an_unknown_or_outside_project_has_no_folder():
    assert project_dir_of(_PROJECTS, "no_such_project") is None
    assert project_dir_of(_PROJECTS, "../ofact") is None
    assert project_counts(None) == {
        "state_models": 0,
        "agent_models": 0,
        "scenarios": 0,
    }


def test_only_the_landing_page_is_the_default():
    from pages.model_generation import IS_DEFAULT as model_generation_default

    assert model_generation_default is False


def test_the_landing_page_shows_the_project_photo():
    hero = create_layout().children[0]

    assert BACKGROUND_IMAGE in hero.style["backgroundImage"]
    assert (
        Path(__file__).resolve().parents[3] / BACKGROUND_IMAGE.lstrip("/")
    ).is_file()


def test_the_landing_page_offers_factotum():
    from modules import factotum

    launcher_ids = _ids(factotum.launcher())

    assert launcher_ids and launcher_ids <= _ids(create_layout())


def test_factotum_sits_outside_the_photo_area():
    from modules import factotum

    hero = create_layout().children[0]

    assert not (_ids(factotum.launcher()) & _ids(hero))


def test_model_generation_offers_both_creation_modes():
    from pages.general import mode_request

    assert mode_request("manual") == ("/model-generation", "manual")
    assert mode_request("from_data") == ("/model-generation", "from_data")


def _text(node) -> str:
    if isinstance(node, str):
        return node
    children = node.children
    if isinstance(children, list):
        return "".join(_text(child) for child in children)
    return _text(children)


def _classed(node, name, found=None):
    found = [] if found is None else found
    if isinstance(node, list):
        for item in node:
            _classed(item, name, found)
        return found
    if getattr(node, "className", None) == name:
        found.append(node)
    children = getattr(node, "children", None)
    if children is not None and not isinstance(children, str):
        _classed(children, name, found)
    return found


def test_the_slogan_builds_up_word_by_word():
    from pages.general import SLOGAN, slogan

    built = slogan()
    delays = [
        float(span.style["animationDelay"].rstrip("s"))
        for span in _classed(built, "home-word")
    ]

    assert [_text(line) for line in built.children] == list(SLOGAN)
    assert delays == sorted(delays) and len(set(delays)) == len(delays)


def _delay(node) -> float:
    return float(node.style["animationDelay"].rstrip("s"))


def test_the_highlights_follow_the_words_in_their_order():
    from pages.general import HIGHLIGHTS, slogan

    built = slogan()
    last_word = max(_delay(word) for word in _classed(built, "home-word"))
    highlights = _classed(built, "home-highlight")
    start = {_text(h): _delay(h) for h in highlights}

    assert sorted({_text(h) for h in highlights}) == sorted(p for p, _ in HIGHLIGHTS)
    assert last_word < start["Event Data"] < start["Decision Support"]
    assert start["Decision Support"] < start["Digital Twin Model"]
    assert len({_delay(h) for h in highlights if _text(h) == "Digital Twin Model"}) == 1
