# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite of the cycle breaker of the DFG mining.

Cases that disagree on the order of their processes build cycles in the
transition graph; ``_break_cycles`` removes the weakest transition of each
cycle and logs every removal.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_break_cycles.py
"""

import logging


from ofact.env.data_integration.refinement_and_update.static_model_update.process_model import (
    _break_cycles,
    _find_cycle,
)


def test_acyclic_graph_is_returned_unchanged():
    edges = {("a", "b"): 1, ("b", "c"): 2}
    assert _break_cycles(edges) == edges


def test_three_node_cycle_is_detected():
    edges = {("a", "b"): 1, ("b", "c"): 1, ("c", "a"): 1}
    cycle = _find_cycle(edges)
    assert cycle is not None
    assert len(cycle) == 3


def test_weakest_edge_of_the_cycle_is_removed():
    # a -> b (strong) -> c -> a (weak): "c -> a" must go
    edges = {("a", "b"): 2, ("b", "c"): 2, ("c", "a"): 1}
    result = _break_cycles(edges)
    assert ("c", "a") not in result
    assert ("a", "b") in result and ("b", "c") in result


def test_tie_break_uses_case_starts():
    # all edges equally strong: the tie-break keeps the edge from the activity
    # that starts more cases ("a"); removed is "c" -> "a" because "c" starts
    # fewer cases than "a" (same rule as the pair filter above)
    edges = {("a", "b"): 1, ("b", "c"): 1, ("c", "a"): 1}
    result = _break_cycles(edges, first_activities={"a": 3, "b": 1, "c": 0})
    assert len(result) == 2
    removed = {("a", "b"), ("b", "c"), ("c", "a")} - set(result)
    assert removed == {("c", "a")}


def test_input_edges_are_not_mutated():
    edges = {("a", "b"): 1, ("b", "a"): 1}
    _break_cycles(edges)
    assert ("b", "a") in edges


def test_nested_cycles_are_all_broken():
    # a -> b -> c -> a and c -> d -> c
    edges = {
        ("a", "b"): 1,
        ("b", "c"): 1,
        ("c", "a"): 1,
        ("c", "d"): 1,
        ("d", "c"): 1,
    }
    result = _break_cycles(edges)
    assert _find_cycle(result) is None


def test_each_removal_is_logged(caplog):
    # "c" -> "a" is the unique weakest edge (count 1 against 2 and 3)
    edges = {("a", "b"): 2, ("b", "c"): 3, ("c", "a"): 1}
    with caplog.at_level(logging.INFO):
        _break_cycles(edges)
    messages = [r.message for r in caplog.records if "removed" in r.message]
    assert len(messages) == 1
    assert "'c' -> 'a'" in messages[0]
    assert "weakest" in messages[0]
    # the cycle path appears in the message
    assert "a -> b" in messages[0]


def test_without_any_edge_no_cycle_and_no_log(caplog):
    with caplog.at_level(logging.INFO):
        assert _break_cycles({}) == {}
    assert not caplog.records


def test_real_tk_uhde_ring_is_broken():
    # the ring that deadlocks the tk_uhde simulation (counts from the log)
    edges = {
        ("Bearbeiten", "Montage"): 2,
        ("Montage", "Festigkeitspruefung"): 1,
        ("Festigkeitspruefung", "Bearbeiten"): 1,
    }
    result = _break_cycles(edges)
    assert _find_cycle(result) is None
    assert ("Bearbeiten", "Montage") in result
