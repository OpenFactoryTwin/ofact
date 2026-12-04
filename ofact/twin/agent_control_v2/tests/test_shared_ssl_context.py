# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the shared default SSL context (ADR 0025).

Example:
    pytest -q ofact/twin/agent_control_v2/tests/test_shared_ssl_context.py
"""

import ssl

import pytest

from ofact.twin.agent_control_v2.utils.shared_ssl_context import (
    install_shared_ssl_context,
    uninstall_shared_ssl_context,
)


@pytest.fixture
def original():
    original = ssl.create_default_context
    yield original
    while ssl.create_default_context is not original:
        uninstall_shared_ssl_context()


def test_default_calls_share_one_context(original):
    install_shared_ssl_context()
    assert ssl.create_default_context() is ssl.create_default_context()


def test_calls_with_arguments_pass_through(original):
    install_shared_ssl_context()
    shared = ssl.create_default_context()
    assert ssl.create_default_context(ssl.Purpose.CLIENT_AUTH) is not shared


def test_uninstall_restores_the_original_function(original):
    install_shared_ssl_context()
    uninstall_shared_ssl_context()
    assert ssl.create_default_context is original


def test_nested_installs_restore_only_after_the_last_uninstall(original):
    install_shared_ssl_context()
    install_shared_ssl_context()
    uninstall_shared_ssl_context()
    assert ssl.create_default_context is not original
    uninstall_shared_ssl_context()
    assert ssl.create_default_context is original


def test_uninstall_without_install_changes_nothing(original):
    uninstall_shared_ssl_context()
    assert ssl.create_default_context is original


def test_a_new_install_builds_a_new_context(original):
    install_shared_ssl_context()
    first = ssl.create_default_context()
    uninstall_shared_ssl_context()
    install_shared_ssl_context()
    assert ssl.create_default_context() is not first
