# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the pytest conftest of the change handler tests.

It reuses the ``mini_factory`` fixture of the v2 simulation execution tests
(real StateModel objects and processes).

Example:
    def test_something(mini_factory):
        ...
"""

from ofact.env.simulation.v2.tests.conftest import mini_factory  # noqa: F401
