# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the pytest conftest for agent_control_v2 tests.

It patches ``ofact.helpers.setup_dual_logger`` to point at the real
implementation in ``ofact.twin.utils`` so that v2 modules with a pre-existing
broken import (out of scope for T-0038) can be imported during test collection,
and it re-exports the ``mini_factory`` fixture of the v2 simulation execution
tests (real StateModel objects and processes).

Usage example:
    # Placed automatically by pytest before any test module in this directory.
"""

import ofact.helpers
from ofact.twin.utils import setup_dual_logger

ofact.helpers.setup_dual_logger = setup_dual_logger

from ofact.env.simulation.v2.tests.conftest import (  # noqa: E402, F401
    agv_carrier_factory,
    box_carrier_factory,
    mini_factory,
)
