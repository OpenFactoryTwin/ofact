# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# Copyright (c) 2026

"""This file is the testing behaviours package init.

It marks ``ofact/twin/agent_control_v2/behaviours/testing/`` as a package so
that ``ResourceAgent`` can import ``WaitUntilSimStartedThenTriggerSupplyCFP``
(see ADR 0012, Decision 3). The package holds thin test/trigger shims, not
production negotiation logic.

Usage:

    from ofact.twin.agent_control_v2.behaviours.testing.inject_cfp import (
        WaitUntilSimStartedThenTriggerSupplyCFP,
    )
"""
