# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the per-agent context package for agent_control_v2.

It re-exports the context submodules (``resource``, ``shared``, ``order``) so
the package exposes them as attributes. Re-export is submodule-only; individual
classes are not re-exported, preserving the test-time injection of
``WorkOrder`` / ``NegotiationProgress`` stubs onto the package namespace.

Usage example:
    from ofact.twin.agent_control_v2.agent_context import resource
    ctx = resource.OrderPoolContext(...)
"""

from . import order, resource, shared

__all__ = ["order", "resource", "shared"]
