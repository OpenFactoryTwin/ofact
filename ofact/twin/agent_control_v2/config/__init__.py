# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the config package for agent_control_v2.

It holds the OPA release-configuration schema (``release_config.py``): the
frozen ``ReleaseConfig`` value object, its section dataclasses, adapters and
validation framework (ADR 0010). First-class layer, sibling to ``agents/`` /
``behaviours/`` / ``states/`` / ``utils/`` / ``services/``.

Usage example:
    from ofact.twin.agent_control_v2.config.release_config import ReleaseConfig
"""
