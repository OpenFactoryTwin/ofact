# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the per-scenario Replay registry shared by all ofact_ui modules.

One ``Replay`` per scenario prefix so several state models can be animated
side by side; the empty prefix is the shared instance used by the combined
app's factory_visualization playback. Moved verbatim from the legacy
``physical_model`` package (ADR 0016).

Singleton invariant (ADR 0016): every consumer imports this module under the
ONE canonical, fully-qualified spelling ``ofact_ui.modules.shared.replay_instance``.
The entry points mount two package roots (``ofact_ui.modules.X`` via the repo
root and bare ``modules.X`` via ``ofact_ui/`` on ``sys.path``); any other import
spelling would instantiate this module twice and silently split the
``_REPLAYS`` registry.

Usage example:
    from ofact_ui.modules.shared.replay_instance import get_replay

    get_replay("sa-s1").initialize(pe_list)
"""

from __future__ import annotations

from typing import Dict

from ofact.env.replay import Replay

_REPLAYS: Dict[str, Replay] = {}


def get_replay(prefix: str = "") -> Replay:
    """Return the ``Replay`` for one prefix, creating it on first access."""
    replay = _REPLAYS.get(prefix)
    if replay is None:
        replay = Replay()
        _REPLAYS[prefix] = replay
    return replay


def drop_replay(prefix: str) -> None:
    """Forget a prefix's ``Replay`` — call when a scenario is deleted."""
    _REPLAYS.pop(prefix, None)
