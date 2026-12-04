# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the shared default SSL context of the v2 in-process runtime (ADR 0025).

spade builds a slixmpp client per agent, whose constructor calls
``ssl.create_default_context()`` and loads the system certificate store. In the
in-process runtime that client is replaced before it connects, so one context
built once serves all agents. Calls with arguments pass through unchanged.

Example:
    install_shared_ssl_context()
    try:
        ...  # start in-process agents
    finally:
        uninstall_shared_ssl_context()
"""

import ssl
from typing import Any, Callable, Optional

_original: Optional[Callable[..., ssl.SSLContext]] = None
_shared: Optional[ssl.SSLContext] = None
_installs = 0


def _shared_default_context(*args: Any, **kwargs: Any) -> ssl.SSLContext:
    global _shared
    if args or kwargs:
        return _original(*args, **kwargs)
    if _shared is None:
        _shared = _original()
    return _shared


def install_shared_ssl_context() -> None:
    """Serve ``ssl.create_default_context()`` without arguments from one shared context.

    Reference-counted: every install needs one ``uninstall_shared_ssl_context``.
    """
    global _original, _installs
    if _installs == 0:
        _original = ssl.create_default_context
        ssl.create_default_context = _shared_default_context
    _installs += 1


def uninstall_shared_ssl_context() -> None:
    """Undo one install; the last one restores the original function."""
    global _original, _shared, _installs
    if _installs == 0:
        return
    _installs -= 1
    if _installs == 0:
        ssl.create_default_context = _original
        _original = None
        _shared = None
