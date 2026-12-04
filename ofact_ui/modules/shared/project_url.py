# This file was developed with AI assistance.
"""
Shared URL helpers for all OFacT sub-apps.

The main app (port 8050) puts the current selection into the address of
whichever sub-app it loads in the iframe, e.g.

    http://localhost:8051?project=bicycle_world

Each sub-app reads the values it cares about and ignores the rest.
This keeps the sidebar generic — it never needs to know how any
sub-app stores its state internally.
"""

from typing import Optional
from urllib.parse import parse_qs


def get_param(search: Optional[str], name: str) -> Optional[str]:
    """
    Pull a single value out of a query string.

    get_param('?project=bicycle_world', 'project')  ->  'bicycle_world'
    get_param('', 'project')                        ->  None
    get_param(None, 'project')                      ->  None
    get_param('?mode=manual', 'project')            ->  None  (param absent)
    """
    if not search:
        return None

    values = parse_qs(search.lstrip("?")).get(name) or []
    if not values:
        return None
    value = (values[0] or "").strip()
    return value or None


def get_params(search: Optional[str]) -> dict:
    """All query values as a flat dict. Useful when an app reads several."""
    if not search:
        return {}

    parsed = parse_qs(search.lstrip("?"))
    return {k: (v[0] or "").strip() for k, v in parsed.items() if v and v[0].strip()}
