# This file was developed with AI assistance.
"""
Color utilities for the scenario system.

This is the single source of truth for all color logic.
No hex codes or rgba strings should appear anywhere else in the codebase.
"""

import random
from typing import List, Dict

# The maximum number of scenarios a user can create; pre-registering callbacks
# for all of them at startup is required by Dash. Set once in the callback
# factory, which creates the column prefixes (re-exported here).
from ofact_ui.modules.shared.callback_factory import MAX_SCENARIOS as MAX_SCENARIOS


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """
    Convert a hex color string to an rgba() CSS value.

    Example: hex_to_rgba('#0d6efd', 0.08) → 'rgba(13,110,253,0.08)'

    We do this in one place so no rgba strings are ever hardcoded
    elsewhere in the project.
    """
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def pick_color(color_pool: List[str], active_colors: List[str]) -> str:
    """
    Pick a color from the pool that hasn't been overused.

    The rule is simple:
    - Don't pick a color that's already used 2 or more times
    - If everything in the pool is used equally, pick the least-used one randomly

    This way users get visual variety without us being too strict about it.

    Args:
        color_pool:    list of hex colors available (from dashboard_config.yaml)
        active_colors: list of colors currently in use by existing scenarios
    """
    if not color_pool:
        return "#6c757d"  # fallback gray if pool is somehow empty

    # Count usage of each color in currently active scenarios
    counts = {c: active_colors.count(c) for c in color_pool}
    available = [c for c, n in counts.items() if n < 2]

    # If every color has been used twice already, just use the least used
    if not available:
        min_count = min(counts.values())
        available = [c for c, n in counts.items() if n == min_count]

    return random.choice(available)


def build_initial_scenario_state(config: Dict) -> Dict:
    """
    Create the starting value for the scenarios-state-store.

    This is called at page load time in builder.py instead of hardcoding
    data in the YAML, because we need a real timestamp as the scenario label.

    The returned dict structure:
    {
        'created': {
            's1': {
                'label':        '14:32:05',       ← timestamp when created
                'color':        '#0d6efd',         ← hex color assigned
                'color_bg':     'rgba(..., 0.08)', ← light background tint
                'color_border': 'rgba(..., 0.18)', ← slightly darker border
            }
        },
        'slot1':   's1',   ← left column shows this scenario
        'slot2':   None,   ← right column hidden at start
        'next_id': 2,      ← next scenario will be s2
    }
    """
    return {
        "created": {},
        "slot1": None,
        "slot2": None,
        "next_id": 1,
    }
