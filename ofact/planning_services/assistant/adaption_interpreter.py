# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file interprets a user request as a StateModel adaption proposal (ADR 0043).

Deterministic first: a request for another resource of a kind ("zweiter DTG-Drucker",
"duplicate the screen printer") becomes a ``new_resource`` proposal with that resource as
template. Only when no rule matches, an LLM (if available) maps the request to a kind and
its parameters; the result is always a proposal to confirm, never an applied change.

Usage example:
    result = interpret_adaption("Füge einen zweiten DTG-Drucker hinzu", state_model)
    if result.proposal is not None:
        findings = result.proposal.validate(state_model)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from ofact.planning_services.scenario_generation.adaption_proposals import (
    StateModelAdaptionProposal,
    adaption_kinds,
    proposal_from_dict,
)

# a request names an adaption of this kind
_RESOURCE_WORDS = (
    "zweit",
    "weiter",
    "zusätzlich",
    "zusaetzlich",
    "noch ein",
    "neue",
    "neuen",
    "dupliz",
    "kopie",
    "second",
    "another",
    "additional",
    "duplicate",
    "add",
    "füge",
)
_PRODUCT_WORDS = ("produkt", "product", "artikel", "variante des t-shirt")
# only a request with one of these hints is sent to the LLM (no call for chit-chat)
_ADAPTION_HINTS = (
    "ressource",
    "resource",
    "maschine",
    "machine",
    "station",
    "drucker",
    "printer",
    "kapazität",
    "kapazitaet",
    "capacity",
    "brauchen",
    "need",
)
# name parts that do not identify a resource
_GENERIC = {"ws", "sr", "nsr", "amr", "w", "s", "name", "et", "pa", "p"}


@dataclass
class AdaptionInterpretation:
    """Result of interpreting a request.

    Attributes:
        proposal: The proposal to show and confirm, or None.
        kind: The recognised adaption kind (also when it is not supported).
        origin: "deterministic", "llm" or "none".
        message: Why there is no proposal (unsupported kind, nothing recognised).
    """

    proposal: Optional[StateModelAdaptionProposal] = None
    kind: Optional[str] = None
    origin: str = "none"
    message: str = ""
    parameters: dict = field(default_factory=dict)


def _static_name(obj: Any) -> Optional[str]:
    names = (getattr(obj, "external_identifications", None) or {}).get("static_model")
    return str(names[0]).lstrip("_") if names else None


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-zäöüß0-9]+", text.lower().replace("_", " ")))


def _resource_keys(resource: Any) -> set[str]:
    parts = set((_static_name(resource) or "").lower().split("_"))
    parts |= _words(getattr(resource, "name", "") or "")
    return {p for p in parts if len(p) >= 3 and p not in _GENERIC}


def _template_of(text: str, state_model: Any) -> Optional[Any]:
    """The resource the request names, if exactly one fits best."""
    words = _words(text)
    scored = []
    for resource in state_model.get_all_resources():
        keys = _resource_keys(resource)
        score = sum(
            1
            for key in keys
            if key in words or any(w.startswith(key) or key in w for w in words)
        )
        if score:
            scored.append((score, resource))
    if not scored:
        return None
    best = max(score for score, _ in scored)
    winners = [resource for score, resource in scored if score == best]
    return winners[0] if len(winners) == 1 else None


def new_resource_name(template: str, state_model: Any) -> str:
    """A free name derived from the template (``dtg_printer_ws`` → ``dtg_printer2_ws``)."""
    used = {_static_name(r) for r in state_model.get_all_resources()}
    base, _, suffix = template.rpartition("_")
    for number in range(2, 100):
        candidate = f"{base}{number}_{suffix}" if base else f"{template}_{number}"
        if candidate not in used:
            return candidate
    raise ValueError(f"no free name for a copy of {template!r}")


def _deterministic(text: str, state_model: Any) -> AdaptionInterpretation:
    lowered = text.lower()
    if any(word in lowered for word in _PRODUCT_WORDS):
        return AdaptionInterpretation(
            kind="new_product",
            origin="deterministic",
            message="new_product is not supported yet",
        )
    if not any(word in lowered for word in _RESOURCE_WORDS):
        return AdaptionInterpretation()
    template = _template_of(text, state_model)
    if template is None:
        return AdaptionInterpretation()
    template_name = _static_name(template)
    parameters = {
        "kind": "new_resource",
        "name": new_resource_name(template_name, state_model),
        "template": template_name,
    }
    return AdaptionInterpretation(
        proposal=proposal_from_dict(parameters),
        kind="new_resource",
        origin="deterministic",
        parameters=parameters,
    )


_PROMPT = (
    "You map a request to a StateModel adaption. Supported kinds: {kinds}. "
    "Resources (static names): {resources}. Answer only JSON: "
    '{{"kind": <kind or "unsupported">, "template": <resource static name or null>, '
    '"name": <new static name or null>}}.'
)


def _with_llm(text: str, state_model: Any, llm: Any) -> AdaptionInterpretation:
    resources = sorted(
        filter(None, (_static_name(r) for r in state_model.get_all_resources()))
    )
    messages = [
        {
            "role": "system",
            "content": _PROMPT.format(
                kinds=", ".join(adaption_kinds()), resources=", ".join(resources)
            ),
        },
        {"role": "user", "content": text},
    ]
    try:
        answer = json.loads(llm.complete(messages, temperature=0.0))
    except (ValueError, TypeError):
        return AdaptionInterpretation(origin="llm", message="no usable LLM answer")
    kind = answer.get("kind")
    if kind in (None, "", "unsupported", "none"):
        return AdaptionInterpretation(origin="llm")  # not an adaption request
    if kind not in adaption_kinds():
        return AdaptionInterpretation(
            kind=kind, origin="llm", message=f"{kind} is not supported yet"
        )
    template = answer.get("template")
    if template not in resources:
        return AdaptionInterpretation(
            kind=kind, origin="llm", message=f"unknown resource {template!r}"
        )
    parameters = {
        "kind": kind,
        "name": answer.get("name") or new_resource_name(template, state_model),
        "template": template,
    }
    return AdaptionInterpretation(
        proposal=proposal_from_dict(parameters),
        kind=kind,
        origin="llm",
        parameters=parameters,
    )


def interpret_adaption(
    text: str, state_model: Any, llm: Optional[Any] = None
) -> AdaptionInterpretation:
    """Interpret ``text`` as a StateModel adaption of ``state_model``.

    Args:
        text: The user's request.
        state_model: The current StateModel.
        llm: A client with ``complete(messages, **kwargs) -> str``; used only when
            no deterministic rule matches and the text hints at an adaption.

    Returns:
        The interpretation; ``proposal`` is None when nothing applicable was found.
    """
    result = _deterministic(text, state_model)
    if result.origin != "none" or llm is None:
        return result
    if not any(hint in text.lower() for hint in _ADAPTION_HINTS):
        return result
    return _with_llm(text, state_model, llm)
