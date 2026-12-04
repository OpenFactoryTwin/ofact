# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is a pandas-free value-extraction module for event-log columns.

It reads one feature (e.g. a thread size, a raw diameter, a tool hint) out of
free-text cell values with a curated regular expression. Grouping
(``value_grouping``, ADR 0014) collapses wording variants of a value to a
canonical value; extraction keeps the column's meaning open and derives one
new, typed value per cell instead. Both share the contract shape
``original value -> result`` so the pipeline applies them the same way.

One extractor reads exactly one feature. Several features of the same
free-text column are several ``DataEntryMapping`` rows on that column, each
carrying its own ``EXTRACT_VALUE`` token with its own pattern; every row
owns its own target column, so the extractions do not interfere.

`ValueExtractor` is the deterministic rule core (pure stdlib ``re``):
the text is normalized first (line breaks and whitespace runs collapse to
one space, so a feature split over two lines stays matchable), the pattern
is searched, the capture group (or the whole match) is converted to the
configured type, and values without a match get ``default``. The core ships
no active patterns — every use curates its own; ``RULE_TEMPLATES`` holds
starting points for frequent notations (thread, diameter, dimensions, ...).

Usage:
    from preprocessing.value_extraction import (
        ValueExtractor, ValueExtractionConfig,
    )
    config = ValueExtractionConfig(
        name="thread_diameter_mm", pattern=r"M(\\d+)x[\\d.,]+", type="float"
    )
    ValueExtractor(config).extract(["Gewinde M176x4 mit Dichtung"])
    # -> {"Gewinde M176x4 mit Dichtung": 176.0}
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
_SUGGESTION_EXCERPT_CHARS = 200

ExtractionType = Literal["str", "float", "int", "bool"]
ExtractionOccurrence = Literal["first", "last", "min", "max"]

_TYPES: tuple[str, ...] = ("str", "float", "int", "bool")
_OCCURRENCES: tuple[str, ...] = ("first", "last", "min", "max")
_NUMERIC_TYPES: tuple[str, ...] = ("float", "int")


# Number with optional decimal part (point or comma) and the "x" of dimensions.
_N = r"\d+(?:[.,]\d+)?"
_X = r"\s*[xX×]\s*"

# Starting rules for frequent manufacturing notations (review UI templates):
# label, rule name, pattern, type, unit and optionally occurrence. They are
# starting points — every use adapts them to its own texts.
RULE_TEMPLATES: dict[str, dict] = {
    "thread": {
        "label": "Thread designation (M176x4)",
        "name": "thread",
        "pattern": r"\bM" + _N + _X + _N,
        "type": "str",
        "unit": "",
    },
    "thread_diameter": {
        "label": "Thread nominal diameter (M176x4 → 176)",
        "name": "thread_diameter_mm",
        "pattern": r"\bM(" + _N + ")" + _X + _N,
        "type": "float",
        "unit": "mm",
    },
    "thread_pitch": {
        "label": "Thread pitch (M176x4 → 4)",
        "name": "thread_pitch_mm",
        "pattern": r"\bM" + _N + _X + "(" + _N + ")",
        "type": "float",
        "unit": "mm",
    },
    "diameter": {
        "label": "Diameter (ø190 → 190)",
        "name": "diameter_mm",
        "pattern": r"[øØ⌀]\s*(" + _N + ")",
        "type": "float",
        "unit": "mm",
    },
    "length": {
        "label": "Length — 1st of A x B x C",
        "name": "length_mm",
        "pattern": "(" + _N + ")" + _X + _N + _X + _N,
        "type": "float",
        "unit": "mm",
    },
    "width": {
        "label": "Width — 2nd of A x B x C",
        "name": "width_mm",
        "pattern": _N + _X + "(" + _N + ")" + _X + _N,
        "type": "float",
        "unit": "mm",
    },
    "height": {
        "label": "Height — 3rd of A x B x C",
        "name": "height_mm",
        "pattern": _N + _X + _N + _X + "(" + _N + ")",
        "type": "float",
        "unit": "mm",
    },
    "angle": {
        "label": "Angle (20° → 20)",
        "name": "angle_deg",
        "pattern": "(" + _N + r")\s*°",
        "type": "float",
        "unit": "°",
    },
    "largest_mm": {
        "label": "Largest value directly before 'mm'",
        "name": "largest_mm",
        "pattern": "(" + _N + r")\s*mm\b",
        "type": "float",
        "unit": "mm",
        "occurrence": "max",
    },
    "marker": {
        "label": "Marker present ([WKZ] → True/False)",
        "name": "tool_required",
        "pattern": r"\[WKZ\]",
        "type": "bool",
        "unit": "",
    },
}


@dataclass
class ValueExtractionConfig:
    """Configuration for :class:`ValueExtractor` — one feature, one pattern.

    Attributes:
        name: Feature name for logs and reports (e.g. ``"raw_diameter_mm"``);
            the pipeline target column still comes from the mapping row.
        pattern: Regular expression searched in the normalized text. With
            one capture group (or a named group ``value``) the group is the
            extracted text; without a group the whole match is.
        type: Result type: ``"str"`` keeps the text, ``"float"``/``"int"``
            parse the first number in it (decimal comma accepted),
            ``"bool"`` is ``True`` on a match and ``False`` otherwise.
        occurrence: Which match counts when the pattern hits several times:
            ``"first"``, ``"last"``, or for numeric types ``"min"``/``"max"``.
        unit: Unit of the extracted value, documentation only (no
            conversion), e.g. ``"mm"``.
        ignore_case: Match case-insensitively.
        normalize_whitespace: Collapse line breaks and whitespace runs to a
            single space before matching.
        default: Result for values without a match (``bool`` ignores it and
            returns ``False``).

    Raises:
        ValueError: On an empty name, a pattern that does not compile or has
            more than one unnamed capture group, an unknown type or
            occurrence, or ``min``/``max`` on a non-numeric type.
    """

    name: str
    pattern: str
    type: ExtractionType = "str"
    occurrence: ExtractionOccurrence = "first"
    unit: str | None = None
    ignore_case: bool = True
    normalize_whitespace: bool = True
    default: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.pattern, str) or not self.pattern:
            raise ValueError(f"{self.name}: pattern must be a non-empty string")
        try:
            compiled = re.compile(self.pattern)
        except re.error as exc:
            raise ValueError(f"{self.name}: pattern does not compile: {exc}") from exc
        if "value" not in compiled.groupindex and compiled.groups > 1:
            raise ValueError(
                f"{self.name}: pattern has {compiled.groups} capture groups; use"
                " one group, a named group (?P<value>...), or non-capturing"
                " groups (?:...)"
            )
        if self.type not in _TYPES:
            raise ValueError(f"{self.name}: type must be one of {_TYPES}")
        if self.occurrence not in _OCCURRENCES:
            raise ValueError(f"{self.name}: occurrence must be one of {_OCCURRENCES}")
        if self.occurrence in ("min", "max") and self.type not in _NUMERIC_TYPES:
            raise ValueError(
                f"{self.name}: occurrence {self.occurrence!r} needs a numeric type"
            )


class ValueExtractor:
    """Extract one typed feature from free-text values with a regex rule.

    The extractor is pandas-free: it operates on plain strings and returns a
    ``dict[str, Any]`` mapping each distinct original value to its extracted
    value (or ``default`` when nothing matched).
    """

    def __init__(self, config: ValueExtractionConfig):
        """Initialize the extractor.

        Args:
            config: The feature's extraction rule.
        """
        self.config = config
        flags = re.IGNORECASE if config.ignore_case else 0
        self._pattern = re.compile(config.pattern, flags)

    def extract(self, values: list[str]) -> dict[str, Any]:
        """Extract the feature from every distinct value.

        Args:
            values: Cell values; duplicates are processed once.

        Returns:
            Mapping ``original value -> extracted value`` for every distinct
            input value; values without a match map to ``default``
            (``False`` for ``bool``).
        """
        result: dict[str, Any] = {}
        for value in dict.fromkeys(values):
            result[value] = self.extract_one(value)
        matched = sum(
            1 for extracted in result.values() if extracted not in (None, False)
        )
        logger.info(
            "value extraction %r: %d of %d distinct values matched",
            self.config.name,
            matched,
            len(result),
        )
        return result

    def extract_one(self, value: str) -> Any:
        """Extract the feature from one value.

        Args:
            value: One cell value.

        Returns:
            The converted match, or ``default`` (``False`` for ``bool``).
        """
        text = normalize_text(value) if self.config.normalize_whitespace else value
        candidates = [
            self._match_text(match) for match in self._pattern.finditer(text)
        ]
        if self.config.type == "bool":
            return bool(candidates)
        converted = [
            parsed
            for parsed in (self._convert(candidate) for candidate in candidates)
            if parsed is not None
        ]
        if not converted:
            return self.config.default
        if self.config.occurrence == "last":
            return converted[-1]
        if self.config.occurrence == "min":
            return min(converted)
        if self.config.occurrence == "max":
            return max(converted)
        return converted[0]

    @staticmethod
    def _match_text(match: re.Match) -> str:
        """Return the extracted text of one match (group or whole match)."""
        if "value" in match.re.groupindex:
            return match.group("value") or ""
        if match.re.groups == 1:
            return match.group(1) or ""
        return match.group(0)

    def _convert(self, text: str) -> Any:
        """Convert one matched text to the configured type.

        Returns:
            The converted value, or ``None`` when a numeric type finds no
            number in the text (such a match is skipped).
        """
        if self.config.type == "str":
            return text.strip()
        number = _NUMBER_RE.search(text)
        if number is None:
            return None
        parsed = float(number.group(0).replace(",", "."))
        return int(parsed) if self.config.type == "int" else parsed


def normalize_text(value: str) -> str:
    """Collapse line breaks and whitespace runs to single spaces.

    Args:
        value: Raw cell text (may span several lines).

    Returns:
        The text on one line, stripped.
    """
    return _WHITESPACE_RE.sub(" ", value).strip()


def extraction_report(
    values: list[str], configs: list[ValueExtractionConfig]
) -> list[dict[str, Any]]:
    """Tabulate several extraction rules over the same values (review helper).

    One row per distinct value with one column per rule, so a reviewer sees
    at a glance which features each free text yields. Read-only; the
    pipeline never calls it.

    Args:
        values: Cell values of one column.
        configs: The rules to apply; names must be unique.

    Returns:
        Rows ``{"value": ..., <name>: <extracted>, ...}`` in first-seen order.

    Raises:
        ValueError: If two rules share a name.
    """
    names = [config.name for config in configs]
    if len(names) != len(set(names)):
        raise ValueError("extraction rule names must be unique")
    extracted = {
        config.name: ValueExtractor(config).extract(values) for config in configs
    }
    return [
        {"value": value, **{name: extracted[name][value] for name in names}}
        for value in dict.fromkeys(values)
    ]


def _suggestion_excerpt(response: str) -> str:
    """Bound a raw suggestion response for error messages."""
    if len(response) <= _SUGGESTION_EXCERPT_CHARS:
        return response
    return response[:_SUGGESTION_EXCERPT_CHARS] + " ..."


def _suggestion_messages(
    description: str, sample_values: list[str]
) -> list[dict[str, str]]:
    """Build the one-message prompt for :func:`suggest_extraction_rule`.

    Args:
        description: What to extract, in the caller's own words.
        sample_values: Distinct column values to show the model.

    Returns:
        A one-message chat for a ``complete(messages, **kwargs)`` client.
    """
    prompt = (
        "You are drafting one feature-extraction rule for a data"
        " pipeline. The rule is a Python regular expression (module"
        " `re`) applied to free-text column values; the part in one"
        " capturing group (or the whole match, if there is no group)"
        " becomes the extracted value.\n"
        "\n"
        f"Feature wanted: {description.strip()}\n"
        "\n"
        "Sample column values (JSON list, representative, not"
        " exhaustive):\n"
        + json.dumps(sample_values, ensure_ascii=False)
        + "\n\n"
        "Rules for the pattern:\n"
        "- Valid Python `re` syntax.\n"
        "- At most one capturing group, or a named group"
        " `(?P<value>...)` — that part (or the whole match without a"
        " group) is what gets extracted.\n"
        "- Prefer a pattern that actually matches some of the sample"
        " values above over a generic one that matches none of them.\n"
        "- `type` is exactly one of \"str\", \"float\", \"int\", \"bool\".\n"
        "- `unit` is documentation only (e.g. \"mm\"); omit the key, or"
        ' leave it "", when the feature has no unit.\n'
        "\n"
        "Respond with exactly one JSON object and nothing else — no"
        " markdown, no explanation:\n"
        '{"name": "...", "pattern": "...", "type": "...", "unit": "..."}'
    )
    return [{"content": prompt, "role": "user"}]


def suggest_extraction_rule(
    description: str,
    sample_values: list[str],
    client: Any,
    max_samples: int = 25,
) -> dict[str, Any]:
    """Ask an LLM to draft an extraction rule from a short description.

    Exploratory, not reproducible: the same description and samples can
    give a different pattern on a repeat call, unlike the fixed
    ``RULE_TEMPLATES``. The caller still has to test the result against
    the real cached values before trusting it (``ValueExtractor.extract``
    / ``extraction_report``) — this only drafts the step-2 fields,
    nothing beyond the suggestion itself is computed.

    Args:
        description: What to extract, in the caller's own words (e.g.
            "the diameter in mm").
        sample_values: Distinct column values to show the model; capped
            to ``max_samples`` (first N after de-duplication — the
            caller decides how representative that order is, e.g. by
            shuffling the cached values beforehand).
        client: Any object with ``complete(messages, **kwargs) -> str``
            (the same structural seam as ``LlmLabellerClient`` in
            ``value_grouping``); injected by the caller so this module
            stays free of the LLM client import (ADR 0014 Decision 10).
        max_samples: Upper bound of ``sample_values`` sent to the model.

    Returns:
        A dict with the keys ``name``, ``pattern``, ``type`` and,
        if the model gave one, ``unit`` — ready to pass into
        ``ValueExtractionConfig``.

    Raises:
        ValueError: On an empty description, no sample values, a
            missing client (no api key configured), a response that is
            not one well-formed JSON object with the required keys, or
            a resulting pattern/type that ``ValueExtractionConfig``
            itself rejects.
    """
    if not description or not description.strip():
        raise ValueError("description must not be empty")
    if not sample_values:
        raise ValueError("sample_values must not be empty")
    if client is None:
        raise ValueError(
            "No api key configured (get_llm_client() is None) — LLM rule"
            " suggestion is disabled."
        )
    samples = list(dict.fromkeys(sample_values))[:max_samples]
    messages = _suggestion_messages(description, samples)
    response = client.complete(messages, temperature=0.0)
    start, end = response.find("{"), response.rfind("}")
    payload = response[start : end + 1] if 0 <= start < end else response
    try:
        document = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"rule suggestion response is not valid JSON ({error});"
            f" response: {_suggestion_excerpt(response)!r}"
        ) from None
    if not isinstance(document, dict):
        raise ValueError(
            "rule suggestion response is not one JSON object;"
            f" response: {_suggestion_excerpt(response)!r}"
        )
    missing = [key for key in ("name", "pattern", "type") if key not in document]
    if missing:
        raise ValueError(
            f"rule suggestion response is missing {missing};"
            f" response: {_suggestion_excerpt(response)!r}"
        )
    suggestion: dict[str, Any] = {
        "name": document["name"],
        "pattern": document["pattern"],
        "type": document["type"],
    }
    unit = document.get("unit")
    if isinstance(unit, str) and unit:
        suggestion["unit"] = unit
    # Validate eagerly so a broken suggestion fails here, with the
    # response attached, instead of surfacing as a cryptic error once
    # the fields are already filled into the form.
    try:
        ValueExtractionConfig(**suggestion)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"rule suggestion is not usable ({error});"
            f" response: {_suggestion_excerpt(response)!r}"
        ) from None
    return suggestion
