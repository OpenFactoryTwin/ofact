# This file was developed with AI assistance.
"""
#############################################################
This program and the accompanying materials are made available under the
terms of the Apache License, Version 2.0 which is available at
https://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
License for the specific language governing permissions and limitations
under the License.

SPDX-License-Identifier: Apache-2.0
#############################################################

LLM-callable tools for the Data Integration Assistant.

Provides the tool-use interface between the LLM and the OFacT domain model.
Each public function can be used standalone or orchestrated by the
IntegrationAssistant (Batch 4).

Public API
----------
    get_vocabulary()             → Structured EventLog standard vocabulary dict.
    propose_integration()        → LLM-driven ColumnMappingProposals for a source.
    build_integration_proposal() → Assembles the final MappingProposal.

LLM Client interface
--------------------
    Any object implementing LLMClientProtocol.complete() can be passed to
    propose_integration().  Example (OpenAI):

        class OpenAIClient:
            def complete(self, messages, **kwargs) -> str:
                import openai
                resp = openai.chat.completions.create(
                    model=kwargs.get("model", "gpt-4o"),
                    messages=messages,
                    temperature=kwargs.get("temperature", 0.2),
                    response_format=kwargs.get("response_format"),
                )
                return resp.choices[0].message.content

Prompt design
-------------
    System:   OFacT vocabulary (classes, attributes, handling) + JSON schema.
    User:     SourceSummary.to_llm_context() output.
    Response: JSON parsed by _parse_llm_response(); vocabulary strings validated.

Error handling
--------------
    Parse failures:   confidence penalty applied; notes field annotated.
    LLM API errors:   re-raised with source path context added.
    Empty summaries:  empty proposal list + UNKNOWN metadata returned.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

from ofact.env.data_integration.integration_assistant.proposal import (
    ColumnMappingProposal,
    MappingProposal,
)
from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    SourceSummary,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EVENT_LOG_ATTRIBUTE_CLASSES,
    EventLogResourceAttributes,
    EventLogStandardClasses,
    EventLogStandardHandling,
)

logger = logging.getLogger(__name__)


# ── LLM Client Protocol ────────────────────────────────────────────────────────


@runtime_checkable
class LLMClientProtocol(Protocol):
    """
    Protocol for LLM client implementations used by propose_integration().

    Any object that provides a compatible complete() method can be passed
    as *llm_client* — no inheritance required.

    Example (OpenAI SDK ≥ 1.0):
        class OpenAIClient:
            def __init__(self, model: str = "gpt-4o") -> None:
                self._model = model

            def complete(
                self,
                messages: list[dict[str, str]],
                **kwargs: Any,
            ) -> str:
                import openai
                resp = openai.chat.completions.create(
                    model=kwargs.get("model", self._model),
                    messages=messages,
                    temperature=kwargs.get("temperature", 0.2),
                    max_tokens=kwargs.get("max_tokens", 4096),
                )
                return resp.choices[0].message.content
    """

    def complete(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> str:
        """
        Send messages to the LLM and return the response text.

        Args:
            messages: Chat messages in OpenAI format:
                      [{"role": "system"|"user"|"assistant", "content": "…"}]
            **kwargs: Optional backend parameters forwarded as-is
                      (model, temperature, max_tokens, …).

        Returns:
            str: Raw LLM response text (expected to contain a JSON object).

        Raises:
            Exception: On any LLM API error.
        """
        ...


# ── Vocabulary ─────────────────────────────────────────────────────────────────


def get_vocabulary() -> dict[str, list[dict[str, str]]]:
    """
    Return the complete OFacT EventLog standard vocabulary as a structured dict.

    The vocabulary covers all valid values for DataEntryMapping fields:
        state_model_class, state_model_attribute, handling.

    Used by:
        - _build_system_prompt(): embedded in the LLM system prompt.
        - Assistant UI:             dropdown menus for manual editing.
        - Validation:             _VALID_* sets (computed once at module load).

    Returns:
        dict with three keys, each a list of {name, string, description} dicts:
            "classes"          — EventLogStandardClasses members
            "attributes"       — every attribute class except EventLogResourceAttributes
            "handling_options" — EventLogStandardHandling members

    Example:
        vocab = get_vocabulary()
        vocab["classes"][0]
        # {"name": "ORDER", "string": "Order'",
        #  "description": "Unique identifier for an order."}
    """
    classes = [
        {
            "name": member.name,
            "string": member.string,
            "description": member.description,
        }
        for member in EventLogStandardClasses
    ]

    attributes = [
        {
            "name": member.name,
            "string": member.string,
            "description": member.description,
        }
        for attribute_class in EVENT_LOG_ATTRIBUTE_CLASSES
        if attribute_class is not EventLogResourceAttributes
        for member in attribute_class
    ]

    handling_options = [
        {
            "name": member.name,
            "string": member.string,
            "description": member.description,
        }
        for member in EventLogStandardHandling
    ]

    return {
        "classes": classes,
        "attributes": attributes,
        "handling_options": handling_options,
    }


# ── Prompt builders (private) ──────────────────────────────────────────────────


def _build_vocabulary_section(vocabulary: dict) -> str:
    """Render the vocabulary as a compact reference block for the LLM."""
    lines: list[str] = ["## OFacT EventLog Standard Vocabulary\n"]

    lines.append("### state_model_class  (use exact string, incl. apostrophe):")
    for item in vocabulary["classes"]:
        lines.append(f"  '{item['string']}' — {item['description']}")

    lines.append("\n### state_model_attribute  (use exact string):")
    for item in vocabulary["attributes"]:
        lines.append(f"  '{item['string']}' — {item['description']}")

    lines.append("\n### handling  (use exact string, or null):")
    for item in vocabulary["handling_options"]:
        lines.append(f"  '{item['string']}' — {item['description']}")

    return "\n".join(lines)


def _build_system_prompt(vocabulary: dict) -> str:
    """
    Build the LLM system prompt for the mapping task.

    Embeds:
        - The complete OFacT vocabulary (classes / attributes / handling).
        - Source type hint definitions.
        - The expected JSON response schema.
        - Explicit mapping rules to minimise hallucination.

    Args:
        vocabulary: Dict returned by get_vocabulary().

    Returns:
        str: Ready-to-use system prompt.
    """
    vocab_section = _build_vocabulary_section(vocabulary)

    return (
        "You are an expert in the OFacT Digital Twin framework for manufacturing "
        "data integration.\n\n"
        "Your task: propose mappings from columns in an external data file to the "
        "OFacT EventLog standard so the data can be ingested by the pipeline.\n\n"
        f"{vocab_section}\n\n"
        "## Source Type Hints\n"
        "Identify the most likely source type:\n"
        "  EVENT_LOG       — manufacturing event log "
        "(timestamps + process / order / resource columns)\n"
        "  BOM             — Bill of Materials / Stückliste "
        "(part / material columns; no timestamps)\n"
        "  LAYOUT          — machine / resource floor plan "
        "(resource / station columns; no timestamps)\n"
        "  PROCESS_CATALOG — static process catalog "
        "(process names + durations; no execution data)\n"
        "  UNKNOWN         — cannot determine source type\n\n"
        "## Response Format\n"
        "Respond ONLY with a single valid JSON object — no markdown fences, "
        "no additional text:\n"
        "{\n"
        '  "source_type_hint":   "EVENT_LOG|BOM|LAYOUT|PROCESS_CATALOG|UNKNOWN",\n'
        '  "overall_confidence": <float 0.0–1.0>,\n'
        '  "notes":              "<brief observations about the source>",\n'
        '  "column_mappings": [\n'
        "    {\n"
        '      "external_column":       "<exact original column name>",\n'
        '      "state_model_class":     "<class string from vocab above, or null>",\n'
        '      "state_model_attribute": "<attribute string from vocab above, or null>",\n'
        '      "handling":              "<handling string from vocab above, or null>",\n'
        '      "confidence":            <float 0.0–1.0>,\n'
        '      "mandatory":             <true|false>,\n'
        '      "value":                 "<static value, or null>",\n'
        '      "time_filter":           "<group name e.g. \\"time\\", or null>",\n'
        '      "notes":                 "<brief explanation>"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "## Mapping Rules\n"
        "1. Map EVERY column — even unknown ones "
        "(set class/attribute/handling to null, confidence low).\n"
        "2. Copy string values EXACTLY from the vocabulary — including the "
        'trailing apostrophe in class strings (e.g. "Order\'").\n'
        "3. Timestamp columns → class='ProcessExecution'', "
        "attribute='executed_start_time' OR 'executed_end_time'.\n"
        "4. ID columns → use the class only; leave attribute as null.\n"
        "5. mandatory=true only when a missing value invalidates the whole row.\n"
        '6. time_filter → set to "time" for datetime columns used to filter '
        "rows by date range.\n"
        "7. value → set only for columns absent from the data (static constants "
        "assigned to all rows).\n"
        "8. handling → 'Number of Referenced Objects' for quantity / count columns.\n"
    )


def _build_user_prompt(source_summary: SourceSummary) -> str:
    """
    Build the user prompt from the SourceSummary context.

    Embeds the SourceSummary.to_llm_context() output (column names, dtypes,
    sample rows for structured sources; truncated raw text for documents).

    Args:
        source_summary: The source to analyse.

    Returns:
        str: User prompt ready for the LLM.
    """
    return (
        "Please propose OFacT EventLog mappings for the following data source.\n\n"
        + source_summary.to_llm_context(max_text_chars=3_000)
        + "\n\nMap every column and respond ONLY with the JSON object."
    )


def _extract_json_block(text: str) -> str:
    """
    Extract the first balanced top-level JSON object from *text*.

    Robust against trailing prose and ```json fences. Uses brace counting
    (respecting string literals) instead of a greedy `\\{.*\\}` regex, which
    fails on nested/multiple objects.
    """
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start = cleaned.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found. Preview: {text[:300]!r}")

    depth, in_str, escape = 0, False, False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[start : i + 1]
    raise ValueError(f"Unbalanced JSON. Preview: {text[:300]!r}")


def _parse_llm_response(
    response_text: str,
) -> tuple[list[ColumnMappingProposal], dict[str, Any]]:
    """
    Parse the LLM response into ColumnMappingProposals + metadata.

    Works with both structured-output backends (already-valid JSON) and
    free-text backends (JSON embedded in prose). Vocabulary validation is
    delegated to ColumnMappingProposal.validate().
    """
    block = _extract_json_block(response_text)
    try:
        data: dict = json.loads(block)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"JSON decode error: {exc}\nPreview: {response_text[:300]!r}"
        ) from exc

    proposals: list[ColumnMappingProposal] = []
    for col_data in data.get("column_mappings", []):
        col = ColumnMappingProposal(
            external_column=str(col_data.get("external_column", "")),
            state_model_class=col_data.get("state_model_class"),
            state_model_attribute=col_data.get("state_model_attribute"),
            handling=col_data.get("handling"),
            confidence=float(col_data.get("confidence", 0.5)),
            mandatory=bool(col_data.get("mandatory", False)),
            value=col_data.get("value"),
            time_filter=col_data.get("time_filter"),
            notes=str(col_data.get("notes", "")),
        )
        penalty = col.validate()
        col.confidence = round(max(0.0, col.confidence + penalty), 4)
        if penalty < 0:
            col.notes += " [Warning: invalid vocabulary strings corrected to null]"
        proposals.append(col)

    metadata: dict[str, Any] = {
        "source_type_hint": str(data.get("source_type_hint", "UNKNOWN")),
        "overall_confidence": float(data.get("overall_confidence", 0.5)),
        "notes": str(data.get("notes", "")),
    }
    return proposals, metadata


### ── Public tools ───────────────────────────────────────────────────────────────


_HTTP_STATUS_REASONS = {
    401: "the API key was rejected - check api_key in .env",
    403: "the API key has no access - check api_key in .env",
    404: "model or endpoint not found - check model_text and api_endpoint in .env",
    429: "rate limit or quota of the LLM endpoint reached - retry later",
}


def _describe_llm_error(exc: Exception) -> str:
    """Return a readable reason for a failed LLM call.

    Args:
        exc: The exception raised by the LLM client.

    Returns:
        The reason, followed by the exception type and a shortened message.
    """
    status_code = getattr(exc, "status_code", None)
    exception_name = type(exc).__name__
    if isinstance(status_code, int):
        if status_code in _HTTP_STATUS_REASONS:
            reason = _HTTP_STATUS_REASONS[status_code]
        elif status_code >= 500:
            reason = "the LLM server failed - retry later"
        else:
            reason = "the LLM endpoint rejected the request"
        reason = f"{reason} (HTTP {status_code})"
    elif "Timeout" in exception_name:
        reason = "the LLM endpoint did not answer in time"
    elif "Connection" in exception_name:
        reason = "the LLM endpoint is unreachable - check api_endpoint and network"
    else:
        reason = "unexpected error of the LLM client"
    detail = " ".join(str(exc).split())[:200]
    return f"{reason} [{exception_name}: {detail}]" if detail else reason


def propose_integration(
    source_summary: SourceSummary,
    llm_client: LLMClientProtocol,
    vocabulary: Optional[dict] = None,
    use_structured_output: bool = True,
    max_retries: int = 1,
    **llm_kwargs: Any,
) -> tuple[list[ColumnMappingProposal], dict[str, Any]]:
    """
    Use the LLM to propose column mappings for a data source.

    When *use_structured_output* is True, the JSON schema is forwarded via
    `response_format` so compatible backends guarantee valid JSON. On a parse
    failure the call is retried up to *max_retries* times with an explicit
    "return valid JSON only" reminder before giving up.
    """
    if not source_summary.is_ok:
        logger.warning(
            "propose_integration: SourceSummary error — %s", source_summary.error
        )
        return [], {
            "source_type_hint": "UNKNOWN",
            "overall_confidence": 0.0,
            "notes": f"SourceSummary error: {source_summary.error}",
        }

    if vocabulary is None:
        vocabulary = get_vocabulary()

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _build_system_prompt(vocabulary)},
        {"role": "user", "content": _build_user_prompt(source_summary)},
    ]

    if use_structured_output:
        llm_kwargs.setdefault(
            "response_format",
            {"type": "json_schema", "json_schema": get_mapping_json_schema()},
        )

    source_name = Path(source_summary.source_path).name
    logger.info(
        "propose_integration: calling LLM for '%s' (%d columns).",
        source_name,
        len(source_summary.columns),
    )

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response_text = llm_client.complete(messages, **llm_kwargs)
        except Exception as exc:
            # re-creating the SDK exception type fails for openai status errors
            # (keyword-only response/body), which hid the real cause
            raise RuntimeError(
                f"LLM call failed for '{source_name}': {_describe_llm_error(exc)}"
            ) from exc

        try:
            proposals, metadata = _parse_llm_response(response_text)
            logger.info(
                "propose_integration: %d proposals for '%s' (type=%s, conf=%.2f).",
                len(proposals),
                source_name,
                metadata.get("source_type_hint", "?"),
                metadata.get("overall_confidence", 0.0),
            )
            return proposals, metadata
        except ValueError as exc:
            last_exc = exc
            logger.warning(
                "propose_integration: parse failed (attempt %d/%d): %s",
                attempt + 1,
                max_retries + 1,
                exc,
            )
            messages.append({"role": "assistant", "content": response_text})
            messages.append(
                {
                    "role": "user",
                    "content": "Your previous reply was not valid JSON. "
                    "Reply again with ONLY the JSON object, no prose.",
                }
            )

    raise ValueError(
        f"propose_integration: no valid JSON after {max_retries + 1} attempts "
        f"for '{source_name}'. Last error: {last_exc}"
    )


def build_integration_proposal(
    source_summary: SourceSummary,
    column_proposals: list[ColumnMappingProposal],
    source_type_hint: str = "UNKNOWN",
    overall_confidence: float = 0.0,
    notes: str = "",
) -> MappingProposal:
    """
    Assemble a MappingProposal from a list of ColumnMappingProposals.

    Typically the last step after propose_integration() or
    DeterministicMappingHandler.match() — produces the structured output
    the agent returns to the user or persists.

    When *overall_confidence* is 0.0, it is computed as the mean
    confidence of all matched (state_model_class is not None) proposals.

    Args:
        source_summary:     Original SourceSummary (provides path and name).
        column_proposals:   Per-column proposals.
        source_type_hint:   Detected source type string (e.g. "EVENT_LOG").
        overall_confidence: Aggregate confidence for the whole proposal.
        notes:              Human-readable summary / observations.

    Returns:
        MappingProposal ready for display, human editing, or Excel export.

    Example:
        proposals, meta = propose_integration(summary, llm_client)
        proposal = build_integration_proposal(summary, proposals, **meta)
    """
    if overall_confidence == 0.0 and column_proposals:
        matched = [p for p in column_proposals if p.state_model_class is not None]
        if matched:
            overall_confidence = sum(p.confidence for p in matched) / len(matched)

    return MappingProposal(
        source_path=source_summary.source_path,
        source_name=Path(source_summary.source_path).stem,
        column_proposals=column_proposals,
        overall_confidence=round(overall_confidence, 4),
        source_type_hint=source_type_hint,
        notes=notes,
    )


def get_mapping_json_schema() -> dict:
    """
    JSON schema for the mapping response, usable with OpenAI/Anthropic
    structured-output modes (response_format={"type": "json_schema", ...}).

    Keeping the schema here lets modern LLM backends *guarantee* valid JSON,
    eliminating the fragile regex extraction in _parse_llm_response().
    """
    return {
        "name": "ofact_mapping_proposal",
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "source_type_hint",
                "overall_confidence",
                "notes",
                "column_mappings",
            ],
            "properties": {
                "source_type_hint": {
                    "type": "string",
                    "enum": [
                        "EVENT_LOG",
                        "BOM",
                        "LAYOUT",
                        "PROCESS_CATALOG",
                        "UNKNOWN",
                    ],
                },
                "overall_confidence": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "notes": {"type": "string"},
                "column_mappings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["external_column", "confidence"],
                        "properties": {
                            "external_column": {"type": "string"},
                            "state_model_class": {"type": ["string", "null"]},
                            "state_model_attribute": {"type": ["string", "null"]},
                            "handling": {"type": ["string", "null"]},
                            "confidence": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 1.0,
                            },
                            "mandatory": {"type": "boolean"},
                            "value": {"type": ["string", "null"]},
                            "time_filter": {"type": ["string", "null"]},
                            "notes": {"type": "string"},
                        },
                    },
                },
            },
        },
    }
