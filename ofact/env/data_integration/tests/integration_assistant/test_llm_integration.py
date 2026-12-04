# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
FhGenie LLM integration test — End-to-End mit Fraunhofer FhGenie API.

Live test: sends real requests (cost, network). It runs only on explicit opt-in
(E-028 T-0266); a normal ``pytest`` run skips it, even with ``api_key`` in ``.env``.

Prerequisites:
    pip install python-dotenv openai pytest

Run (live):
    OFACT_LIVE_LLM=1 pytest ofact/env/data_integration/integration_assistant/tests/test_llm_integration.py -v -s
"""

from __future__ import annotations

import logging
import os
from typing import Any

import pytest

# ── Opt-in: nur mit OFACT_LIVE_LLM=1; erst dann .env laden ───────────────────
LIVE = os.getenv("OFACT_LIVE_LLM") == "1"
if LIVE:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

# ── HTTP-Debug optional aktivieren ────────────────────────────────────────────
if os.getenv("http_debug", "false").lower() == "true":
    logging.getLogger("httpx").setLevel(logging.DEBUG)
    logging.getLogger("httpcore").setLevel(logging.DEBUG)

# ── Ganzen Test überspringen ohne Opt-in oder ohne API Key ───────────────────
pytestmark = pytest.mark.skipif(
    not LIVE or not os.getenv("api_key"),
    reason="Live-LLM-Test: nur mit OFACT_LIVE_LLM=1 und api_key (sendet echte FhGenie-Anfragen)",
)

logger = logging.getLogger(__name__)


# ── FhGenie-Client ─────────────────────────────────────────────────────────────


class FhGenieClient:
    """
    LLMClientProtocol-Implementierung für die Fraunhofer FhGenie API.

    FhGenie ist OpenAI-kompatibel → openai.OpenAI(base_url=...) reicht aus.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        import openai

        self._model = model
        self._client = openai.OpenAI(
            api_key=api_key or os.environ["api_key"],
            base_url=base_url
            or os.getenv("api_endpoint", "https://fhgenie.fraunhofer.de/v1"),
        )

    def complete(self, messages: list[dict], **kwargs: Any) -> str:
        resp = self._client.chat.completions.create(
            model=kwargs.get("model", self._model),
            messages=messages,
            temperature=kwargs.get("temperature", 0.2),
            response_format=kwargs.get("response_format"),
        )
        return resp.choices[0].message.content


# ── pytest-Fixtures ───────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def llm_client() -> FhGenieClient:
    return FhGenieClient(model=os.getenv("model", "gpt-4o"))


@pytest.fixture(scope="module")
def session(llm_client, tmp_path_factory):
    """
    Bootstrappte IntegrationSession mit FhGenie-Fallback.
    scope='module' → ein API-Aufruf pro Testlauf (spart Kosten).
    """
    from ofact.env.data_integration.integration_assistant.bootstrap import bootstrap
    from ofact.env.data_integration.tests.integration_assistant.fixtures import (
        all_summaries,
    )

    tmp = tmp_path_factory.mktemp("copilot_fhgenie")
    sess = bootstrap(llm_client=llm_client, project_path=tmp)
    sess.add_sources(all_summaries())
    sess.confirm_all()
    return sess


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_session_has_confirmed_proposals(session):
    assert session.confirmed_count == 3, session.summary()


def test_proposals_have_mapped_columns(session):
    from ofact.env.data_integration.integration_assistant.proposal import (
        MappingProposal,
    )

    for p in session.get_confirmed():
        if isinstance(p, MappingProposal):
            assert p.mapped_count > 0, (
                f"'{p.source_name}': 0 gemappte Spalten (conf={p.overall_confidence:.0%})"
            )


def test_overall_confidence_reasonable(session):
    from ofact.env.data_integration.integration_assistant.proposal import (
        MappingProposal,
    )

    for p in session.get_confirmed():
        if isinstance(p, MappingProposal):
            assert p.overall_confidence > 0.5, (
                f"'{p.source_name}': conf={p.overall_confidence:.0%} — zu unsicher?"
            )


def test_cross_source_links(session):
    links = session.propose_cross_source_links()
    assert links, "Keine Cross-Source-Links gefunden"
    for link in links:
        logger.info("  Link: %s", link)


def test_export_to_excel(session, tmp_path):
    output = tmp_path / "mapper.xlsx"
    written = session.export_to_excel(output)

    assert written.exists()
    assert written.stat().st_size > 0
    logger.info("mapper.xlsx: %d bytes", written.stat().st_size)


def test_export_to_yaml(session, tmp_path):
    output = tmp_path / "mapper.yaml"
    written = session.export_to_yaml(output)

    assert written.exists()
    assert written.stat().st_size > 0


def test_session_summary(session):
    text = session.summary()
    assert "IntegrationSession" in text
    assert "CONFIRMED" in text
    print(text)
