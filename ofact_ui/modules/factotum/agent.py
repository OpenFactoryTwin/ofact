# This file was developed with AI assistance.
"""
factotum/agent.py – Factotum reply logic: chat text only, no domain logic.

Classification is delegated to
ofact.env.data_integration.integration_assistant.core.source_classification.

Example: respond("data/executions.xlsx", []) -> "📄 executions.xlsx → OCEL - Executions (74%)"
"""

from __future__ import annotations

import re
from pathlib import Path

# UI policy: below this confidence the proposal is shown but not pre-selected.
AUTO_FILL_CONFIDENCE = 0.60
AUTO_FILL_ADAPTER_CONFIDENCE = 0.75

_FILE_PATTERN = re.compile(
    r"[\w\-./\\ ]+\.(xlsx?|xlsm|csv|tsv|xes|pdf|docx?|md|txt|jpe?g|png|dwg|dxf)\b",
    re.IGNORECASE,
)


def _classifier():
    """Lazy import so the UI also starts without the backend package."""
    try:
        from ofact.env.data_integration.integration_assistant.core import (
            source_classification,
        )

        return source_classification
    except Exception:
        return None


def classify_source(
    path: str, project_path: str | None = None, skiprows: int | None = None
):
    """Return a ClassificationProposal for `path`, or None if the backend is absent."""
    backend = _classifier()
    if backend is None or not (path or "").strip():
        return None
    target = Path(path)
    if project_path and not target.is_absolute():
        target = Path(project_path) / target
    return backend.classify_path(target, skiprows=skiprows)


def _adapter_line(proposal) -> str:
    """One-line adapter hint for the chat reply."""
    if proposal.adapter:
        return (
            f"⚙️ Adapter: {proposal.adapter} "
            f"({proposal.adapter_confidence:.0%}) — {proposal.adapter_reason}"
        )
    return f"⚙️ Adapter: offen — {proposal.adapter_reason}"


def classification_reply(proposal) -> str:
    """Render a ClassificationProposal as plain chat text (no markdown)."""
    if proposal is None:
        return "Die Klassifizierung ist gerade nicht verfügbar (Backend der Datenintegrations-Assistenz fehlt)."

    name = Path(str(proposal.path)).name
    if not proposal.label:
        return (
            f"📄 {name}\nIch konnte die Quelle nicht zuordnen – "
            f"{proposal.reason} Bitte manuell wählen.\n{_adapter_line(proposal)}"
        )

    lines = [
        f"📄 {name} → {proposal.label} ({proposal.confidence:.0%})",
        proposal.reason,
        _adapter_line(proposal),
    ]
    if proposal.alternatives:
        lines.append(
            "Alternativen: "
            + ", ".join(
                f"{label} ({conf:.0%})" for label, conf in proposal.alternatives
            )
        )
    lines.append(
        "Passt das? Sonst im Editor überschreiben."
        if proposal.confidence >= AUTO_FILL_CONFIDENCE
        else "Unsicher – bitte im Editor bestätigen."
    )
    return "\n".join(lines)


def proposal_payload(proposal) -> dict:
    """Serialise a ClassificationProposal for dcc.Store (JSON-safe)."""
    if proposal is None:
        return {}
    return {
        "adapter": proposal.adapter,
        "adapter_confidence": proposal.adapter_confidence,
        "adapter_reason": proposal.adapter_reason,
        "adapter_auto_fill": bool(
            proposal.adapter
            and proposal.adapter_confidence >= AUTO_FILL_ADAPTER_CONFIDENCE
        ),
        "path": str(proposal.path),
        "label": proposal.label,
        "confidence": proposal.confidence,
        "origin": proposal.origin,
        "reason": proposal.reason,
        "alternatives": [list(a) for a in proposal.alternatives],
        "auto_fill": bool(
            proposal.label and proposal.confidence >= AUTO_FILL_CONFIDENCE
        ),
    }


def handle_request(request: dict) -> tuple[str, dict]:
    """Turn a bridge request into (chat text, proposal payload)."""
    if (request or {}).get("kind") != "classify_source":
        return "", {}
    proposal = classify_source(
        request.get("path", ""), request.get("project_path"), request.get("skiprows")
    )
    return classification_reply(proposal), proposal_payload(proposal)


def respond(message: str, history: list[dict], context: dict | None = None) -> str:
    """
    Return Factotum's answer.

    `history` = [{"role": "user"|"agent", "text": str}, ...]
    `context` = optional app state, e.g. {"project_path": ..., "filepath": ...}
    """
    raw = (message or "").strip()
    text = raw.lower()
    project_path = (context or {}).get("project_path")

    if not raw:
        return "Stell mir gerne eine Frage zu deiner Pipeline."
    if match := _FILE_PATTERN.search(raw):
        return classification_reply(
            classify_source(match.group().strip(), project_path)
        )
    if "pipeline" in text and ("start" in text or "run" in text):
        return "Wähle oben eine Konfiguration und klicke '▶▶ Run All' – oder ▶ an einem DAG-Knoten."
    if "grouping" in text or "grupp" in text:
        return (
            "Für Spalten mit GROUP_VALUES / GROUP_VALUES_EMBEDDING: Zeile im Tab"
            " 'Table View' markieren und 📊 'Value grouping analysis' klicken —"
            " Häufigkeitstabelle und Schwellenwert-Sweep (Gruppenanzahl, Coverage,"
            " größte Gruppe, Other-Bucket). Die Ähnlichkeitsschwelle bleibt"
            " Konfiguration im yml; die Ansicht ist read-only."
        )
    if "mapping" in text or "spalte" in text or "column" in text:
        return (
            "Im Tab 'Table View' mappst du externe Spalten auf Klassen und Attribute."
        )
    if "layout" in text or "fabrik" in text:
        return "Über '🏭 Layout' öffnest du die Fabrik-Ansicht."

    # without an LLM the docs are searched directly (ADR 0044 point 7)
    return docs_reply(raw) or (
        f"Verstanden: '{message}'. Die LLM-Anbindung steht noch aus."
    )


# ── StateModel adaptions (ADR 0043, E-023 T-0195) ─────────────────────────────


def _current_state_model():
    """(reference, object) of the current StateModel (ADR 0026 rule 7)."""
    from ofact_ui.modules.shared import current_state_model

    ref = current_state_model.get_current_ref()
    return ref, current_state_model.get_current(ref)


def _llm_client():
    """The LLM client, or None (not configured / backend absent)."""
    try:
        from ofact.cross_cutting.llm.client import get_llm_client

        return get_llm_client()
    except Exception:
        return None


def adaption_reply(text: str, llm=None) -> tuple[str, dict] | None:
    """Answer a request for a StateModel adaption with a proposal to confirm.

    Returns:
        ``(chat text, proposal payload)``; the payload is empty when nothing can be
        proposed; None when the text is no adaption request or no current
        StateModel exists (the normal reply logic answers then).
    """
    from ofact.planning_services.assistant.adaption_interpreter import (
        interpret_adaption,
    )

    _, state_model = _current_state_model()
    if state_model is None:
        return None
    result = interpret_adaption(
        text, state_model, llm=llm if llm is not None else _llm_client()
    )
    if result.proposal is None:
        if result.kind is None and not result.message:
            return None
        return (
            f"Das kann ich noch nicht umsetzen: {result.message or result.kind}.",
            {},
        )
    findings = result.proposal.validate(state_model)
    parameters = dict(result.parameters)
    lines = [
        "Vorschlag – neue Ressource:",
        f"  Name: {parameters.get('name')}",
        f"  Vorlage: {parameters.get('template')} (eingebunden wie die Vorlage,"
        " auch als weitere Ressource)",
    ]
    if findings:
        lines.append("Hinweise: " + "; ".join(findings))
        return "\n".join(lines), {}
    lines.append(
        "Mit 'Übernehmen' wird das aktuelle StateModel angepasst (ungespeichert)."
    )
    return "\n".join(lines), parameters


def _update_current_agent_model(proposal) -> bool:
    """Let the current Agent Model follow the proposal (ADR 0043), if one is registered."""
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
    from ofact_ui.modules.shared import current_agent_model

    info = current_agent_model.get_current()
    if info is None:
        return False
    config = ScenarioConfig.from_dict(
        {
            "scenario": {"name": "factotum", "state_model": "current.xlsx"},
            "release": {"criterion": {"type": "IMMEDIATE"}},
            "agents": info.agents,
        }
    )
    updated = proposal.agent_model_update(config)
    current_agent_model.set_current(updated.to_dict()["agents"], info.label, None)
    return True


def apply_adaption(payload: dict) -> str:
    """Apply a confirmed proposal to the current StateModel and report it."""
    from ofact.planning_services.assistant.apply import apply_adaption_proposals
    from ofact.planning_services.scenario_generation.adaption_proposals import (
        proposal_from_dict,
    )
    from ofact_ui.modules.shared import current_state_model

    ref, state_model = _current_state_model()
    if state_model is None or not payload:
        return "Es gibt keinen offenen Vorschlag oder kein aktuelles StateModel."
    proposal = proposal_from_dict(payload)
    try:
        apply_adaption_proposals(state_model, [proposal])
    except ValueError as error:
        return f"Nicht übernommen: {error}"
    info = current_state_model.describe(ref)
    current_state_model.set_current(
        state_model, f"{info.label if info else 'model'} (adapted)"
    )
    agents = (
        "Das aktuelle Agentenmodell wurde nachgeführt."
        if _update_current_agent_model(proposal)
        else "Kein aktuelles Agentenmodell registriert – im Agent Model ableiten."
    )
    title = getattr(proposal, "name", None) or proposal.kind
    return (
        f"Übernommen: {title} (ungespeichert). {agents} "
        "Speichern als Szenario-Variante über die Seite Manually bzw. 'Save scenario'."
    )


def proposal_card_data(payload: dict) -> dict:
    """Title and rows (parameter, value, meaning) of a proposal, from its kind's schema.

    Args:
        payload: ``{"kind": ..., <parameters>}`` of the waiting proposal.

    Returns:
        ``{"title": str, "rows": [(parameter, value, meaning), ...]}`` in schema order;
        an unknown kind is shown with its raw parameters (ADR 0044 Act, T-0221).
    """
    from ofact.planning_services.scenario_generation.adaption_proposals import (
        describe_kind,
    )

    if payload.get("kind") == "simulate_variant":  # a verification request (T-0222)
        inner = proposal_card_data(payload["adaption"])
        return {
            "title": f"Prüfung per Simulation – Spalte {payload['column']}: Basis vs. "
            + inner["title"].removeprefix("Vorschlag – "),
            "rows": inner["rows"],
        }
    parameters = {k: v for k, v in payload.items() if k != "kind"}
    try:
        described = describe_kind(payload.get("kind"))
    except ValueError:
        return {
            "title": f"Vorschlag – {payload.get('kind')}",
            "rows": [(name, value, "") for name, value in parameters.items()],
        }
    properties = described["parameters"]["properties"]
    ordered = [name for name in properties if name in parameters]
    ordered += [name for name in parameters if name not in properties]
    return {
        "title": f"Vorschlag – {described['description']}",
        "rows": [
            (name, parameters[name], properties.get(name, {}).get("description", ""))
            for name in ordered
        ],
        "warnings": _proposal_warnings(payload),
    }


def _proposal_warnings(payload: dict) -> list[str]:
    """Non-blocking hints of a proposal on the current StateModel (E-025 F21)."""
    from ofact.planning_services.scenario_generation.adaption_proposals import (
        proposal_from_dict,
    )

    _, state_model = _current_state_model()
    if state_model is None:
        return []
    try:
        return proposal_from_dict(payload).warnings(state_model)
    except (ValueError, TypeError):
        return []


def proposal_queue(stored) -> list[dict]:
    """The waiting proposals of the card store (a list; one dict as before)."""
    if not stored:
        return []
    return list(stored) if isinstance(stored, list) else [stored]


def decide_first(
    queue: list[dict], confirm: bool
) -> tuple[str, list[dict], str | None]:
    """Decide the first waiting proposal (T-0227).

    Args:
        queue: The waiting proposals, first one decided now.
        confirm: True = Übernehmen / Simulieren, False = Verwerfen.

    Returns:
        ``(chat text, remaining proposals, check id of a started verification)``.
    """
    payload, rest = queue[0], queue[1:]
    check_id = None
    if not confirm:
        answer = "Verworfen – das StateModel bleibt unverändert."
    elif is_verification(payload):  # the user's go for the Simulation (T-0222)
        check_id, answer = start_verification(payload)
    else:
        answer = apply_adaption(payload)
    if rest:
        answer += f"\nNächster Vorschlag: {proposal_card_data(rest[0])['title']}"
    return answer, rest, check_id


def button_label(payload: dict | None) -> str:
    """Label of the confirm button for a proposal."""
    return "Simulieren" if is_verification(payload) else "Übernehmen"


def is_verification(payload: dict | None) -> bool:
    """True for a verification request (the card's button starts a Simulation)."""
    return bool(payload) and payload.get("kind") == "simulate_variant"


def start_verification(payload: dict) -> tuple[str, str]:
    """Start a confirmed verification in the background: ``(check id, chat text)``."""
    from ofact_ui.modules.analytics.callbacks import variant_check

    check_id = variant_check.start_check(payload)
    return check_id, (
        f"Simulation gestartet (Spalte {payload['column']}, Basis und Variante). "
        "Der Fortschritt steht unter dem Chat; das Ergebnis folgt hier."
    )


def verification_update(check_id: str) -> tuple[str, str | None]:
    """``(status line, final chat text or None while running)`` of a verification."""
    from ofact_ui.modules.analytics.callbacks import variant_check

    status = variant_check.check_status(check_id)
    if status["status"] == "running":
        stage = "Basis" if status.get("stage") == "base" else "Variante"
        return f"Prüfung läuft – {stage}: {status.get('progress') or 'startet …'}", None
    if status["status"] == "done":
        request = variant_check.CHECKS[check_id]["request"]
        return "", variant_check.summary_text(request, status["result"])
    if status["status"] == "failed":
        return "", f"Prüfung fehlgeschlagen: {status.get('error')}"
    return "", "Prüfung nicht gefunden."


# ── assistant (ADR 0044, E-024 T-0214) ────────────────────────────────────────


def page_context(page: dict | None = None) -> str:
    """The page context sent with each message: page, current StateModel, columns.

    Args:
        page: ``{"path": ..., "title": ...}`` of the browser page, if known.

    Returns:
        Context lines for the assistant (empty parts are left out).
    """
    from ofact_ui.modules.shared import current_state_model

    lines = []
    if page and (page.get("title") or page.get("path")):
        lines.append(f"Page: {page.get('title') or ''} ({page.get('path') or ''})")
    ref, state_model = _current_state_model()
    if state_model is not None:
        info = current_state_model.describe(ref)
        label = info.label if info is not None else ref
        lines.append(
            f"Current StateModel: {label} — {len(state_model.get_all_resources())}"
            f" Resources, {len(state_model.get_all_processes())} Processes,"
            f" {len(state_model.get_orders())} Orders"
        )
    else:
        lines.append("Current StateModel: none loaded")
    try:
        from ofact_ui.modules.analytics.callbacks import column_results

        columns = column_results.column_overview()
        if columns:
            states = [
                f"{c['column']} ({c['status']}, {c.get('mode') or '?'})"
                for c in columns
            ]
            lines.append("Scenario Analytics columns: " + ", ".join(states))
    except Exception:
        pass  # Scenario Analytics not part of this app
    return "\n".join(lines)


_REPOSITORY = Path(__file__).resolve().parents[3]


def assistant_registry():
    """The tools of the assistant; capabilities register here (M2–M5)."""
    from ofact.cross_cutting.llm.knowledge import (
        register_knowledge_tools,
    )
    from ofact.cross_cutting.llm.registry import ToolRegistry

    registry = ToolRegistry()
    register_knowledge_tools(registry, _REPOSITORY)  # Explain (T-0215)
    try:  # Recommend: facts of the Scenario Analytics columns (T-0217, T-0218)
        from ofact.planning_services.assistant.facts import (
            register_fact_tools,
        )
        from ofact_ui.modules.analytics.callbacks import column_results

        register_fact_tools(
            registry,
            column_results.column_state_models,
            column_results.column_overview,
        )
        from ofact.planning_services.assistant.verify import (
            register_verification_tools,
        )
        from ofact_ui.modules.analytics.callbacks import variant_check

        # verification of a measure by Simulation, started by the user (T-0222)
        register_verification_tools(registry, variant_check.variant_request)
    except ImportError:
        pass  # analytics extras not installed: explain only
    from ofact.planning_services.assistant.recommend import (
        register_recommend_tools,
    )

    # measures as proposals on the current StateModel (T-0219)
    register_recommend_tools(registry, lambda: _current_state_model()[1])
    return registry


def _history_messages(history: list[dict]) -> list[dict]:
    return [
        {
            "role": "user" if entry.get("role") == "user" else "assistant",
            "content": entry.get("text", ""),
        }
        for entry in history[-10:]
    ]


def assistant_reply(
    text: str, history: list[dict], page: dict | None = None, llm=None
) -> tuple[str, list, list, list[dict]] | None:
    """Answer with the assistant loop, or None without a configured LLM.

    Args:
        text: The user's message.
        history: Earlier chat turns (role ``user`` / ``agent``, ``text``).
        page: Browser page (path, title).
        llm: Tool-calling LLM; default: the configured LLM client.

    Returns:
        ``(answer, trace, sources, proposal payloads)``; None when no LLM is
        configured (deterministic replies).
    """
    from ofact.cross_cutting.llm.loop import run_assistant

    llm = llm if llm is not None else _llm_client()
    if llm is None or not hasattr(llm, "complete_with_tools"):
        return None
    try:
        answer = run_assistant(
            llm,
            assistant_registry(),
            text,
            context=page_context(page),
            history=_history_messages(history),
        )
    except Exception as exc:  # an unreachable LLM must not break the chat
        return f"The assistant is not reachable ({type(exc).__name__}).", [], [], []
    # every proposal gets a card; the user decides them in order (T-0227)
    payloads = [proposal.to_dict() for proposal in answer.proposals]
    return answer.text, answer.trace, answer.cited_sources(), payloads


def docs_reply(text: str, limit: int = 3) -> str | None:
    """Best docs sections for a question, as chat text; None if nothing matches."""
    from ofact.cross_cutting.llm.knowledge import (
        DocsIndex,
        search_docs,
    )

    try:
        found = search_docs(DocsIndex.of_repository(_REPOSITORY), text, limit)
    except Exception:  # missing docs must not break the chat
        return None
    if not found:
        return None
    lines = ["Dazu steht in der Dokumentation:"]
    for entry in found:
        excerpt = " ".join(entry["text"].split())[:200]
        lines.append(f"• {entry['path']} § {entry['heading']}: {excerpt}")
    return "\n".join(lines)
