# This file was developed with AI assistance.
"""
integration_assistant/core/source_classification.py – content-first classification of data sources.

Evidence priority: column headers > sampled cell values > document text > file name.
The label vocabulary is read from `source_classifications` in
pipeline_building_blocks.yaml, so UI and backend never drift apart.

Example: classify(sniff("data/executions.xlsx")).label -> "OCEL - Executions"
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

# Same file config.py reads — parents[2] == .../data_integration
_DEFAULT_BB_YAML = Path(__file__).resolve().parents[2] / "pipeline_building_blocks.yaml"

# ── Evidence weights: content first, file name last ──────────────────────────
_W_HEADER = 1.00  # synonym group found in a column header
_W_VALUE = 0.30  # ... found only in sampled cell values
_W_TEXT = 0.35  # keyword found in document text (capped)
_W_NAME = 0.25  # keyword found in the file name (capped)
_CAP_TEXT, _CAP_NAME = 1.50, 0.50
_NAME_ONLY_CONFIDENCE = 0.35  # ceiling when no content evidence exists
_MAX_CONFIDENCE = 0.95
_TEXT_LIMIT = 20_000

# File formats that are characteristic on their own: (label, weight)
_FORMAT_HINTS: dict[str, tuple[str, float]] = {
    ".xes": ("OCEL - Executions", 2.0),
    ".dwg": ("Layout", 2.0),
    ".dxf": ("Layout", 2.0),
    ".jpg": ("Layout", 1.5),
    ".jpeg": ("Layout", 1.5),
    ".png": ("Layout", 1.5),
    ".pdf": ("Process Description", 0.6),
    ".docx": ("Process Description", 0.6),
    ".doc": ("Process Description", 0.6),
    ".md": ("Process Description", 0.6),
}


@dataclass(frozen=True)
class Profile:
    """Evidence pattern of one source classification (synonym groups are OR-sets)."""

    groups: tuple[tuple[str, ...], ...] = ()
    text: tuple[str, ...] = ()  # document-text keywords
    name: tuple[str, ...] = ()  # weak file-name keywords
    min_groups: int = 2  # groups needed for full evidence
    unstructured: bool = False  # expects prose, not a table


PROFILES: dict[str, Profile] = {
    # OCEL — Executions: activity executions keyed by case / process instance
    "OCEL - Executions": Profile(
        groups=(
            (
                "case",
                "case id",
                "trace",
                "process instance",
                "process execution",
                "order id",
                "auftrag",
                "instanz",
            ),
            (
                "activity",
                "concept name",
                "aktivit",
                "vorgang",
                "process name",
                "prozessschritt",
                "arbeitsgang",
                "step",
            ),
            (
                "timestamp",
                "time stamp",
                "start time",
                "end time",
                "startzeit",
                "endzeit",
                "zeitstempel",
                "beginn",
                "ende",
            ),
            (
                "resource",
                "ressource",
                "maschine",
                "machine",
                "org resource",
                "werker",
                "operator",
                "station",
            ),
        ),
        name=("event", "log", "execution", "trace", "protokoll", "bde"),
        min_groups=3,
    ),
    "Process Description": Profile(
        text=(
            "arbeitsschritt",
            "prozessbeschreibung",
            "verfahrensanweisung",
            "zunächst",
            "anschließend",
            "danach",
            "schritt",
            "sop",
            "procedure",
            "work instruction",
        ),
        name=(
            "process description",
            "prozessbeschreibung",
            "ablauf",
            "anweisung",
            "sop",
        ),
        min_groups=1,
        unstructured=True,
    ),
    "Routing / Work Plan": Profile(
        groups=(
            (
                "arbeitsgang",
                "operation",
                "op nr",
                "ag nr",
                "vorgangsnummer",
                "sequence",
                "reihenfolge",
                "step no",
            ),
            ("material", "artikel", "part", "produkt", "product", "sku"),
            (
                "arbeitsplatz",
                "work center",
                "workcenter",
                "maschinengruppe",
                "resource",
                "ressource",
            ),
            (
                "vorgabezeit",
                "rüstzeit",
                "ruestzeit",
                "bearbeitungszeit",
                "setup",
                "standard time",
                "dauer",
                "duration",
            ),
        ),
        name=("routing", "arbeitsplan", "workplan", "arbeitsfolge"),
        min_groups=3,
    ),
    "Time Study": Profile(
        groups=(
            (
                "zeit",
                "time",
                "dauer",
                "duration",
                "taktzeit",
                "cycle time",
                "sollzeit",
                "vorgabezeit",
                "tmu",
            ),
            (
                "messung",
                "beobachtung",
                "observation",
                "versuch",
                "trial",
                "wiederholung",
                "repetition",
            ),
            ("element", "teilvorgang", "tätigkeit", "arbeitsschritt", "activity"),
            (
                "mittelwert",
                "mean",
                "median",
                "streuung",
                "std",
                "verteilung",
                "distribution",
            ),
        ),
        text=("mtm", "refa", "zeitaufnahme", "zeitstudie"),
        name=("time study", "zeitstudie", "zeitaufnahme", "mtm", "refa"),
        min_groups=2,
    ),
    "Resource Master": Profile(
        groups=(
            (
                "resource",
                "ressource",
                "maschine",
                "machine",
                "equipment",
                "asset",
                "arbeitsplatz",
                "workstation",
                "station",
                "betriebsmittel",
            ),
            ("typ", "type", "kategorie", "category", "gruppe", "group", "klasse"),
            (
                "kapazität",
                "kapazitaet",
                "capacity",
                "leistung",
                "performance",
                "fähigkeit",
                "capability",
            ),
            (
                "hersteller",
                "manufacturer",
                "baujahr",
                "kostenstelle",
                "cost center",
                "inventarnummer",
            ),
        ),
        name=("resource", "ressource", "maschine", "machine", "equipment", "asset"),
        min_groups=2,
    ),
    "Layout": Profile(
        groups=(
            ("position", "koordinate", "coordinate", "pos x", "pos y", "x", "y"),
            (
                "länge",
                "laenge",
                "length",
                "breite",
                "width",
                "höhe",
                "height",
                "fläche",
                "area",
            ),
            ("halle", "hall", "bereich", "zone", "raum", "room", "segment"),
            (
                "resource",
                "ressource",
                "maschine",
                "machine",
                "station",
                "arbeitsplatz",
                "objekt",
            ),
        ),
        text=("grundriss", "hallenplan", "layout"),
        name=("layout", "grundriss", "hallenplan", "floorplan"),
        min_groups=2,
    ),
    "Calendar / Shift": Profile(
        groups=(
            (
                "schicht",
                "shift",
                "frühschicht",
                "spätschicht",
                "nachtschicht",
                "schichtmodell",
            ),
            (
                "von",
                "bis",
                "from",
                "to",
                "start",
                "ende",
                "arbeitszeit",
                "working time",
            ),
            (
                "tag",
                "day",
                "datum",
                "date",
                "wochentag",
                "weekday",
                "kalenderwoche",
                "week",
            ),
            (
                "verfügbarkeit",
                "verfuegbarkeit",
                "availability",
                "pause",
                "break",
                "feiertag",
                "holiday",
            ),
        ),
        name=("calendar", "kalender", "shift", "schicht", "arbeitszeit"),
        min_groups=2,
    ),
    "BOM": Profile(
        groups=(
            (
                "übergeordnet",
                "uebergeordnet",
                "parent",
                "baugruppe",
                "assembly",
                "kopfmaterial",
                "erzeugnis",
            ),
            ("komponente", "component", "child", "bauteil", "part", "material"),
            ("menge", "quantity", "qty", "anzahl", "einheit", "unit", "uom"),
            ("stufe", "level", "ebene", "bom level"),
        ),
        name=("bom", "stückliste", "stueckliste", "bill of material"),
        min_groups=2,
    ),
    "Inventory / Stock": Profile(
        groups=(
            ("bestand", "stock", "on hand", "lagerbestand", "wip", "menge", "quantity"),
            ("lagerort", "lager", "warehouse", "storage", "location", "bin", "platz"),
            ("material", "artikel", "part", "sku", "produkt", "product"),
            ("stichtag", "datum", "date", "periode", "period"),
        ),
        name=("inventory", "stock", "bestand", "lager", "warehouse"),
        min_groups=2,
    ),
    "Material Flow": Profile(
        groups=(
            ("von", "from", "quelle", "source", "herkunft", "start"),
            ("nach", "to", "ziel", "target", "destination", "senke", "sink"),
            (
                "menge",
                "quantity",
                "anzahl",
                "transporte",
                "trips",
                "frequency",
                "häufigkeit",
                "intensität",
                "volumen",
            ),
            ("entfernung", "distance", "strecke", "meter", "km"),
        ),
        name=("material flow", "materialfluss", "from to", "transportmatrix"),
        min_groups=2,
    ),
    "Transport / Shipment": Profile(
        groups=(
            ("lieferung", "delivery", "shipment", "sendung", "transport", "tour"),
            (
                "spediteur",
                "carrier",
                "fahrzeug",
                "vehicle",
                "stapler",
                "forklift",
                "agv",
                "lkw",
                "truck",
            ),
            (
                "abfahrt",
                "ankunft",
                "departure",
                "arrival",
                "eta",
                "versanddatum",
                "ship date",
            ),
            ("gewicht", "weight", "volumen", "volume", "colli", "packstück"),
        ),
        name=("transport", "shipment", "versand", "lieferung", "logistics"),
        min_groups=2,
    ),
    # OCEL — Order: the order objects with their commercial attributes
    "OCEL - Order": Profile(
        groups=(
            (
                "auftrag",
                "auftragsnummer",
                "order",
                "order id",
                "sales order",
                "kundenauftrag",
                "beleg",
            ),
            ("kunde", "customer", "kundennummer", "client", "debitor"),
            (
                "auftragsdatum",
                "order date",
                "liefertermin",
                "delivery date",
                "wunschtermin",
                "due date",
                "termin",
            ),
            (
                "menge",
                "quantity",
                "material",
                "artikel",
                "produkt",
                "product",
                "variante",
                "variant",
            ),
            ("preis", "price", "wert", "value", "umsatz", "revenue"),
        ),
        name=("order", "auftrag", "customer", "kunde", "sales", "demand"),
        min_groups=3,
    ),
}


# ── Vocabulary ───────────────────────────────────────────────────────────────


def _blocks(yaml_path: str | None = None) -> dict:
    """Load the building-blocks YAML — explicit path first, else the editor's config."""
    if yaml_path:
        try:
            return yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        except Exception:
            return {}
    try:
        from ofact.env.data_integration.config import META_PIPELINE_CONFIG

        return META_PIPELINE_CONFIG or {}
    except Exception:
        try:
            return yaml.safe_load(_DEFAULT_BB_YAML.read_text(encoding="utf-8")) or {}
        except Exception:
            return {}


@lru_cache(maxsize=8)
def load_source_classifications(yaml_path: str | None = None) -> tuple[str, ...]:
    """Read `source_classifications` from the building-blocks YAML (profiles as fallback)."""
    labels = tuple(
        str(x).strip()
        for x in (_blocks(yaml_path).get("source_classifications") or ())
        if str(x).strip()
    )
    return labels or tuple(PROFILES)


@lru_cache(maxsize=8)
def load_adapter_types(yaml_path: str | None = None) -> tuple[str, ...]:
    """Read the `adapters` keys — UI dropdown and backend proposal share one vocabulary."""
    return tuple(
        str(k).strip()
        for k in (_blocks(yaml_path).get("adapters") or {})
        if str(k).strip()
    )


# ── Evidence ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SourceEvidence:
    """Content sample of one source; `text` holds document / OCR text."""

    path: str = ""
    columns: tuple[str, ...] = ()
    sample_values: tuple[str, ...] = ()
    text: str = ""
    note: str = ""

    @property
    def has_content(self) -> bool:
        return bool(self.columns or self.sample_values or self.text.strip())


@dataclass(frozen=True)
class ClassificationProposal:
    """Deterministic proposal: business label + technical adapter (F-2: confidence + origin)."""

    path: str
    label: str | None
    confidence: float
    origin: str = "deterministic"
    reason: str = ""
    evidence: tuple[str, ...] = ()
    alternatives: tuple[tuple[str, float], ...] = ()
    adapter: str | None = None
    adapter_confidence: float = 0.0
    adapter_reason: str = ""


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9äöüß]+", " ", str(text).lower()).strip()


def _tokens(text: str) -> frozenset[str]:
    return frozenset(t for t in _norm(text).split() if t)


def _matches(keywords: tuple[str, ...], haystack: str, tokens: frozenset[str]) -> bool:
    """Short keywords match whole tokens only, longer ones also match substrings."""
    return any(kw in tokens if len(kw) <= 3 else kw in haystack for kw in keywords)


@dataclass(frozen=True)
class _Hay:
    headers: str
    header_tokens: frozenset[str]
    values: str
    value_tokens: frozenset[str]
    text: str
    name: str
    name_tokens: frozenset[str]
    prose_only: bool

    @classmethod
    def of(cls, ev: SourceEvidence) -> "_Hay":
        headers = " | ".join(_norm(c) for c in ev.columns)
        values = " | ".join(_norm(v) for v in ev.sample_values)
        stem = Path(str(ev.path)).stem
        return cls(
            headers,
            _tokens(headers),
            values,
            _tokens(values),
            _norm(ev.text)[:_TEXT_LIMIT],
            _norm(stem),
            _tokens(stem),
            not ev.columns and len(ev.text.strip()) > 200,
        )


def _fallback_profile(label: str) -> Profile:
    """Derive a minimal profile from the label itself (unknown YAML entries)."""
    parts = tuple(t for t in _norm(label).split() if len(t) > 2)
    return Profile(groups=(parts,), name=parts, min_groups=1) if parts else Profile()


def _score(profile: Profile, hay: _Hay) -> tuple[float, float, list[str]]:
    """Return (content_score, name_score, human-readable evidence)."""
    content, why = 0.0, []
    for group in profile.groups:
        if _matches(group, hay.headers, hay.header_tokens):
            content += _W_HEADER
            why.append(f"Spalte ≈ '{group[0]}'")
        elif _matches(group, hay.values, hay.value_tokens):
            content += _W_VALUE
            why.append(f"Wert ≈ '{group[0]}'")

    if hits := [kw for kw in profile.text if kw in hay.text]:
        content += min(len(hits) * _W_TEXT, _CAP_TEXT)
        why.append("Text: " + ", ".join(hits[:3]))

    if profile.unstructured and hay.prose_only:
        content += _W_HEADER
        why.append("unstrukturierter Text ohne Tabellenkopf")

    name_score = 0.0
    if hits := [
        kw for kw in profile.name if _matches((kw,), hay.name, hay.name_tokens)
    ]:
        name_score = min(len(hits) * _W_NAME, _CAP_NAME)
        why.append(f"Dateiname: '{hits[0]}'")

    return content, name_score, why


def _confidence(
    total: float, runner_up: float, min_groups: int, content: float
) -> float:
    """Combine evidence strength and margin; cap when only the file name matched."""
    if total <= 0:
        return 0.0
    strength = min(total / max(min_groups * _W_HEADER, _W_HEADER), 1.0)
    margin = max(total - runner_up, 0.0) / total
    conf = _MAX_CONFIDENCE * strength * (0.55 + 0.45 * margin)
    if content <= 0:
        conf = min(conf, _NAME_ONLY_CONFIDENCE)
    return round(conf, 2)


def classify(
    evidence: SourceEvidence,
    classifications: tuple[str, ...] | list[str] | None = None,
    *,
    yaml_path: str | None = None,
) -> ClassificationProposal:
    """
    Classify a source from its content (deterministic, no LLM).

    Example: classify(sniff("data/orders.xlsx")).label -> "OCEL - Order"
    """
    labels = tuple(classifications or load_source_classifications(yaml_path))
    hay = _Hay.of(evidence)
    adapter, adapter_conf, adapter_why = propose_adapter(
        evidence.path, yaml_path=yaml_path, evidence=evidence
    )

    ranked = []
    for label in labels:
        profile = PROFILES.get(label) or _fallback_profile(label)
        content, name_score, why = _score(profile, hay)
        total = content + name_score
        if (
            hint := _FORMAT_HINTS.get(Path(str(evidence.path)).suffix.lower())
        ) and hint[0] == label:
            content += hint[1]
            total += hint[1]
            why.append(f"Format {Path(str(evidence.path)).suffix}")
        if total > 0:
            ranked.append((total, content, profile.min_groups, label, why))

    if not ranked:
        return ClassificationProposal(
            path=str(evidence.path),
            label=None,
            confidence=0.0,
            reason=(
                evidence.note
                or "Keine bekannten Merkmale in Spalten, Werten "
                "oder Dateiname gefunden."
            ),
            adapter=adapter,
            adapter_confidence=adapter_conf,
            adapter_reason=adapter_why,
        )

    ranked.sort(key=lambda r: (-r[0], r[3]))
    total, content, min_groups, label, why = ranked[0]
    runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
    channel = "Inhalt" if content > 0 else "nur Dateiname"

    return ClassificationProposal(
        path=str(evidence.path),
        label=label,
        confidence=_confidence(total, runner_up, min_groups, content),
        reason=f"{channel}: "
        + "; ".join(why[:3])
        + (f" ({evidence.note})" if evidence.note else ""),
        evidence=tuple(why),
        alternatives=tuple(
            (alt[3], _confidence(alt[0], total, alt[2], alt[1])) for alt in ranked[1:3]
        ),
        adapter=adapter,
        adapter_confidence=adapter_conf,
        adapter_reason=adapter_why,
    )


# ── Adapter proposal (technical format → adapter building block) ─────────────

# Suffix → (adapter name as spelled in the YAML, confidence)
ADAPTER_BY_SUFFIX: dict[str, tuple[str, float]] = {
    ".xlsx": ("Excel", 0.95),
    ".xls": ("Excel", 0.95),
    ".xlsm": ("Excel", 0.95),
    ".csv": ("csv", 0.95),
    ".tsv": ("csv", 0.80),
    ".pdf": ("PDF", 0.95),
    ".docx": ("Word", 0.95),
    ".doc": ("Word", 0.90),
    ".md": ("Markdown", 0.95),
    ".txt": ("Markdown", 0.55),
}

_DB_HINTS = (
    "mssql",
    "sqlserver",
    "sql server",
    "odbc",
    "jdbc:",
    "server=",
    "database=",
    "driver=",
)


def _resolve(name: str, adapters: tuple[str, ...]) -> str | None:
    """Return the YAML spelling of `name` (case-insensitive), or None if not registered."""
    target = name.lower()
    return next((a for a in adapters if a.lower() == target), None)


def propose_adapter(
    path: str | Path,
    *,
    adapters: tuple[str, ...] | None = None,
    yaml_path: str | None = None,
    evidence: SourceEvidence | None = None,
) -> tuple[str | None, float, str]:
    """
    Map a source location onto a registered adapter building block.

    Example: propose_adapter("data/orders.xlsx") -> ("Excel", 0.98, "Dateiformat .xlsx → Excel.")
    """
    known = tuple(adapters or load_adapter_types(yaml_path))
    if not known:
        return None, 0.0, "Keine Adapter in der YAML registriert."

    raw = str(path or "").strip()
    if not raw:
        return None, 0.0, "Kein Pfad angegeben."

    lowered = raw.lower()
    if any(hint in lowered for hint in _DB_HINTS):
        if name := _resolve("MSSQL", known):
            return name, 0.85, "Verbindungsstring erkannt (SQL Server)."

    suffix = Path(raw).suffix.lower()
    candidate, conf = ADAPTER_BY_SUFFIX.get(suffix, (None, 0.0))
    if candidate and (name := _resolve(candidate, known)):
        # Readable table content confirms the format guess.
        if evidence is not None and evidence.columns and suffix in _TABLE_SUFFIXES:
            conf = min(conf + 0.03, 0.98)
        return name, round(conf, 2), f"Dateiformat {suffix} → {name}."

    if suffix:
        return None, 0.0, f"Für {suffix} ist kein Adapter registriert."
    return None, 0.0, "Kein Dateiformat erkennbar."


# ── Content sampling ─────────────────────────────────────────────────────────

_TABLE_SUFFIXES = frozenset({".xlsx", ".xls", ".xlsm", ".csv", ".tsv"})
_TEXT_SUFFIXES = frozenset({".md", ".txt", ".json", ".xml", ".xes"})


def _sample_values(df, limit: int = 120) -> tuple[str, ...]:
    """Collect a few distinct string values across all object columns."""
    values: list[str] = []
    for column in df.columns:
        for value in df[column].dropna().astype(str).unique()[:6]:
            if 0 < len(value) <= 60:
                values.append(value)
            if len(values) >= limit:
                return tuple(values)
    return tuple(values)


def _from_summary(summary) -> SourceEvidence | None:
    """Map a SourceSummary (columns / sample_rows / raw_text) onto SourceEvidence."""
    if summary is None:
        return None

    path = str(getattr(summary, "source_path", ""))
    if not getattr(summary, "is_ok", True):
        return SourceEvidence(
            path=path, note=f"Extraktionsfehler: {getattr(summary, 'error', '')}"
        )

    values: list[str] = []
    for row in (getattr(summary, "sample_rows", ()) or ())[:20]:
        if isinstance(row, dict):
            values.extend(
                str(v) for v in row.values() if v is not None and 0 < len(str(v)) <= 60
            )

    return SourceEvidence(
        path=path,
        columns=tuple(str(c) for c in (getattr(summary, "columns", ()) or ())),
        sample_values=tuple(values[:200]),
        text=str(getattr(summary, "raw_text", "") or ""),
        note="via SourceSummary",
    )


def sniff(
    path: str | Path, *, skiprows: int | None = None, max_rows: int = 20, summary=None
) -> SourceEvidence:
    """
    Sample a source's content: table headers + values, or document / OCR text.

    Pass `summary` to reuse an already extracted SourceSummary.
    Example: sniff("data/executions.xlsx").columns -> ("Process Execution ID", ...)
    """
    if (evidence := _from_summary(summary)) is not None:
        return evidence

    file = Path(str(path))
    if not str(path).strip():
        return SourceEvidence(note="Kein Pfad angegeben.")
    if not file.is_file():
        return SourceEvidence(
            path=str(path), note="Datei nicht lesbar – nur Dateiname bewertet"
        )

    suffix = file.suffix.lower()
    try:
        if suffix in _TABLE_SUFFIXES:
            import pandas as pd

            kwargs = {"nrows": max_rows, "skiprows": skiprows or 0}
            df = (
                pd.read_excel(file, **kwargs)
                if suffix != ".csv" and suffix != ".tsv"
                else pd.read_csv(file, sep=None, engine="python", **kwargs)
            )
            return SourceEvidence(
                path=str(path),
                columns=tuple(str(c) for c in df.columns),
                sample_values=_sample_values(df),
            )
        if suffix in _TEXT_SUFFIXES:
            return SourceEvidence(
                path=str(path),
                text=file.read_text(encoding="utf-8", errors="ignore")[:_TEXT_LIMIT],
            )
    except Exception as exc:
        return SourceEvidence(path=str(path), note=f"Lesefehler: {exc}")

    return SourceEvidence(
        path=str(path),
        note="Kein Content-Reader für dieses Format – KnowledgeSourceAdapter nutzen",
    )


def classify_path(
    path: str | Path,
    *,
    skiprows: int | None = None,
    classifications=None,
    yaml_path: str | None = None,
    summary=None,
) -> ClassificationProposal:
    """Convenience: sniff content, then classify. Example: classify_path("data/bom.xlsx")."""
    return classify(
        sniff(path, skiprows=skiprows, summary=summary),
        classifications,
        yaml_path=yaml_path,
    )
