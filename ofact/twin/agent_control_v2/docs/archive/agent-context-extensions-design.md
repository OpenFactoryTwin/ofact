<!-- This file was developed with AI assistance. -->

# Design-Doc: Agent-Context-Erweiterungen für `agent_control_v2`

**Status:** Entwurf (Design-Doc, keine Code-Änderung)
**Datum:** 2026-09-23
**Bezug:** `open-decisions.md` D5 (in §7 aufgelöst); `utils/agent_context.py`; arc42 `11-risks-technical-debt.md`; `planning-modes-design.md`

---

## 1. Ziel und Kontext

### 1.1 Problemstellung

`utils/agent_context.py` (~1366 Zeilen) enthält die Per-Agent-State-
Datenstrukturen der v2: `OrderProgress`, `ResourceState`,
`NegotiationProgress`, `WorkOrder`, `ProposalStatus` und weitere. Die
arc42-Doku `11-risks-technical-decisions.md` behauptet, diese Klassen seien
"missing" — diese Aussage ist **veraltet** (stale). Die Klassen existieren
und sind substantiell implementiert (VAP-Frontier-Tracking,
Cascade-Updates, Deadlock-Detection).

Die offene Frage (D5, **[HIGH]**) ist: ist die aktuelle Implementierung das
Ziel, oder erfordert v2 Änderungen (neue Felder für Caching, neue
State-Transitions für Quality-of-Communication-Modi)?

### 1.2 Lösungsansatz

Die aktuelle Implementierung in `agent_context.py` ist die **Basis**. Die
v2-Erweiterungen werden **inkrementell** während der Implementierung
hinzugefügt, nicht als upfront-Redesign. Vier Erweiterungsbereiche sind
identifiziert:

1. **Negotiation state tracking** — `NegotiationRecord` existiert bereits;
   ggf. Felder für Mode-abhängige Verhandlungsmetadaten.
2. **Resource availability intervals** — für die Planungs-Modi
   (D1/D2/D3, siehe `planning-modes-design.md`).
3. **SubOrderAgent progress** — Fortschrittsverfolgung pro WorkOrder
   (A1, siehe `pull-planning-deferral-design.md`).
4. **Planning mode state** — welcher Planungs-Modus ist aktiv pro Agent.

### 1.3 Was dieses Doc liefert

- **Bestandsaufnahme**: Der aktuelle Stand von `agent_context.py` —
  welche Klassen existieren, welche Felder, welche Verantwortlichkeit.
- **Vier Erweiterungsbereiche**: Pro Bereich: was wird hinzugefügt, warum,
  und an welcher Stelle (welche Dataclass).
- **Erweiterungsprinzip**: Inkrementell, nicht upfront; eine Dataclass pro
  Agent; keine Modifikation existierender Dataclasses (per
  `agent_control_v2/AGENTS.md`).
- **Entscheidung D5**: In §7 aufgelöst.

### 1.4 Was dieses Doc NICHT liefert

- Keine Code-Änderung (Design-Doc, kein ADR, keine Task-Datei).
- Keine vollständige Feld-spezifikation der Erweiterungen — die genauen
  Feldnamen und Typen entstehen in der Implementierung.
- Kein Caching-Konzept (D6) — DEFERRABLE, siehe `open-decisions.md` D6.
- Keine Quality-of-Communication-Level-Felder (S1) — nur Level 0 (Classic)
  wird in der ersten Iteration implementiert.

---

## 2. Bestandsaufnahme `agent_context.py`

### 2.1 Bestehende Klassen

| Klasse | Zeile | Verantwortlichkeit |
|--------|------|---------------------|
| `ProposalStatus` | L37-49 | Status eines einzelnen Proposals (proposal, rating, accepted, sent) |
| `ResourceState` | L384 | Ressourcen-Zustand (Verfügbarkeit, belegte Slots) |
| `OrderProgress` | L899 | Order-Fortschritt (VAP-Frontier, geplante/ausgeführte PEs) |
| `NegotiationProgress` | (Klasse) | Verhandlungsfortschritt (aktive/abgeschlossene Runden) |
| `WorkOrder` | (Klasse) | Eine WorkOrder (Feature-Pool → VAP-Mapping) |
| `NegotiationRecord` | (Klasse) | Persistente Aufzeichnung einer Verhandlung |

### 2.2 Was bereits funktioniert

- **VAP-Frontier-Tracking**: `OrderProgress` verfolgt, welche VAPs geplant
  wurden und welche als nächstes geplant werden können. Dies ist die
  Grundlage für D2 (Participation Gate, Mode 2/3 — VAP-Frontier-Status).
- **Cascade-Updates**: Wenn ein VAP geplant wird, aktualisiert
  `OrderProgress` automatisch die Frontier für abhängige VAPs.
- **Deadlock-Detection**: `OrderProgress` erkennt, wenn ein Order nicht
  weitergeplant werden kann (alle VAPs blockiert).

### 2.3 Stale-Doku-Korrektur

`11-risks-technical-debt.md` behauptet, `OrderProgress`/`ResourceState`
seien "missing". Diese Aussage ist veraltet. Die Klassen existieren, sind
substantiell implementiert und werden als Basis für v2 verwendet. Der
"missing"-Claim wird **disregarded**.

---

## 3. Erweiterungsbereich 1 — Negotiation State Tracking

### 3.1 Was existiert

`NegotiationRecord` und `NegotiationProgress` existieren bereits und
verfolgen aktive/abgeschlossene Verhandlungsrunden. `ProposalStatus`
(L37-49) tracked den Status einzelner Proposals:

```python
@dataclass
class ProposalStatus:
    proposal: Proposal
    rating: Optional[float]
    accepted: Optional[bool]
    sent: bool
```

### 3.2 Was hinzukommt

In der ersten Iteration sind **keine neuen Felder** erforderlich. Die
existierenden Klassen decken den Contract-Net-Standardfluss ab:
- CFP gesendet → Proposals gesammelt → Evaluierung → Accept/Reject.

Wenn Mode-abhängige Verhandlungsmetadaten benötigt werden (z.B.
"welcher Planungs-Modus war aktiv, als dieser CFP gesendet wurde?"),
werden diese als Felder in `NegotiationRecord` hinzugefügt — aber erst,
wenn die Implementierung den Bedarf zeigt.

### 3.3 Implementierungs-Prinzip

Nach `agent_control_v2/AGENTS.md`: eine Dataclass pro Agent; keine
Modifikation existierender Dataclasses. `NegotiationRecord` ist eine
gemeinsame Dataclass (nicht Agent-spezifisch). Erweiterungen erfolgen
durch Hinzufügen von Feldern mit Defaults (rückwärtskompatibel), nicht
durch Änderung bestehender Felder.

---

## 4. Erweiterungsbereich 2 — Resource Availability Intervals

### 4.1 Was existiert

`ResourceState` (L384) verfolgt die Ressourcen-Verfügbarkeit und belegte
Slots. Die Datenstruktur ist vorhanden, aber die **Verknüpfung mit den
Planungs-Modi** (D1/D2/D3) fehlt.

### 4.2 Was hinzukommt

Für die Planungs-Modi (siehe `planning-modes-design.md`) benötigt der RA
Zugriff auf seine Verfügbarkeits-Intervalle in einer Form, die
`find_slots` (Mode 2/3) bzw. die einfache Intervall-Abfrage (Mode 1)
verarbeiten kann.

Die Erweiterung betrifft primär die **Methoden** auf `ResourceState`
(freie Intervalle abfragen, Slots reservieren), nicht die Datenstruktur
selbst. Die Verfügbarkeits-Intervalle werden aus dem `AvailabilityPlan`
der Ressource abgeleitet (State Model), nicht im Context gespeichert.

### 4.3 Was im Context gespeichert wird

- **Aktive Reservierungen**: Welche Slots wurden bereits für geplante PEs
  reserviert? (Existiert bereits in `ResourceState`.)
- **Mode-abhängige Cache-Felder** (optional, inkrementell): Wenn die
  Performance es erfordert, können freie Intervalle gecacht werden. D6
  (Caching) ist DEFERRABLE — in der ersten Iteration wird nichts gecacht.

---

## 5. Erweiterungsbereich 3 — SubOrderAgent Progress

### 5.1 Was existiert

`WorkOrder` existiert als Klasse in `agent_context.py`. `OrderProgress`
vertracked den Fortschritt eines Orders auf VAP-Ebene.

### 5.2 Was hinzukommt

Mit A1 (SubOrderAgent in scope für v2, siehe
`pull-planning-deferral-design.md`) wird pro WorkOrder ein eigener
Fortschritts-Tracker benötigt. Ein SubOrderAgent repräsentiert eine
WorkOrder innerhalb eines Orders und nimmt an Verhandlungen teil.

Die Erweiterung ist eine neue Dataclass `SubOrderProgress` (oder
Erweiterung von `WorkOrder` um Fortschrittsfelder), die verfolgt:
- Welcher VAP der WorkOrder ist aktuell in Verhandlung?
- Welche VAPs sind geplant / ausgeführt?
- Frontier-Status der WorkOrder (analog `OrderProgress`-Frontier, aber
  auf WorkOrder-Ebene).

### 5.3 Implementierungs-Prinzip

Nach `agent_control_v2/AGENTS.md`: eine Dataclass pro Agent. Der
SubOrderAgent bekommt seine eigene Context-Dataclass. `OrderProgress`
(des übergeordneten Order Agents) aggregiert die SubOrder-Fortschritte,
wird aber nicht modifiziert.

---

## 6. Erweiterungsbereich 4 — Planning Mode State

### 6.1 Was existiert

Aktuell gibt es kein Feld für den aktiven Planungs-Modus in
`agent_context.py`. Die Planungs-Modi (D1/D2/D3, siehe
`planning-modes-design.md`) sind ein Behaviour-Konzept — das Mode-Branching
lebt in den FSM-Callbacks, nicht in den Agent-Klassen.

### 6.2 Was hinzukommt

Der aktive Modus wird pro Agent im Context gespeichert, damit die
FSM-Callbacks ihn lesen können. Die Speicherung erfolgt in einer
Erweiterung der Agent-Context-Dataclass:

- `OrderPoolContext` (E-006, `utils/agent_context.py`) erhält ein Feld
  `planning_mode: int` (0=Queue/Light, 1=Deep, 2=ML).
- Der RA-Context erhält ein analoges Feld, falls der RA den Modus kennen
  muss (Mode 2/3: RA führt `find_slots` aus — er muss wissen, dass er
  im Deep-Modus ist).

### 6.3 Konfigurations-Quelle

Der Modus wird bei der Agent-Erstellung (in `setup()`) aus einer
Konfiguration gesetzt. Die Konfigurationsquelle ist die
`ConfigurationProvider` (SV2: liest direkt aus dem State Model). Der
Modus ist **pro Agent** konfigurierbar, nicht global — verschiedene Agents
können in verschiedenen Modi operieren.

### 6.4 Implementierungs-Ort

Das Feld `planning_mode` wird der jeweiligen Agent-Context-Dataclass
hinzugefügt (nicht einer Basisklasse — die Context-Dataclasses sind
unabhängig). Die FSM-Callbacks lesen den Modus aus ihrem Context.

---

## 7. Entscheidungen

### D5 — `OrderProgress` / `ResourceState` completeness

**Entscheidung:** Die aktuelle Implementierung in `agent_context.py`
(~1366 Zeilen) ist die Basis. Die v2-Erweiterungen werden inkrementell
während der Implementierung hinzugefügt, nicht als upfront-Redesign:

1. **Negotiation state tracking** — `NegotiationRecord` existiert; keine
   neuen Felder in der ersten Iteration, ausser die Implementierung zeigt
   Bedarf.
2. **Resource availability intervals** — primär Methoden auf
   `ResourceState`, nicht neue Datenstrukturen. Verfügbarkeit kommt aus
   dem `AvailabilityPlan` (State Model).
3. **SubOrderAgent progress** — neue Dataclass `SubOrderProgress` (oder
   WorkOrder-Erweiterung) für pro-WorkOrder-Fortschrittsverfolgung.
4. **Planning mode state** — Feld `planning_mode` in der jeweiligen
   Agent-Context-Dataclass.

Der veraltete "missing"-Claim in `11-risks-technical-debt.md` wird
disregarded.

**Quelle:** `open-decisions.md` D5 (L198-214).

---

## 8. Offene Fragen

- **SubOrderProgress-Form**: Eigene Dataclass oder Erweiterung von
  `WorkOrder`? Die Entscheidung entsteht in der Implementierung, wenn
  A1 (SubOrderAgent) umgesetzt wird. Beide Ansätze sind mit dem
  "eine Dataclass pro Agent"-Prinzip kompatibel.
- **Planning-Mode-Default**: Welcher Modus ist der Default, wenn keine
  Konfiguration vorhanden ist? Vorgesehen: Mode 1 (Queue/Light) als
  einfachster Modus. Endgültige Entscheidung in der Implementierung.
- **Erweiterungsreihenfolge**: Welche der vier Bereiche wird zuerst
  implementiert? Vorgeschlagen: (4) Planning mode state (kleinste
  Änderung, aktiviert D1-D3), dann (2) Resource availability (für
  Mode 2/3), dann (3) SubOrderAgent progress (für A1), dann (1)
  Negotiation state tracking (nur bei Bedarf).

---

## 9. Referenzen

- `ofact/twin/agent_control_v2/docs/open-decisions.md` — D5 (L198-214),
  D6 (L216-225, DEFERRABLE).
- `ofact/twin/agent_control_v2/utils/agent_context.py` — `ProposalStatus`
  (L37-49), `ResourceState` (L384), `OrderProgress` (L899),
  `NegotiationProgress`, `WorkOrder`, `NegotiationRecord`.
- `ofact/twin/agent_control_v2/docs/planning-modes-design.md` — D1/D2/D3,
  Mode-Branching in FSM-Callbacks.
- `ofact/twin/agent_control_v2/docs/pull-planning-deferral-design.md` —
  A1 (SubOrderAgent scope).
- `ofact/twin/agent_control_v2/AGENTS.md` — Layer-Split, Per-Agent-State-
  vs-Stateless-Helpers, "eine Dataclass pro Agent".
- `docs/architecture/11-risks-technical-debt.md` — stale "missing"-Claim
  (disregarded per D5).
