<!-- This file was developed with AI assistance. -->

# Design-Doc: Verhandlungsprotokoll für `agent_control_v2`

**Status:** Entwurf (Design-Doc, keine Code-Änderung)
**Datum:** 2026-09-23
**Bezug:** `open-decisions.md` P1, P2, P3, P4, P5 (in §6 aufgelöst); `states/initiator.py`; `behaviours/order.py`; `behaviours/resource.py`; arc42 `06-runtime-view.md`, `10-quality-requirements.md`

---

## 1. Ziel und Kontext

### 1.1 Problemstellung

Das v2-Verhandlungsprotokoll basiert auf dem Contract-Net-Interaction-Protokoll
(CNET) mit den v2 FSM-Basisklassen `InitiatorSendCFPBehaviour` und
`InitiatorEvaluateProposalsBehaviour`. Die Robustheits- und Terminierungsregeln
sind jedoch in `open-decisions.md` als **[BLOCKER]** bzw. **[HIGH]** markiert:

- **P1** — Timeout/Retry bei Non-Response: `10-quality-requirements.md` Q7
  markiert dies als undefiniertes Verhalten.
- **P2** — CFP-Deadline-Berechnung: ADR-08 sagt "deadline-based
  coordination", aber keine Formel ist definiert.
- **P3** — Rekursive CNET-Terminierung: ADR-02 erlaubt rekursive
  Contract-Net-Ketten, aber keine maximale Rekursionstiefe ist definiert.
- **P4** — Robustheit bei Partial-Failure: `10` markiert dies als
  aspired-but-open.
- **P5** — Spekulative Proposals: ADR-10 sagt "evaluate speculative
  proposals", aber die Logik ist ein Stub.

Diese fünf Punkte müssen konkretisiert werden, bevor die erste funktionierende
v2 das Protokoll korrekt ausführt.

### 1.2 Lösungsansatz

- **P1**: Bei Verhandlungsfehler versucht der OA zuerst die Auswahl eines
  alternativen VAP; erst wenn kein alternativer VAP verfügbar ist, wird der
  Order für den nächsten Tick neu eingereiht.
- **P2**: Event-getrieben — alle erwarteten RAs haben geantwortet ist der
  primäre Trigger; ein grosszügiger globaler Cap (`current_tick + N`, N=10
  Ticks) fungiert als Sicherheitsnetz.
- **P3**: Keine künstliche maximale Rekursionstiefe — die Terminierung ist
  domänengetrieben.
- **P4**: `NotImplementedError` in der ersten v2-Iteration; Robustheit ist
  aufgeschoben.
- **P5**: Keine spekulativen Proposals in v2; der Stub bleibt ein No-Op.

### 1.3 Was dieses Doc liefert

- **P1 Retry-Strategie**: Alternative-VAP-Auswahl vor Re-Queue, mit
  Referenz auf die `OrderProgress`-VAP-Frontier in `agent_context.py`.
- **P2 Deadline-Mechanik**: Event-getriebener primärer Trigger
  (`expected.issubset(received)`) + globaler Cap als Sicherheitsnetz,
  mit Quellcode-Referenz auf `states/initiator.py:172`.
- **P3 Terminierung**: Domänengetriebene Terminierung statt künstlichem
  Limit, mit Begründung der existierenden Domain-Constraints.
- **P4/P5 Deferral-Begründung**: Warum beide in der ersten Iteration
  aufgeschoben sind und was der Stub-Status genau bedeutet.

### 1.4 Was dieses Doc NICHT liefert

- Keine Code-Änderung (Design-Doc, kein ADR, keine Task-Datei).
- Kein vollständiges Robustheits-Konzept (P4) — nur die Deferral-Begründung.
- Kein spekulativen-Proposals-Algorithmus (P5) — nur die No-Op-Entscheidung.
- Keine Quality-of-Communication-Level-Definition (S1/S2) — siehe
  `open-decisions.md` §4.

---

## 2. P1 — Timeout / Retry bei Agent Non-Response

### 2.1 Aktuell

`10-quality-requirements.md` (Q7) markiert das Timeout-/Retry-Verhalten als
undefiniert. Die v2-Basisklassen (`InitiatorEvaluateProposalsBehaviour`)
sammeln Proposals bis zur Deadline, aber die Reaktion auf "keine akzeptablen
Proposals" ist nicht definiert.

### 2.2 Retry-Strategie

Die Retry-Strategie ist **zweistufig**:

1. **Alternative-VAP-Auswahl (priorisiert)**: Wenn die Verhandlung für einen
   VAP fehlschlägt (keine akzeptablen Proposals oder alle abgelehnt),
   versucht der OA, einen **alternativen VAP** auszuwählen. Die
   VAP-Frontier-Logik in `OrderProgress` (`agent_context.py`) verfolgt,
   welche VAPs geplant wurden und welche noch offen sind. Alternative VAPs
   sind VAPs, die den gleichen Fertigungsschritt auf unterschiedliche Weise
   realisieren (verschiedene `Process`-Instanzen mit gleichem Feature-Bezug).

2. **Re-Queue (Fallback)**: Wenn kein alternativer VAP verfügbar ist, wird
   der Order für den **nächsten Tick** neu eingereiht. Dies ist kein
   simples Re-Queue — die Alternative-VAP-Auswahl wird **zuerst** versucht.

### 2.3 Implementierungs-Ort

Die Retry-Logik lebt im OA-FSM-Behaviour (`OrderReleaseEvaluateProposals`
bzw. der Evaluations-Callback), das die Proposal-Ergebnisse auswertet. Der
Callback liest die VAP-Frontier aus dem `OrderProgress`-Kontext und
entscheidet: Alternative-VAP-Auswahl → neuen CFP senden; oder Re-Queue →
Order in den nächsten Tick verschieben.

### 2.4 Was NICHT passiert

- **Kein Backoff-Strategie**: Es gibt keine exponentielle Wartezeit. Der
  Re-Queue erfolgt auf den nächsten Tick (1-Tick-Abstand).
- **Keine Agent-Markierung als "unreachable"**: Non-Responder werden nicht
  in der Directory Facade (DF) markiert. Die DF-Suche bleibt unverändert.
- **Kein Escalation**: Es gibt keine Eskalation an einen übergeordneten
  Agenten. Der OA entscheidet selbstständig.

---

## 3. P2 — CFP-Deadline-Berechnung

### 3.1 Aktuell

ADR-08 sagt "deadline-based coordination", aber keine Formel ist definiert.
Die v2-Basisklassen verwenden `cfp.deadline_tick` als Feld in der
CFP-Nachricht (`messaging_models.py`).

### 3.2 Primärer Trigger: Event-getrieben

Die CFP-Evaluation startet, sobald **alle erwarteten RAs geantwortet haben**.
Die Implementierung in `states/initiator.py:172` prüft:

```python
expected = set(record.receivers)
received = set(record.proposals.keys())
if expected.issubset(received):
    # Alle Antworten eingetroffen → Evaluation starten
```

`record.receivers` ist die Menge der CFP-Empfänger (von `LookUpCandidates`
bestimmt). `record.proposals` ist das Dict der eingegangenen Proposals
(keyed by Agent-ID). Sobald `expected.issubset(received)` gilt, wird die
Evaluation ausgelöst — unabhängig von der Deadline.

### 3.3 Sicherheitsnetz: Globaler Cap

Ein **grosszügiger globaler Cap** fungiert als Sicherheitsnetz für
Non-Responder:

```
deadline_tick = current_tick + N   (N = 10 Ticks)
```

Wenn die Deadline erreicht wird, ohne dass alle RAs geantwortet haben,
werden die fehlenden RAs als **implizite Verweigerung** behandelt: sie
fehlen im `proposals`-Dict und werden bei der Evaluation als "kein
Proposal" betrachtet. Die Evaluation läuft mit den vorhandenen Proposals.

### 3.4 N = 10 Ticks — Begründung

Der Wert N=10 ist **grosszügig** gewählt. Ein CFP-Roundtrip (CFP senden →
RA evaluiert → Proposal senden → OA evaluiert) dauert typischerweise 1–2
Ticks. 10 Ticks decken auch den Fall ab, dass ein RA mehrere CFPs
nacheinander verarbeitet oder kurzzeitig blockiert ist. Der Cap ist kein
Performance-Parameter — er ist ein Notfall-Timeout, das in der Praxis
fast nie greifen sollte (der event-getriebene Trigger ist der Regelfall).

### 3.5 Konsequenz für Non-Responder

Non-Responder am Cap werden **nicht** speziell behandelt:
- Kein Flag in der DF.
- Keine Exclude-List für zukünftige CFPs.
- Keine Retry-Nachricht an den Non-Responder.

Der OA behandelt sie einfach als "kein Proposal" und fährt mit der
Evaluation der vorhandenen Proposals fort. Wenn keine akzeptablen
Proposals vorliegen, greift P1 (Alternative-VAP-Auswahl oder Re-Queue).

### 3.6 Implementierungs-Ort

Die Deadline-Mechanik lebt in `states/initiator.py`:
- `CollectProposals`-State prüft bei jedem eingehenden Proposal, ob
  `expected.issubset(received)` gilt (primärer Trigger).
- `TickRequest` (`states/initiator.py:140-144`) mit
  `wake_self_at_tick=cfp.deadline_tick` sorgt für den Cap-Trigger:
  wenn die Deadline erreicht wird, weckt der Tick den Initiator zur
  Evaluation — auch wenn nicht alle Antworten vorliegen.

---

## 4. P3 — Rekursive CNET-Terminierung

### 4.1 Aktuell

ADR-02 erlaubt rekursive Contract-Net-Ketten: ein RA kann bei der
Proposal-Erstellung feststellen, dass er Sub-Prozesse benötigt (z.B.
Transport für Material) und dafür eigene CFPs als Initiator aussenden.
Die Terminierungsbedingung war offen.

### 4.2 Domänengetriebene Terminierung

Es wird **keine künstliche maximale Rekursionstiefe** eingeführt. Die
Terminierung ist **domänengetrieben**:

- Ein Order Agent, der keine weiteren Abhängigkeiten hat, stoppt die
  Kette. Die Abhängigkeiten sind durch den Priority Chart und die
  `WorkOrder`-Struktur definiert.
- Die existierenden Domain-Constraints begrenzen die Rekursion bereits:
  - Die Anzahl der VAPs pro Order ist endlich.
  - Die Prozesskette (Priority Chart) ist azyklisch (DAG).
  - Jede Rekursionsebene entspricht einem Sub-Prozess, der in der
    Prozesskette definiert ist — die Kette endet, wenn alle VAPs geplant
    sind.

### 4.3 Warum kein künstliches Limit

Ein künstliches `max_depth` würde entweder:
- zu niedrig gewählt → legitime Planungen abbrechen, oder
- zu hoch gewählt → niemals greifen (toter Code).

Die Domänen-Constraints sind **strikt** genug: die Prozesskette ist ein
DAG mit endlicher Tiefe, und jeder VAP erzeugt maximal eine Rekursionsebene
(sein Sub-Prozess ist wieder ein endlicher DAG-Knoten).

### 4.4 Implementierungs-Ort

Keine Implementierung erforderlich — die Terminierung ergibt sich
natürlich aus der DAG-Struktur der Prozesskette und der `WorkOrder`-
Definition. Die v2 FSM-Basisklassen brechen die Kette automatisch, wenn
ein Initiator keine weiteren CFPs aussendet (kein Sub-Prozess benötigt).

---

## 5. P4 — Robustheit / Partial-Failure-Toleranz (aufgeschoben)

### 5.1 Aktuell

`10-quality-requirements.md` markiert Robustheit bei Partial-Failure als
"aspired-but-open". Die Frage: was passiert, wenn ein Agent in einer
Multi-Party-Verhandlung mittendrin abstürzt?

### 5.2 Deferral-Entscheidung

In der ersten v2-Iteration wird `NotImplementedError` bei
Partial-Failure raised. Das bedeutet:
- Wenn ein Agent in einer laufenden Verhandlung abstürzt, schlägt die
  Verhandlung fehl.
- Es gibt kein Continue-with-remaining, kein Retry des fehlenden Agents.
- Der OA behandelt den Fehler wie einen Verhandlungsfehler (P1:
  Alternative-VAP-Auswahl oder Re-Queue).

### 5.3 Warum aufgeschoben

Partial-Failure-Toleranz erfordert:
- Crash-Detection (Agent-Heartbeat oder Timeout-Verfeinerung).
- Recovery-Strategie (State-Checkpointing, Replay).
- Konsistenzsicherung (verwaiste Proposals, halb-akzeptierte CFPs).

Dies ist ein eigener Robustheits-Strang, der die erste Iteration
überlasten würde. Die v2-Architektur ist so ausgelegt, dass
Robustheit **inkrementell** hinzugefügt werden kann, ohne die
Protokoll-Basisklassen zu ändern.

### 5.4 Stub-Status

Der Stub ist ein explizites `raise NotImplementedError(...)` in der
Error-Handling-Path des Evaluations-Callbacks. Es ist **kein** stiller
Fehler — der Agent stürzt kontrolliert ab mit einer klaren Meldung.

---

## 6. P5 — Spekulative Proposals (aufgeschoben)

### 6.1 Aktuell

ADR-10 sagt "evaluate speculative proposals", aber die Logik ist ein
Stub. Spekulative Proposals sind Proposals, die ein Agent **ohne**
explizite CFP-Anfrage sendet, basierend auf einer Vorhersage, dass ein
anderer Agent diese Kapazität bald benötigen könnte.

### 6.2 Deferral-Entscheidung

Keine spekulativen Proposals in v2. Die `evaluate speculative proposals`-
Logik bleibt ein **No-Op-Stub**.

### 6.3 Warum aufgeschoben

Spekulative Proposals erfordern:
- Ein Vorhersagemodell (welcher Agent wird welche Kapazität wann
  benötigen?).
- Eine Bewertungsmetrik (cost, time, risk) für nicht-angefragte Proposals.
- Eine Revocation-Logik (kann ein spekulative Proposal zurückgezogen
  werden, wenn der vorhergesagte Bedarf nicht eintritt?).

Das Hinzufügen spekulativer Proposals würde das Protokoll von einem
reaktiven (CFP-getriebenen) zu einem proaktiven System verändern — das
ist ein grundlegender Architekturwandel, nicht eine additive Erweiterung.

### 6.4 Stub-Status

Der Stub ist eine No-Op-Funktion (`pass` oder `return None`). Sie wird
von der Evaluations-Logik aufgerufen, tut aber nichts. Es wird keine
spekulativen Proposals erzeugt, keine bewertet, keine akzeptiert.

---

## 7. Entscheidungen

### P1 — Timeout / Retry bei Agent Non-Response

**Entscheidung:** Bei Verhandlungsfehler versucht der OA zuerst, einen
alternativen VAP auszuwählen. Wenn kein alternativer VAP verfügbar ist,
wird der Order für den nächsten Tick re-gequeued. Dies ist kein simples
Re-Queue — die Alternative-VAP-Auswahl wird zuerst versucht.

**Quelle:** `open-decisions.md` P1 (L77-80).

### P2 — CFP-Deadline-Berechnung

**Entscheidung:** Event-getrieben — alle erwarteten RAs haben geantwortet
ist der primäre Trigger (`expected.issubset(received)` an
`states/initiator.py:172`). Ein grosszügiger globaler Cap
(`current_tick + N`, N=10 Ticks) fungiert als Sicherheitsnetz.
Non-Responder am Cap werden als implizite Verweigerung behandelt (fehlen
im `proposals`-Dict).

**Quelle:** `open-decisions.md` P2 (L91-94).

### P3 — Rekursive CNET-Terminierung

**Entscheidung:** Keine künstliche maximale Rekursionstiefe. Die
Terminierung ist domänengetrieben — ein Order Agent ohne weitere
Abhängigkeiten stoppt die Kette. Die existierenden Domain-Constraints
(Priority Chart als azyklischer DAG, endliche VAP-Anzahl) begrenzen die
Rekursion bereits.

**Quelle:** `open-decisions.md` P3 (L104-106).

### P4 — Robustheit / Partial-Failure-Toleranz

**Entscheidung:** `NotImplementedError` in der ersten v2-Iteration.
Robustheit ist aufgeschoben. Der Stub ist ein explizites Raise, kein
stiller Fehler.

**Quelle:** `open-decisions.md` P4 (L117-118).

### P5 — Spekulative Proposals

**Entscheidung:** Keine spekulativen Proposals in v2. Die
`evaluate speculative proposals`-Logik bleibt ein No-Op-Stub.

**Quelle:** `open-decisions.md` P5 (L129-130).

---

## 8. Offene Fragen

- **P1 — Alternative-VAP-Auswahl-Logik**: Wie genau bestimmt der OA, welche
  VAPs "alternativ" sind? Die `OrderProgress`-VAP-Frontier verfolgt
  geplante/offene VAPs, aber die Auswahl-Heuristik (welcher alternative
  VAP wird als nächstes versucht?) entsteht in der Implementierung.
- **P2 — N-Kalibrierung**: N=10 Ticks ist ein konservativer Schätzwert.
  In der Implementierung kann N pro Planungs-Modus (D1) variieren —
  Mode 1 (Queue/Light) könnte ein kleineres N erlauben, da RAs schneller
  antworten. Dies ist ein Konfigurationspunkt, kein Design-Entscheid.
- **P4 — Robustheits-Roadmap**: Wann wird P4 adressiert? Das hängt von der
  Stabilität der ersten v2-Iteration ab. Die Architektur erlaubt
  inkrementelle Ergänzung ohne Basisklassen-Änderung.

---

## 9. Referenzen

- `ofact/twin/agent_control_v2/docs/open-decisions.md` — P1, P2, P3, P4, P5
  (L68-130).
- `ofact/twin/agent_control_v2/states/initiator.py` — `CollectProposals`
  (L150+), `TickRequest` (L140-144), `expected.issubset(received)` (L172).
- `ofact/twin/agent_control_v2/behaviours/order.py:95-121` — OA-Responder-
  Stubs (`eval_cfp_fn`, `build_proposal_fn`).
- `ofact/twin/agent_control_v2/behaviours/resource.py:96-124` — RA-Responder-
  Stubs.
- `ofact/twin/agent_control_v2/utils/agent_context.py` — `OrderProgress`
  (L899, VAP-Frontier), `ProposalStatus` (L37-49),
  `NegotiationProgress`.
- `ofact/twin/agent_control_v2/utils/messaging_models.py` — CFP/Proposal-
  Klassen mit `deadline_tick`-Feld.
- `ofact/twin/agent_control_v2/docs/architecture/09-architecture-decisions.md`
  — ADR-02 (rekursiver Contract Net), ADR-08 (deadline-based
  coordination), ADR-10 (evaluate speculative proposals).
- `docs/architecture/06-runtime-view.md` — Push-Planung, Verhandlungsablauf.
- `docs/architecture/10-quality-requirements.md` — Q7 (Timeout/Retry),
  Robustheits-Qualitätsziele.
