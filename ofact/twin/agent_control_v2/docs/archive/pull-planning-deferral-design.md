<!-- This file was developed with AI assistance. -->

# Design-Doc: Pull-Planning-Deferral & Szenario-Init für `agent_control_v2`

**Status:** Entwurf (Design-Doc, keine Code-Änderung)
**Datum:** 2026-09-23
**Bezug:** `open-decisions.md` A3, A1, DA3, DA2 (in §6 aufgelöst); `docs/order-agent-v2-concept.md`; arc42 `06-runtime-view.md`, `11-risks-technical-debt.md`

---

## 1. Ziel und Kontext

### 1.1 Problemstellung

Vier Entscheidungen aus `open-decisions.md` betreffen den Scope und die
Initialisierung der v2 und sind für die erste funktionierende Iteration
zu klären:

- **A3** — Pull / Upstream-Planung: die arc42-Doku `06-runtime-view.md`
  definiert nur Push-Planung; Pull/Upstream ist `⚠️ _open`.
- **A1** — SubOrderAgent: erscheint in `05-building-blocks.md` (Level 2
  Diagramm), hat aber keine Klasse, keine Task-Datei und kein ADR.
- **DA3** — `WorkOrder`-Generierung: `agent_context.py` hat eine
  `WorkOrder`-Klasse, aber keine Generierungslogik.
- **DA2** — Hardcoded-Szenario-Init: `11-risks-technical-debt.md` listet
  "hardcoded scenario init (Excel)" als medium debt.

### 1.2 Lösungsansatz

- **A3**: Push-only für die erste Iteration. Pull/Upstream-Planung
  (Ressourcen fordern Arbeit an) ist eine spätere Iteration.
- **A1**: SubOrderAgent IS in scope für v2. Repräsentiert eine WorkOrder
  innerhalb eines Orders, nimmt an Verhandlungen teil.
- **DA3**: Der Order Agent erstellt WorkOrders. Beim DT-Laden generiert
  der OA WorkOrders aus der Sales-Order-Konfiguration via
  ConfigurationProvider.
- **DA2**: t_shirt-Szenario als v2-Init-Quelle. `main_v2.py` alongside
  `projects/bicycle_world/scenarios/t_shirt/main.py`.

### 1.3 Was dieses Doc liefert

- **A3 Push-only-Begründung**: Was Push bedeutet, was ausgeschlossen ist,
  und warum die Deferral sicher ist.
- **A1 SubOrderAgent-Definition**: Rolle, Scope, Beziehung zu OA und
  WorkOrder.
- **DA3 WorkOrder-Generierung**: Wer, wann, aus welcher Quelle.
- **DA2 Szenario-Init**: Konkreter Datei-Pfad, was `main_v2.py` enthält.

### 1.4 Was dieses Doc NICHT liefert

- Keine Code-Änderung (Design-Doc, kein ADR, keine Task-Datei).
- Kein Pull-Planungs-Algorithmus (A3) — nur die Deferral-Begründung.
- Keine vollständige SubOrderAgent-Klassenspezifikation (A1) — die
  Details entstehen in der Implementierung.
- Kein deklaratives Szenario-Format (DA1) — DEFERRABLE, siehe
  `open-decisions.md` DA1.

---

## 2. A3 — Pull / Upstream-Planung (aufgeschoben)

### 2.1 Aktuell

`06-runtime-view.md` definiert Push-Planung: der Order Agent initiiert die
Planung, indem er CFPs an Resource Agents sendet. Pull/Upstream-Planung
(Ressourcen fordern Arbeit an, weil sie Leerlauf haben) ist als
`⚠️ _open` markiert.

### 2.2 Push-only in der ersten Iteration

Die erste v2-Iteration implementiert **ausschliesslich Push-Planung**:
- Der Order Agent treibt die Planung: er sendet CFPs für die nächsten
  offenen VAPs.
- Der Resource Agent reagiert: er empfängt CFPs, bewertet, sendet
  Proposals.
- Es gibt keinen Pfad, auf dem ein Resource Agent unaufgefordert Arbeit
  anfordert.

### 2.3 Was Pull/Upstream wäre

Pull/Upstream-Planung würde bedeuten:
- Ein Resource Agent erkennt Leerlauf (freie Kapazität) und sendet eine
  Anfrage an den Order Pool Agent: "Ich habe Kapazität von Tick X bis
  Tick Y — was gibt es zu tun?"
- Der OPA würde dann passende Orders oder VAPs identifizieren und dem
  RA zuweisen.

Dies erfordert:
- Ein neues Nachrichtentyp (Work-Request statt CFP).
- Eine neue FSM-Behaviour auf RA-Seite (Initiator statt Participant).
- Eine Matching-Logik auf OPA-Seite (Welcher Order passt zur freien
  Kapazität?).
- Eine Konfliktlösung bei konkurrierenden Work-Requests.

### 2.4 Warum aufgeschoben

Push-Planung ist das einfachere, bewährte Modell (v1 verwendet Push).
Die v2-Architektur ist für Push ausgelegt: die FSM-Basisklassen
(`InitiatorSendCFPBehaviour`, `InitiatorEvaluateProposalsBehaviour`)
sind Initiator-seitig auf dem Order Agent. Pull würde die Rollen
umdrehen — das ist ein grundlegender Erweiterungsstrang, der die erste
Iteration überlasten würde.

Die Deferral ist **sicher**: die v2-Architektur erlaubt Pull als
additive Erweiterung. Ein Pull-Behaviour kann später hinzugefügt werden,
ohne die Push-Pfade zu ändern.

---

## 3. A1 — SubOrderAgent (in scope)

### 3.1 Aktuell

`SubOrderAgent` erscheint im `05-building-blocks.md` Level-2-Diagramm, hat
aber keine Klasse, keine Task-Datei und kein ADR. Die Frage war: in scope
für diese Iteration, aufgeschoben, oder aus der Ziel-Architektur entfernt?

### 3.2 Entscheidung: in scope

SubOrderAgent **ist in scope für v2**. Er repräsentiert **eine WorkOrder**
innerhalb eines Orders und nimmt an Verhandlungen teil.

### 3.3 Rolle

| Aspekt | Wert |
|--------|------|
| Repräsentiert | Eine WorkOrder (Feature-Pool → VAP-Mapping für einen Teil-Auftrag) |
| Übergeordnet | Order Agent (OA) — hält die `Order`, erstellt WorkOrders |
| Teilnehmer | Nimmt an Contract-Net-Verhandlungen teil (Initiator für die VAPs seiner WorkOrder) |
| Basis-Klasse | `DigitalTwinAgent` (wie OA, RA, OPA) |
| Kontext | Eigene Context-Dataclass (SubOrderProgress, siehe `agent-context-extensions-design.md` §5) |

### 3.4 Beziehung zum Order Agent

- Der Order Agent **erstellt** WorkOrders (DA3) und erzeugt pro WorkOrder
  einen SubOrderAgent.
- Der SubOrderAgent **erbt** die Verhandlungsverantwortung für seine
  WorkOrder: er sendet CFPs, evaluiert Proposals, trifft Accept/Reject-
  Entscheidungen.
- Der OA behält die **Gesamt-Fortschrittsverfolgung** (`OrderProgress`),
  aggregiert die SubOrder-Fortschritte.
- Der OA greift **nicht** in die Verhandlung des SubOrderAgents ein —
  die Verhandlungslogik lebt im SubOrderAgent.

### 3.5 Warum in scope

Die Trennung von Order-Ebene (OA) und WorkOrder-Ebene (SubOrderAgent)
ist architektonisch sauber:
- Der OA ist für die Order-Gesamtsteuerung zuständig (welche WorkOrders
  existieren, Gesamtfortschritt).
- Der SubOrderAgent ist für die konkrete Verhandlung zuständig
  (CFP/Proposal/Decision für die VAPs seiner WorkOrder).

Ohne SubOrderAgent müsste der OA alle WorkOrders gleichzeitig verhandeln
— das würde den OA zu einem Monolithen machen und die Testbarkeit
reduzieren. Die Trennung ermöglicht **isolierte Verhandlungstests** pro
WorkOrder.

### 3.6 Was in der ersten Iteration noch nicht spezifiziert ist

- Die genaue `setup()`-Methode des SubOrderAgents (welche Behaviours,
  welche FSM-States) entsteht in der Implementierung.
- Die Lebensdauer eines SubOrderAgents: wird er nach Abschluss seiner
  WorkOrder zerstört, oder bleibt er für eventuelle Re-Planungen aktiv?
  Entscheidung in der Implementierung.

---

## 4. DA3 — WorkOrder-Generierung

### 4.1 Aktuell

`agent_context.py` hat eine `WorkOrder`-Klasse, aber keine
Generierungslogik. Die Frage: wer erstellt WorkOrders (Order Agent beim
DT-Laden? ein separater Orchestrator? aus Sales-order-config via
ConfigurationProvider?).

### 4.2 Entscheidung: Order Agent erstellt WorkOrders

Der **Order Agent** erstellt WorkOrders. Beim DT-Laden generiert der OA
WorkOrders aus der Sales-Order-Konfiguration via ConfigurationProvider.

### 4.3 Ablauf

1. **DT-Laden**: Der State Model wird deserialisiert (existing v1
   mechanism). Die Orders sind als `Order`-Objekte im State Model
   vorhanden (mit Feature Pool).
2. **OA-Setup**: Der OA wird für einen Order instanziiert. In `setup()`
   liest der OA die Sales-Order-Konfiguration via
   `ConfigurationProvider` (SV2: liest direkt aus dem State Model).
3. **WorkOrder-Generierung**: Aus der Sales-Order-Konfiguration leitet
   der OA die WorkOrders ab. Jede WorkOrder mappt einen Teil des Feature
   Pools auf Value-Added Processes (VAPs).
4. **SubOrderAgent-Erstellung**: Pro WorkOrder erzeugt der OA einen
   SubOrderAgent (A1).

### 4.4 ConfigurationProvider

Der `ConfigurationProvider` (SV2) liest direkt aus dem State Model
(`StateModel`), same as v1. Die Transfer-Schicht (`Transferschicht`)
stellt die Daten bereit. Es gibt keinen separaten Config-Service und
keine dateibasierte Konfiguration. Authentifizierung ist nicht
erforderlich (in-process access to the state model).

### 4.5 Implementierungs-Ort

Die WorkOrder-Generierungslogik lebt im OA (`setup()` oder einer
dedizierten Methode). Die Logik ist **stateless** (reine Ableitung aus
der Sales-Order-Konfiguration) und kann in
`utils/release_strategies.py` oder einer eigenen Utility-Funktion
untergebracht werden (per `agent_control_v2/AGENTS.md`: stateless
sequencing → free functions in `utils/`).

---

## 5. DA2 — Szenario-Init (t_shirt, main_v2.py)

### 5.1 Aktuell

`11-risks-technical-debt.md` listet "hardcoded scenario init (Excel)" als
medium debt. Die Frage: welche Ersatzquelle (deklarative Datei? DT-
Serialisierung? DB?).

### 5.2 Entscheidung: t_shirt + main_v2.py

Verwende das **t_shirt-Szenario** als v2-Init-Quelle. Erstelle
`main_v2.py` **neben** dem existierenden
`projects/bicycle_world/scenarios/t_shirt/main.py`, das die v2-Order-
Agents startet.

### 5.3 Was main_v2.py enthält

`main_v2.py` ist der Einstiegspunkt für die v2-Ausführung mit dem
t_shirt-Szenario:

1. **State Model laden**: Deserialisierung des t_shirt-State-Models
   (existierender Mechanismus, same as v1 `main.py`).
2. **v2-Agent-Organisation initialisieren**: Die v2-Agent-Organisation
   (`AgentOrganization` aus `services/`) wird aufgebaut.
3. **Order Agents erstellen**: Für jeden Order im State Model wird ein
   Order Agent instanziiert. Der OA führt `setup()` aus (DA3:
   WorkOrder-Generierung, SubOrderAgent-Erstellung).
4. **Resource Agents erstellen**: Für jede Ressource im State Model wird
   ein Resource Agent instanziiert.
5. **Order Pool Agent erstellen**: Der OPA (E-006) wird instanziiert.
6. **Simulation starten**: Der Tick-basierte Simulationsloop startet
   (Push-Planung, A3).

### 5.4 Warum t_shirt

Das t_shirt-Szenario ist das **kleinere** Szenario. bicycle_world ist der
grössere Nachfolger. Für die erste v2-Iteration ist t_shirt ausreichend,
um den vollen Order → Planung → Ausführung → Completion-Zyklus zu
verifizieren (T1 — End-to-end-Szenario-Test).

### 5.5 Warum main_v2.py alongside

`main_v2.py` wird **neben** `main.py` erstellt, nicht als Ersatz. Das
erlaubt:
- v1 und v2 parallel zu betreiben (v1 ist frozen, v2 ist additive).
- Den v1-Pfad als Referenz zu behalten.
- Einen schrittweisen Übergang: zuerst v2 mit t_shirt validieren, dann
  bicycle_world hinzufügen.

### 5.6 Was NICHT in main_v2.py ist

- Kein deklaratives Szenario-Format (DA1, DEFERRABLE) — `main_v2.py`
  verwendet den existierenden hardcoded Init, startet aber die v2-Agent-
  Klassen.
- Keine Excel-basierte Init-Ersetzung — die hardcoded Init bleibt für
  v2, DA1 (YAML/JSON-Schema) ist eine spätere Iteration.

---

## 6. Entscheidungen

### A3 — Pull / Upstream-Planung

**Entscheidung:** Aufgeschoben — Push-only für die erste v2-Iteration.
Pull/Upstream-Planung (Ressourcen fordern Arbeit an) ist eine spätere
Iteration. Die v2-Architektur erlaubt Pull als additive Erweiterung ohne
Änderung der Push-Pfade.

**Quelle:** `open-decisions.md` A3 (L61-62).

### A1 — SubOrderAgent scope

**Entscheidung:** SubOrderAgent ist in scope für v2. Repräsentiert eine
WorkOrder innerhalb eines Orders, nimmt an Verhandlungen teil. Der OA
erstellt pro WorkOrder einen SubOrderAgent; der SubOrderAgent übernimmt
die Verhandlungsverantwortung für seine WorkOrder.

**Quelle:** `open-decisions.md` A1 (L32-33).

### DA3 — WorkOrder-Generierung

**Entscheidung:** Der Order Agent erstellt WorkOrders. Beim DT-Laden
generiert der OA WorkOrders aus der Sales-Order-Konfiguration via
ConfigurationProvider. Die Generierungslogik ist stateless (reine
Ableitung) und lebt in `utils/`.

**Quelle:** `open-decisions.md` DA3 (L394-395).

### DA2 — Hardcoded-Szenario-Init

**Entscheidung:** t_shirt-Szenario als v2-Init-Quelle. `main_v2.py`
neben `projects/bicycle_world/scenarios/t_shirt/main.py`, das die v2-
Order-Agents startet. Dies ist der erste Schritt — das Starten der Order
Agents via Szenario-Init.

**Quelle:** `open-decisions.md` DA2 (L382-385).

---

## 7. Offene Fragen

- **A1 — SubOrderAgent-Lebensdauer**: Wird der SubOrderAgent nach Abschluss
  seiner WorkOrder zerstört, oder bleibt er aktiv für Re-Planungen?
  Entscheidung in der Implementierung.
- **DA3 — WorkOrder-Mapping-Logik**: Wie genau wird der Feature Pool auf
  VAPs abgebildet? Die Logik lebt in `utils/` (stateless), aber die
  konkrete Abbildungsvorschrift entsteht in der Implementierung und kann
  von der `ConfigurationProvider`-Konfiguration abhängen.
- **DA2 — bicycle_world-Zeitplan**: Wann wird bicycle_world als zweites
  Szenario hinzugefügt? Nach erfolgreicher t_shirt-Validierung (T1).
  Keine feste Roadmap — abhängig von der Stabilität der ersten Iteration.

---

## 8. Referenzen

- `ofact/twin/agent_control_v2/docs/open-decisions.md` — A3 (L51-62),
  A1 (L22-33), DA3 (L387-395), DA2 (L376-385).
- `ofact/twin/agent_control_v2/docs/order-agent-v2-concept.md` — OA v2
  Konzept (OA = ein Order, besitzt OrderRecord in OrderProgress, treibt
  plan→request→execute→result-Lifecycle).
- `ofact/twin/agent_control_v2/docs/agent-context-extensions-design.md` —
  D5 Erweiterungsbereich 3 (SubOrderAgent progress).
- `ofact/twin/agent_control_v2/AGENTS.md` — Layer-Split, "eine Dataclass
  pro Agent", stateless sequencing → free functions in `utils/`.
- `projects/bicycle_world/scenarios/t_shirt/main.py` — existierender
  v1-Einstiegspunkt (hardcoded Szenario-Init).
- `docs/architecture/05-building-blocks.md` — SubOrderAgent im Level-2-
  Diagramm.
- `docs/architecture/06-runtime-view.md` — Push-Planung,
  Verhandlungsablauf.
- `docs/architecture/11-risks-technical-debt.md` — "hardcoded scenario
  init (Excel)" als medium debt.
