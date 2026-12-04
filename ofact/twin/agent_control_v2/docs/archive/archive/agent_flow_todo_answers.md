<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# agent_flow.md — Antworten auf die offenen TODO-Fragen (Arbeitsdatei)

> **Arbeitsdatei** — temporär für die gemeinsame Durchsicht der TODO-Fragen im
> kanonischen `agent_flow.md`. Kein Teil der Dokumentstruktur; wird nach
> Abschluss wieder entfernt. Diese Datei ist bewusst auf Deutsch (zum
> Kommentieren); Texte, die später ins Doc wandern, sind auf Englisch.
> Zeilennummern = Stand der TODOs im kanonischen `agent_flow.md`.
> Bitte direkt unter **Kommentar / Entscheidung:** eintragen.
>
> **Stand (3. Runde, 2026-10-14):** Eingetragen ins kanonische `agent_flow.md`:
> 277, 288, 302, 317, 334, 343 (Status quo + Zielkonzept als Open Point), 344
> (Option A + Disturbance-Fallback), 355, 377a, 377b (mit B2-Verweis), 417a,
> 417b, 432 (+ Parameter-7-Harmonisierung), 455 — dazu die Lesart zur
> `(Sub-)OrderAgent`-Bubble, der Abschnitt „Logical flow (four phases)", die
> gesammelten Open Points und die Stroke-Kodierung als zweiter Farbkanal
> (reversibel; „Administration Staff" = Kommunikation). **Neu:** Abschnitt
> „The agents and their interfaces" — pro Agent ein Teildiagramm (Extraktion
> aus dem Gesamtdiagramm, Partner als farbcodierte Ports) + Interface-Tabelle
> je Verhandlungsschleife. **Noch offen:** 391, Diagramm-Vorschläge 1, 3, 4
> (Nr. 2/5 hast du selbst über die Kante `A4 -->|persistent: IDLE, no
> reset| A1a` gelöst). Danach: deine Freigabe → Discoverability-Copy
> synchronisieren + diese Datei entfernen.

---

## 🟣 Order Pool Agent

## Zl. 277 — Rolle des OrderPoolAgent (Kurzbeschreibung)

**Empfehlung:** 3-sätziges Intro vor den O-Zuständen.

**Einzutragender Text (EN, v1):**

> The `OrderPoolAgent` (OPA) regulates which `Order`s are released into the shop
> floor and when — WIP-regulating release. It owns the order pool, maintains the
> priority sequence and checks the two release gates (global WIP cap,
> order-specific due-date horizon). As L1 initiator it negotiates each release
> with the persistent `OrderAgent` — input follows output: a completion frees
> capacity for the next release.

**Alternativen:** Einzeiler; oder kein Fließtext, nur Verweis auf
`order_pool_release.md` / ADR 0011.

Kommentar / Entscheidung: passt - kleine Ergänzung: er ist rein formal ein Resource Agent, da er ...

**→ Antwort (2. Runde):** Dein Satz bricht bei „da er …" ab. Dein OPA-Slogan im
High-Level-Diagramm („Which order should I schedule in factory F at time T?")
beantwortet die Ergänzung bereits: **der OPA schedult Orders in der Factory
wie ein `ResourceAgent` Tasks auf seiner Resource** — formal ist er der
ResourceAgent der Factory; der Order-Pool ist sein Puffer, das WIP-Limit
seine Kapazitätsgrenze. **Bitte kurz bestätigen**, dann übernehme ich den
Satz so. (Hinweis: Das Glossar führt „order pool" nicht als Term; im Doc
verwenden wir den Begriff nur so, wie ihn `order_pool_release.md` verwendet.)

ToDo: gerne so einfügen

**Einzutragender Text (EN, v2 — v1 plus ein Satz, nur wenn Ergänzung bestätigt):**

> … capacity for the next release. Formally the OPA is the `ResourceAgent` of
> the whole factory — its guiding question "Which order should I schedule in
> factory F at time T?" mirrors the resource agent's question one level up:
> the order pool is its buffer, the WIP cap its capacity limit.

---

## Zl. 288 — Was sind Trigger?

**Empfehlung:** Ereignisliste als Aufzählung unter dem `O_WAIT`-Absatz.

**Einzutragender Text (EN, v1, inkl. deiner Inline-Ergänzung):**

> Triggers are the event sources that start a release impulse, configured via
> `TriggerConfig`. Four event-driven sources exist (Lödding 16.3): order created
> (a new candidate enters the pool) - is done with order creation date (find the right word) (could be in the order pool from begging), due date reached (now ≥ planned start −
> `advance_horizon`), WIP drop on completion (output occurred → capacity for new
> input — the critical event; without it the release is not WIP-regulating) and
> parameter change (`wip_cap` or `advance_horizon` modified). A periodic tick
> stays configurable as fallback / reference behaviour.

**Alternativen:** Nur Verweis auf den `TriggerConfig`-Abschnitt in
`order_pool_release.md`, ohne Aufzählung.

Kommentar / Entscheidung: gerne ergänzung vervollständigen/ schön schreiben

**→ Antwort (2. Runde):** Das gesuchte Wort ist **order entry** (Auftragseingang),
Feldname im Model: `created_tick` (`order.md`, `OrderRecord`). Deine Klammer
„could be in the order pool from beginning" ist der wichtige Punkt: Eintrag in
den Pool ≠ Freigabefähigkeit — über die entscheiden die Gates, nicht der
Trigger. Genau so steht es jetzt im v2-Text.

**Einzutragender Text (EN, v2):**

> Triggers are the event sources that start a release impulse, configured via
> `TriggerConfig`. Four event-driven sources exist (Lödding 16.3): **order
> entry** — a new candidate enters the pool on its `created_tick`
> (`OrderRecord`); it may sit in the pool long before it becomes releasable:
> entry only lists the candidate — the gates decide releasability. **Due date
> horizon reached** (`now ≥ planned start − advance_horizon`), **WIP drop on
> completion** — the released `OrderAgent` reports the completion of its `Order`
> back to the OPA; output occurred → capacity for new input (the critical
> event; without it the release would not be WIP-regulating), and **parameter
> change** (`wip_cap` or `advance_horizon` modified). A periodic tick stays
> configurable as fallback / reference behaviour.

---

## Zl. 302 — Bis wann wird in `O_NEXT` iteriert?

**Empfehlung:** Antwort mit den drei Abbruchkriterien.

**Einzutragender Text (EN, v1):**

> The iteration ends when one of three conditions hits, whichever comes first:
> the prioritised sequence is exhausted (the cursor returns nothing → back to
> `WAIT`), the global WIP cap is reached (no other candidate can pass either →
> the cycle aborts immediately), or the release quota is exhausted
> (`max_releases_per_cycle` / `max_simultaneously_released`). An order-specific
> due-date veto skips only the candidate — the iteration continues.

**Alternativen:** Gekürzter Ein-Satz („ends when the sequence is exhausted, the
WIP cap is hit or the release quota is exhausted").

Kommentar / Entscheidung: Auftragsagent sollte sich bei Auftragsabschluss zurückmelden (gerne entsprechend ergänzen)

**→ Antwort (2. Runde):** Ergänzt — die Rückmeldung des OAs *ist* der
WIP-drop-Trigger: Sie gibt einen WIP-Slot frei und startet den nächsten
Release-Impuls (input follows output). Implemented als `INFORM` vom OA an den
OPA nach A4.

**Einzutragender Text (EN, v2):**

> The iteration ends when one of three conditions hits, whichever comes first:
> the prioritised sequence is exhausted (the cursor returns nothing → back to
> `WAIT`), the global WIP cap is reached (no other candidate can pass either →
> the cycle aborts immediately), or the release quota is exhausted
> (`max_releases_per_cycle` / `max_simultaneously_released`). An order-specific
> due-date veto skips only the candidate — the iteration continues. The
> released `OrderAgent` itself reports the completion of its `Order` back to
> the OPA (`INFORM`) — that completion report is the WIP-drop trigger: it frees
> a WIP slot and starts the next release impulse (input follows output).

---

## Zl. 317 — Was, wenn der OrderAgent nicht persistent ist?

**Empfehlung:** Design-Antwort als Antworthinweis im `O_DISPATCH`-Absatz.

**Einzutragender Text (EN, v1):**

> Nothing — by design the OPA creates exactly one persistent `OrderAgent` per
> `Order` on demand at first release (ADR 0011, `order_agent_factory.py`);
> non-persistence is not a supported state. If an OA were lost, all its
> in-memory progress (L3/L2 branches, `OrderProgress`) would be lost — recovery
> only via a fresh setup of the order. A presence check / re-create failover is
> not part of the concept (would be a new open question).

**Alternativen:** (a) nur Design-Entscheidung, ohne Open-Point-Hinweis;
(b) Failover als Verhalten beschreiben — wäre eine neue, unbelegte Regel
(davon rate ich ab).

Kommentar / Entscheidung: passt für mich - Agenten sollten aber wieder abgebaut werden, sofern sich der WIP absehbar längerfristig verändert

**→ Antwort (2. Runde):** Verstanden: persistent = für die Laufzeit der Order,
nicht „für immer". Skizze für den **Agent-Lifecycle** (neuer offener Punkt):

- **Wer:** OPA — es hält ohnehin den WIP-Zustand (`WipState`) und die
  Order-Übersicht.
- **Wann:** WIP-Niveau liegt für eine konfigurierbare Dauer unter dem
  Zielbereich → zutiefst fertige, idlende OAs (A4 DONE/FAILED) werden
  abgebaut, z. B. oldest-idle-first. Niemals während einer laufenden Order.
- **Wie:** Pendant zur `order_agent_factory.py` (dispose/shutdown über die
  Agent-Plattform); in Config als eigener Abschnitt (Erweiterung des
  frozen `ReleaseConfig`-Schemas → neuer ADR, vgl. ADR 0010).
- **Radiergummi:** Countdown/Config-Werte offen; nur als Open Point im Doc,
  kein Code ohne ADR.

**Einzutragender Text (EN, v2):**

> Nothing — by design the OPA creates exactly one persistent `OrderAgent` per
> `Order` on demand at first release (ADR 0011, `order_agent_factory.py`);
> non-persistence is not a supported state mid-order. Persistence does not
> mean forever: after A4 the OA is idle, and idle OAs are decommissioned when
> the WIP level shrinks for the long term (agent lifecycle management —
> recorded as an open point). If an OA were lost mid-order, all its in-memory
> progress (L3/L2 branches, `OrderProgress`) would be lost — recovery only via
> a fresh setup of the order; a presence check / re-create failover is not
> part of the concept.

---

## 🔵 Order Agent

## Zl. 334 — Rolle des OrderAgents (Kurzbeschreibung)

**Empfehlung:** 3-sätziges Intro vor der L1-Unterüberschrift.

**Einzutragender Text (EN, v1, inkl. deiner Inline-Ergänzung):**

> The `OrderAgent` (OA) represents exactly one customer `Order` for its whole
> lifetime — persistent, never reset (reset after the product/part completion/ delivery). It bids for release as L1 participant,
> drives its `ValueAddedProcess`es to execution as L3 initiator (PeCFP
> negotiation with the `ResourceAgent`s) and answers `EntitySupply` requests as
> L2 participant. Three concurrent CNET loops in one agent — there is
> deliberately no `SubOrderAgent`; recursion runs in-memory via `branch_id`.

**Alternativen:** Einzeiler; oder nur Verweis auf `order.md` §1.

Kommentar / Entscheidung:

**→ Antwort (2. Runde):** Deine Inline-Ergänzung „(reset after the
product/part completion/delivery)" steht im Konflikt zum „never reset" des v1.
Auflösung wie bei 317: **never reset während der Order läuft** — Reset/Abbau
kommt erst nach Lieferung in Frage (A4 DONE). Danach ist der OA mit seiner
Order fertig; er bleibt idle, bis der Agent-Lifecycle ihn abbaut (offener
Punkt). Achtung: Damit kollidiert das Diagramm-Label `A4 --> A1a`
„awaits next CFP" — der OA wartet nach Lieferung nicht mehr auf einen CFP
(ein neuer Auftrag bekommt via Factory einen eigenen OA). Siehe
**Diagramm-Vorschlag 5**.

**Einzutragender Text (EN, v2):**

> The `OrderAgent` (OA) represents exactly one customer `Order` — persistent
> and never reset while the order runs. A reset or teardown comes into question
> only after delivery: once the terminal `Deliver Product` VAP is executed and
> A4 returns `OrderOutcome(DONE)`, the OA is finished with its `Order` and
> stays idle until agent lifecycle management decommissions it (open point,
> see the `O_DISPATCH` note). It bids for release as L1 participant, drives
> its `ValueAddedProcess`es to execution as L3 initiator (PeCFP negotiation
> with the `ResourceAgent`s) and answers `EntitySupply` requests as L2
> participant. Three concurrent CNET loops in one agent — there is deliberately
> no `SubOrderAgent`; recursion runs in-memory via `branch_id`.

**→ Antwort (3. Runde):** ✅ Eingetragen — mit der verifizierten Korrektur:
„Deliver Product" ist kein named step (`order.md` §3.1), daher formuliert als
„once the order is completed and delivered … A4 records `OrderOutcome(DONE)`";
die Fehler-Enums sind auf DONE/FAILED harmonisiert (auch A4 im Walkthrough).

---

## Zl. 343 — Was umfasst die Order?

**Empfehlung:** Absatz unter `A1a` mit den Bausteinen.

**Einzutragender Text (EN, v1):**

> The `Order` carries the customer configuration as features
> (`Order.feature_pool`, fixed before the OA bids) and its `WorkOrder` — the
> `ValueAddedProcess`es are already mapped upstream via
> `WorkOrder.convert_features_to_value_added_processes_requested` (sales area);
> the OA does not create the `WorkOrder`. Destination location information is
> not a separate field on the `Order`: it lives per VAP on the PeCFP
> (`destination_id` → `Resource Assignment Transition` / `Storage`, see
> `resource.md` §9.3).

**Alternativen:** — (Quelle: `order.md` §3.1, Zl. 161–164.)

Kommentar / Entscheidung: Sollte es nicht vielmehr eine Part/Produktanfrage sein basierend auf dem Slogan
> An order agent asks: _“How can I get part P to location L by time T?”_  
> A resource agent asks: _“Which task should I schedule on resource R at time T?”_

Was müsste verändert werden, damit diese Fragen konzeptionell so richtig sind?
Gerne diskutieren und Vorschlag liefern


Was ich mir wünschen würde:
OPA fragt Produkt/Part (kann auch eine Liste von Parts sein) an (mit Lieferzeit - due date) und feature set zur Spezifikation
OA erzeugt daraus eine WorkOrder und handelt die ab - macht Logik konsequent

**→ Antwort (3. Runde):** ✅ Eingetragen — Status quo als Absatz „What the
`Order` contains" unter `A1a`; dein Zielkonzept (übersetzt) als „Target
concept (open point)" direkt danach und zusätzlich als „Order intake as (P, L,
T) target" in den Open Points (collected).

---

## Zl. 344 — Orders, die schon einen Plan haben (config)?

**Empfehlung:** Ehrlich als nicht modelliert kennzeichnen + offener Punkt.

**Einzutragender Text (EN, v1):**

> Not modelled: the OA always derives the work plan itself — once at A2b in
> `plan-then-push`, per VAP in `stepwise-control` (OA parameter 2). An
> "adopt external plan" option (an `Order` arriving pre-planned) would be a new
> configuration parameter — recorded as an open point; it needs an ADR before it
> becomes part of the concept.

**Alternativen:** (a) Parameter inline skizzieren (Semantik + Default=off, als
Vorschlag markiert); (b) Punkt ganz weglassen.

Kommentar / Entscheidung: kannst du hier einen Vorschlag machen, was sich ändern müsste (ggf. Alternativen), dass dies möglich wird?

**→ Antwort (2. Runde) — Skizze „adopt external plan" (Konfiguration, Default off):**

1. **Intake-Träger für den Plan** (Voraussetzung, StateModel-Erweiterung):
   - **Option A:** `Order`/`WorkOrder` erhält einen optionalen Verweis auf
     einen vorab geplanten Ablauf (Flat-Plan aus Sales-Bereich oder
     `planning_services`) — transportierbar durch die Scenario-Generierung.
   - **Option B:** Der Plan hängt bereits instanziiert im `StateModel`
     (`ProcessExecution`s, state `planned`, verknüpft mit den VAPs) — A2b
     lädt nur noch. Spart das Transportformat, koppelt Intake aber an
     Ausführung.
2. **Neuer Parameterwert:** OA-Parameter 2 (L3 control granularity) bekommt
   den dritten Modus `adopt-plan` (Default off). A2b (`BuildOrderProgress`)
   liest den Plan, statt ihn zu derivieren.
3. **Validieren statt derivieren (A2a/B2):** Der OA prüft den übernommenen
   Plan (benannte Ressourcen existieren, Routen gültig, Deadline erreichbar) —
   Wiederverwendung der Dry-run-Maschinerie auf gegebenem Plan.
   Unzulässig → A1c refuse bzw. A4 FAILED.
4. **Verhandlung bleibt:** Slots bucht weiterhin der RA (lokaler
   Schedule) → der PeCFP-Loop läuft unverändert, aber B2 sucht keine
   Alternativen (first-fit, gediktete Branches — Mode 1). `adopt-plan` ersetzt
   also nur die Plan-Derivation; alles ab B5 ist wie `plan-then-push`.
5. **Störverhalten definieren:** RA bestätigt einen gediktierten Branch nicht →
   (i) fallback auf Selbstderivation (Rest des Plans `plan-then-push`) oder
   (ii) sofort A4 FAILED (budget 0). Als Sub-Parameter von 2 festlegen.
6. **ADR + Tests** vor Implementierung (Guardrail: Konfig/Public-API-Änderung
   → erst ADR).

Meine Empfehlung: Option A als Träger, (i) als Störverhalten.
ToDo: gerne so umsetzen im Konzept

**→ Antwort (3. Runde):** ✅ Eingetragen — als „Orders that already have a
plan" unter `A1a`: Option A (Plan-Verweis auf `Order`/`WorkOrder`) als
Intake-Träger + Disturbance-Fallback auf die eigene Derivation; als Open Point
(ADR-gated) markiert.

**Einzutragender Text (EN, v2):**

> Not modelled: the OA always derives the work plan itself — once at A2b in
> `plan-then-push`, per VAP in `stepwise-control` (OA parameter 2). Making an
> "adopt external plan" mode possible would require: an intake carrier for a
> pre-planned order plan (`Order`/`WorkOrder` extension or pre-instantiated
> `ProcessExecution`s, ADR), a third value for OA parameter 2 (default off)
> that makes A2b adopt the provided plan instead of deriving it, a validation
> of that plan with the dry-run machinery (reject if infeasible), and a
> defined disturbance behaviour when an RA does not confirm a dictated branch
> (fall back to own derivation or A4 FAILED). Recorded as an open point.

---

## Zl. 355 — Config: „OrderAgent akzeptiert immer" (performanter)

**Empfehlung:** Als benannte Variante von OA-Parameter 1 aufnehmen.

**Einzutragender Text (EN):**

> A named variant of OA parameter 1 (L1 bidding policy): "always bid" skips the
> rough-cut dry run in A2a — faster, but the feasibility protection is lost (the
> OA bids even for orders the dry run would have refused). The WIP gates are
> unaffected — release regulation stays on the OPA side.

**Alternativen:** Nicht aufnehmen (Performance vs. Simulierfähigkeit ist ein
Trade-off, den du entscheiden solltest).

Kommentar / Entscheidung: passt

**→ Antwort (2. Runde):** ✅ Erledigt — Text wird 1:1 übernommen.
**→ Antwort (3. Runde):** ✅ Eingetragen — als Absatz nach `A2a` (dort ist die
L1 bidding policy verortet).

---

## Zl. 377a — Ist die Order in Sub-Orders teilbar?

**Empfehlung:** Bewusst nicht modelliert dokumentieren + offener Punkt.

**Einzutragender Text (EN, v1):**

> Deliberately not modelled: one `OrderAgent` owns exactly one `Order`; there
> is no `SubOrderAgent`. Parallelism inside an order arises from parallel
> `ValueAddedProcess`es in the VAP-DAG (OA parameter 3, parallelism degree).
> Splitting an `Order` into sub-orders would be a new concept (glossary + ADR) —
> recorded as an open point; no intermediate layer in the diagram.

**Alternativen:** Echte Order-Dekompositions-Schicht — bräuchte ein ADR; ich
rate ab (Overhead ohne aktuellen Use Case).

Kommentar / Entscheidung: Kannst du hier Alternativen aufzeigen, was sich verändern müsste, um doch möglich zu sein
Gerne als Konfiguration, die nicht als Standard dasteht

**→ Antwort (2. Runde) — drei Varianten, um Teilbarkeit zu ermöglichen:**

- **Variante A — Split beim Intake (statisch, empfohlen als Option):** Der OPA
  (oder das Sales-Intake) zerlegt eine `Order` mit großer Menge /
  Kombikonfiguration per Config-Flag (z. B. `allow_order_splitting`, Default
  off) in mehrere **echte `Order`s**: je eigene Features, eigene Deadline
  (abgeleitet aus gemeinsamer Spätestermin) + Eltern-Verweis
  (`Order.parent_id`) für Tracking/Cancellation. Jede Sub-Order bekommt via
  der existierenden Factory einen **vollen OA** — kein `SubOrderAgent`, kein
  L2/L3-Change. **Was sich ändert:** Glossar (Term „sub-order"),
  StateModel (parent-Verweis), Intake-Logik, Release-Regel (Gruppe zusammen
  freigeben oder separat — Config), WIP-Zählung (pro Haupt-Order vs. pro
  Sub-Order — Config) + ADR + Tests.
- **Variante B — Parallele Stränge statt Split (heute schon möglich, ohne
  Modelerweiterung):** „Sub-Aufträge parallel" im Sinne mehrerer Produkte
  innerhalb **einer** Order = parallele VAP-Stränge im L3-DAG (OA-Parameter 3,
  Parallelausführungsgrad; BranchComposer). Grenze: keine unabhängig
  freigebbaren/trackbaren/kündbaren Sub-Orders — Identität bleibt die eine
  Order.
- **Variante C — Echter `SubOrderAgent` (hierarchisches CNET):** OA spawnt
  pro Sub-Order einen eigenen Agenten; L3 wird agentenübergreifend rekursiv.
  Kosten: neuer Agententyp, Factory-Erweiterung, branch-Buchhaltung über
  Agentgrenzen, WIP-Zählung, ADR — lohnt nur, wenn Sub-Orders eigenständig
  verhandelbare Entitäten sein müssen (z. B. Teilauslieferungen). Meine
  Empfehlung: heute nicht.

**Empfehlung:** Variante B ins Doc (ist bereits möglich); Variante A als
Sketch + Open Point (nicht-Standard-Konfiguration); Variante C nur bei
echtem Use Case.

**Einzutragender Text (EN, v2):**

> Deliberately not modelled as a separate layer: one `OrderAgent` owns exactly
> one `Order`; there is no `SubOrderAgent`. Parallel execution inside an order
> is already possible without splitting — via parallel `ValueAddedProcess`es
> in the VAP-DAG (OA parameter 3, parallelism degree). Making real sub-orders
> possible would require (optional configuration, non-default): a static split
> at intake into several full `Order`s with a parent reference — each with its
> own OA via the existing factory — plus release and WIP-counting rules for
> the group; a hierarchical `SubOrderAgent` would be a new agent type
> (glossary + ADR). Recorded as an open point.

**→ Antwort (3. Runde):** ✅ Eingetragen — Absatz nach `A4` (Variante B
hinein, Variante A als Open-Point-Sketch; Variante C nicht verfolgt).

---

## Zl. 377b — Hauptteil mit Entität „verheiratet" (Chassis auf AGV)?

**Empfehlung:** Klar als RA-seitig dokumentieren.

**Einzutragender Text (EN, v1):**

> Not an OA concern: transports are ordinary (transport) VAPs in the L3-DAG,
> planned through the same PeCFP loop with the TransportAgents. The physical
> binding — carrier and transport process chains (B3) — is formed on the RA
> side, in the Transport-Agent. The OA deliberately models no part-entity
> marriage; if such a concept becomes necessary, that is an open point.

**Alternativen:** — (Quelle: `order.md` Zl. 85, 168, 188.)

Kommentar / Entscheidung: ob das gebraucht ist oder nicht, sollte vom Auftragsagenten initial bestimmt werden
Es ist zu aufwendig, dies immer wieder vom Ressourcenagenten zu prüfen ...
Gerne initial vom Auftragsagenten organisieren, sofern gebraucht

**→ Antwort (2. Runde):** Verstanden — die Antwort dreht sich: Nicht jeder RA
probt bei jedem VAP neu, ob eine Bindung nötig ist; **der OA bestimmt den
Bedarf einmal initial** (bei der Bedarfsableitung) und organisiert ihn über
die PeCFP. Skizze:

- OA leitet in B2 aus der VAP-Folge + SenderTopologie ab, ob der Haupt-Teil
  über mehrere VAPs hinweg an eine Träger-Entität gebunden bleiben muss
  (z. B. Chassis bleibt auf AGV).
- Die PeCFP bekommt dafür ein abgeleitetes Constraint-Flag (Arbeitsname
  `keep_bound` / carrier-constraint), gesetzt einmal in B2–B5.
- Der Transport-Agent konsumiert das Flag beim B3-Kettenaufbau — physische
  Bindung bleibt RA-seitig, die **Entscheidung** liegt beim OA.
- Offen: konkreter Feldname + Semantik Grenzfälle (Bindung nur für Teilfolgen?)
  → Open Point; ADR, falls es Konzept wird.

**Einzutragender Text (EN, v2):**

> Whether a binding is needed (e.g. a chassis staying on an AGV across
> several VAPs) is determined once by the OA when the demand is derived — not
> probed per VAP by every `ResourceAgent`. Transports remain ordinary
> (transport) VAPs in the L3-DAG, planned through the same PeCFP loop; the OA
> marks the derived demand with a binding constraint on the PeCFP (working
> name `keep_bound`), and the Transport-Agent forms the carrier and transport
> process chains (B3) on the RA side according to that marking. The OA
> deliberately models no part-entity marriage; the concrete constraint field
> is an open point.

**→ Antwort (3. Runde):** ✅ Eingetragen — Absatz nach `A4`, mit (B2)-Verweis
für die initiale Bedarfsbestimmung und B3-Referenz auf `order.md`;
`keep_bound` als Open Point (Feldname + Grenzfälle).

---

## Zl. 391 — Warum brauche ich B2 (Demand derivation)?

**Empfehlung:** Paragraph direkt unter dem `B2`-Text.

**Einzutragender Text (EN):**

> B2 translates order language into resource language: from the chosen VAP it
> derives the concrete demand — which `ProcessExecution`s, at which
> `ResourceAgent`s, with which parts. That derived demand is the PeCFP content:
> without B2 there would be nothing to negotiate in B5. It is also what the RAs
> screen for capability in P1.

**Alternativen:** Gekürzter Ein-Satz im `B2`-Absatz.

Kommentar / Entscheidung:
Für mich gibt es

**→ Antwort (2. Runde):** ⚠️ Dein Kommentar bricht nach „Für mich gibt es" ab —
bitte den Satz vervollständigen, dann antworte ich darauf.

---

## Zl. 417a — Transporte zwischen VAPs, wie umfangreich abgebildet?

**Empfehlung:** Klarstellungs-Absatz am Ende des L3-Abschnitts (nach B9).

**Einzutragender Text (EN):**

> Transports between VAPs are own VAPs in the L3-DAG and run through the same
> PeCFP loop — TransportAgents are ResourceAgents. The process-chain formation
> (which transport steps, which route) is RA-side; B3 was moved to the
> Transport-Agent. The diagram therefore needs no separate transport lane —
> the L3 loop covers transport and production VAPs alike.

**Alternativen:** Zusätzlich Legenden-/Notiz-Anmerkung „transport VAPs" im
Diagramm.

Kommentar / Entscheidung:

**→ Antwort (2. Runde):** ⏳ Noch offen von dir.
**→ Antwort (3. Runde):** ✅ Eingetragen — Absatz nach `B9` (stillschweigendes
✅ gemäß Kurzfassung; die optionale Diagramm-Annotation bleibt Vorschlag 1–4
Vorbehalt).

---

## Zl. 417b — Push behaviour bei vorliegendem Plan / deterministischem System?

**Empfehlung:** Als Querschnitt bestehender Parameter dokumentieren.

**Einzutragender Text (EN):**

> Covered by existing parameters — a "deterministic system" is a cross-cut, not
> its own switch: `plan-then-push` (OA parameter 2: full work plan once at A2b,
> push, re-plan only on disturbance) + planning mode Mode 1, first-fit (OA
> parameter 8) + retry budget 0 (OA parameter 6) + one proposal per CFP (RA
> parameter 3). OA parameter 9 (planning trigger point) is inactive in
> `plan-then-push`.

**Alternativen:** — (Quelle: `order.md` §8.1, Zl. 447–456: Default ist sogar
„deterministic order, but retry on failure".)

Kommentar / Entscheidung:

**→ Antwort (2. Runde):** ⏳ Noch offen von dir.
**→ Antwort (3. Runde):** ✅ Eingetragen — Absatz nach `B9`, direkt nach dem
Transport-Absatz (Querschnitt bestehender Parameter).

---

## Zl. 432 — Was heißt S2 „Derive plan"? Wo ist die Rekursion?

**Empfehlung:** Bedeutung klären + Label „Derive plan" → „Derive supply plan".

**Einzutragender Text (EN):**

> "Derive plan" is short for deriving a supply plan: how the OA makes the
> requested Entity available in time — either it answers directly (derivable in
> the window → S3 proposes) or it plans the missing part as a child L3 branch
> in memory (`branch_id`). The "plan" is that child branch subtree — there is no
> separate transport/provision plan document and no `SubOrderAgent`. The
> recursion lives in the branch tree: a child L3 branch can itself receive new
> `EntitySupply` CFPs; it is bounded by the finite VAP-DAG plus the
> `max_recursion_depth` backstop (OA parameter 7).

**Kleine Nebenkorrektur:** Zl. 430 sagt „OA parameter 7 (`max_recursion_depth`)",
Zl. 435 „OA parameter 7 (L2 supply response policy)" — harmonisieren zu
„parameter 7 (L2 supply response policy, incl. `max_recursion_depth`)".

Kommentar / Entscheidung:

**→ Antwort (2. Runde):** ⏳ Noch offen von dir.
**→ Antwort (3. Runde):** ✅ Eingetragen — als erweiterter `S2`-Absatz
(supply plan, child branch subtree, Rekursion im Branch-Tree);
Parameter-7-Erwähnungen harmonisiert; das S2-Node-Label bleibt unverändert
(keine Umbenennung), die Edge-Labels `Parameter 7 (L2 supply)` bleiben stehen.

---

## 🟠 Resource Agent

## Zl. 455 — Werden Verfügbarkeiten in P2 nicht abgefragt? (parallel zu parts)

**Empfehlung:** Arbeitsteilung P2 / P4 / P6 klären.

**Einzutragender Text (EN):**

> No — deliberate separation of concerns: P2 resolves only the structure (which
> concrete `Resource`, which local schedule — `ResourceModelMatcher`); resource
> availability (a free slot) is searched in P6 (`BranchComposer`, slot search),
> parts availability in parallel in P4 (`StockProvider`). The availability
> queries run in parallel to parts — one step later.

**Alternativen:** — (Dein bestehender P6-Text nennt die Slot-Suche schon.)

Kommentar / Entscheidung:

**→ Antwort (2. Runde):** ⏳ Noch offen von dir.
**→ Antwort (3. Runde):** ✅ Eingetragen — als Sätze im `P2`-Absatz
(Trennung: P2 Struktur / P4 parts / P6 Slot-Suche, einen Schritt später).

---

## Meta — Wo sollen die „Open Points" landen? (Zl. 317, 343/344, 377a, 377b)

**Empfehlung (✅):** Gesammelt in einem kurzen neuen Unterabschnitt „Open
points" am Ende des Walkthroughs — weniger Rauschen an den Bubbles, die TODOs
bleiben aber als offene Fragen erhalten. Die Liste ist durch 317/343/344/377a/
377b auf 5–6 Punkte gewachsen.

**Alternative:** Inline als kursive Hinweise direkt an den jeweiligen Bubbles.

Kommentar / Entscheidung: **Beides** (2026-10-14) — inline als klar markierte
Open-Point-Hinweise an der jeweiligen Stelle **und** gesammelt als
„### Open points (collected)" nach ⚪ Shared infrastructure.

**→ Umsetzung (3. Runde):** ✅ beide Formate eingetragen (6 Punkte; Lifecycle,
(P, L, T)-Intake, adopt external plan, Sub-Orders via Split, `keep_bound`,
Completion-Report-Kanal).

---

## Zusätzlich noch offen — 5 Diagramm-Vorschläge

1. `O_INIT` currently leads straight to `O_NEXT` — Vorschlag: `O_INIT --> O_WAIT`,
   sodass der Fluss „initialise → wait (trigger) → …" liest.
2. Label der Kante `A4 --> A1a` umformulieren, z. B. „IDLE, awaits next CFP".
   **Hinweis aus 2. Runde:** Nach 317/334 wartet ein fertiggestellter OA nicht
   mehr auf einen CFP — bitte zusammen mit Vorschlag 5 entscheiden.
   **→ Erledigt (2026-10-14):** Du hast die Kante selbst editiert — jetzt
   `A4 -->|persistent: IDLE, no reset| A1a`. Damit ist Vorschlag 2 in deiner
   Variante umgesetzt und deckt auch Vorschlag 5 ab (IDLE bis zum Abbau per
   Agent-Lifecycle-Management, Open Point bleibt).
3. `S4 -.-> B1` und `S2 -.-> B2` als durchgezogene `-->` (Kontrollfluss statt
   lockere Kopplung) + kurze Legend-Notiz.
4. RA-L2-Knoten-IDs `RS1..RS4` → `R1..R4` umbenennen, um Verwechslung mit den
   OA-L2-Knoten `S1..S4` zu vermeiden.
5. **Neu aus 2. Runde:** Umgang nach A4 — `A4 --> A1a` mit „IDLE, awaits next
   CFP" kollidiert mit „ein OA = eine Order, nach Lieferung fertig".
   Optionen: (i) Label behalten, aber im Text erläutern („idle bis zum
   Abbau per Agent-Lifecycle, Open Point"); (ii) eigener Endknoten
   „FINISHED → decommission (open point)". Empfehlung: (i), solange der
   Lifecycle ein offener Punkt ist.
   **→ Erledigt (2026-10-14):** durch deine eigene Kanten-Editierung
   (siehe Vorschlag 2) gelöst.

Kommentar / Entscheidung:

---

## Farben — Stroke als zweiter Kanal (deine Freigabe, 2026-10-14)

- Umgesetzt (reversibel): Fills bleiben agent-codiert (purple OPA, blue OA,
  amber RA, yellow config, grey StateModel); der **Stroke** kodiert als
  zweiter Kanal die Concerns — die vier Phasen des Logical Flow + „Kommunikation
  / Administration (`Administration Staff`)".
- Deine Definition: „administration staff wäre für mir kommunikation
  (proposal eval, etc., aber auch CNET etc.)" → alle Nicht-Phasen-States
  zählen als Kommunikation/Administration (Stroke slate); die Legend erklärt
  es in einer zweiten Tabelle.
- Die Klassifikation (welcher State gehört zu welchem Concern) steht im Doc;
  nur die konkreten Farbwerte sind anpassbar. Sätze: `A2b`, `B1`, `B2`
  (Prozesskettenorganisation), `P2`, `P3` (Prozessorganisation), `P4`, `P6`
  (Verfügbarkeitsprüfung), `S2`, `S3` (Provisioning), alles übrige
  Kommunikation/Administration.

---

## Kurzfassung — was ich noch von dir brauche

1. **391:** B2-Kontext im Chat lesen — dann „Für mich gibt es …" ergänzen.
2. **Neuer Abschnitt „The agents and their interfaces":** ansehen — pro Agent
   ein Teildiagramm (aus dem Gesamtdiagramm extrahiert, Partner als Ports in
   der jeweiligen Agent-Farbe) + Interface-Tabelle je Loop. Passt das Format?
3. **Diagramm-Vorschläge 1, 3, 4:** entscheiden (Nr. 2/5 hast du selbst über
   die `A4`-Kante gelöst).
4. **Farben:** ansehen — Töne/Klassifikation reversibel anpassbar.
5. Danach: dein OK → Discoverability-Copy (`docs/concepts/agent_flow.md`)
   synchronisieren und diese Arbeitsdatei löschen.

---

**Nächste Schritte nach deinen Kommentaren:** Antworten als EN-Fließtext ins
kanonische `agent_flow.md` eintragen, TODOs entfernen, Open Points ergänzen,
danach die Discoverability-Copy (`docs/concepts/agent_flow.md`) synchronisieren
und die Struktur-Checks (subgraph/end-Pairing, quotierte Edge-Labels) laufen
lassen. Diese Arbeitsdatei danach (nach deinem OK) entfernen.
