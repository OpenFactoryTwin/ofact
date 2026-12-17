<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Station queues

Who may drive, wait and enter at a station when route planning is on. The rules are decided in
[ADR 0063](../../architecture/adr/0063-station-queues-in-route-planning.md) and T-0355; this page is the short overview.
R1–R16 refer to the list at the end.

## Life cycle of a counted resource

Figure 1 shows the life cycle of a counted resource at a station.

```mermaid
flowchart LR
    P["Process planned<br/><small>order agent</small>"]
    W["Waits at its origin<br/><small>not called off yet</small>"]
    D["Drives to the station<br/><small>route reserved (R14, R15)</small>"]
    H["Holds a waiting slot<br/><small>moves up / aside (R13, R14)</small>"]
    I["Inside the station<br/><small>works (capacity R2)</small>"]
    F{"Process finished:<br/>do others wait?"}
    S["Stays in the station<br/><small>idle</small>"]
    Q["Queues again<br/><small>slot of the same station</small>"]
    K["Parked<br/><small>parking cell aside</small>"]
    N["Drives to the next station<br/><small>same flow</small>"]

    P -- "at most 1 planned, not started (R3)" --> W
    W -- "called off: Process among the next N (R4)" --> D
    D -- "free reachable slot, front row first (R5, R6)" --> H
    D -. "no free slot: transport does not start (R6)" .-> W
    H -- "own Process starts (R7)" --> I
    I --> F
    F -- "no (R8)" --> S
    F -- "yes, next Process here and called off (R10)" --> Q
    F -- "yes, next Process elsewhere (R9) or here but not called off (R10)" --> K
    S -- "displaced when another enters (R7)" --> Q
    Q -- "its turn: enters (R7)" --> I
    K -- "returns: next Process here and called off (R11)" --> H
    Q -- "makes way for a called-off one (R11)" --> K
    S -- "next transport called off (R4): the normal case" --> N
    K -- "its transport is called off (R4)" --> N
```

<p class="ofact-caption">Figure 1: Life cycle of a counted resource at a station.</p>

Each arrow is a condition the simulation waits for by event (R12): station left, slot freed, call-off. Normal case:
straight from the station to the next one. A resource parks only if others wait at the station. Dotted: the case in
which a transport stays at its origin.

## The waiting area in front of a station

Figure 2 shows the waiting area with its front row, back row and parking.

```mermaid
flowchart RL
    subgraph station["Station: capacity station_capacity (R2)"]
        ST[" "]
    end
    subgraph front["Front row = entry cells"]
        F1["slot"]
        F2["slot"]
    end
    subgraph back["Back row (queue_depth = 2, R5)"]
        B1["slot"]
        B2["slot"]
    end
    PK["Parking cells<br/><small>off all entries, exits and waiting areas (R9)</small>"]
    A(["arrival"]) -- "front row first (R6)" --> F1
    B1 -- "moves up when the slot in front is freed (R13)" --> F1
    F1 -- "enters (R7)" --> ST
    B2 -- "enters from the back row: +1 tick per row (R7)" --> ST
```

<p class="ofact-caption">Figure 2: Waiting area in front of a station: front row, back row and parking.</p>

In the bicycle model every workstation has 2 × 6 waiting slots. N in the call-off (R4) is the number of these slots.

Decided (R6, 2026-12-16): front row first. With "rearmost first" from the specification, held back slots enclosed
free front slots and the bicycle run deadlocked. Now the back row stays reachable from outside, and waiting resources
move up (R13).

## Deriving the waiting area

Input: body of the station (rectangle), entry edge (on the rim, checked at deserialization), grid with obstacles,
`queue_depth`.

1. Direction: outward from the entry edge, away from the centre of the station.
2. Band: the cells along the entry edge (edge length) × `queue_depth` cells outward.
3. Removed are cells that
    - are obstacles or outside the plant,
    - lie directly in front of another entry or exit (a waiting area must not block another door),
    - belong to two waiting areas (the cell goes to the nearer entry).
4. Order of the slots: the row at the edge is the front, further out is further back; within a row, nearer to the
   middle of the edge comes first.
5. Only the outermost station gets a waiting area; resources inside it use the area of that station.
6. A station with no usable slot gets a warning and has no waiting area (transports wait at their origin).

Example "frame and handlebar" in the bicycle model: body x 40–50, y 20–30, entry edge x = 40, y 22–28,
`queue_depth` 2 → 12 slots (F front row, B back row).

```
        x=38  x=39 | x=40 (entry edge)
 y=27    B6    F6  |
 y=26    B5    F5  |
 y=25    B4    F4  |   station
 y=24    B3    F3  |   frame and handlebar
 y=23    B2    F2  |
 y=22    B1    F1  |
        back  front
```

Arrivals take the front row first; when a front slot is freed, the resource behind it moves up (R6, R13).

## Who is counted: check on the bicycle model

The counted rule (R1) applied to `base_wo_material_supply`: the Processes with an active moving resource at a
workstation are no transports and have origin = destination = the workstation, with the active moving resource among
the exclusive resources (e.g. `frame and handlebar -> frame and handlebar`, resources `frame and handlebar`,
`Main Part AGV 1`).

Table 1 shows which workstations count for the capacity.

| Workstation | counts for the capacity |
|-------------|-------------------------|
| frame and handlebar, wheel, painting, gear shift and brakes, lightning and pedal and saddle | Main Part AGV |

<p class="ofact-caption">Table 1: Workstations and the resources counted for their capacity.</p>

"Individual Part AGV" (suppliers) has no Process of its own at any workstation and is not counted. At the warehouse,
loading (`Warehouse -> Main Part AGV`) and unloading (`Main Part AGV -> Warehouse`) have different origin and
destination, so they do not count either.

## The rules

1. **Counted** is an active moving resource at a station if it has a Process there with origin = destination (no
   transport). Suppliers are not counted.
2. **Capacity:** at most `station_capacity` (default 1) counted resources inside the station at the same time.
3. **Planning:** per Order at most one Process planned but not started (`parallelism`, default 1); the next starts at
   the earliest at the end of the running ones.
4. **Call-off:** the transport starts only when its Process at the station is among the next N waiting Processes of
   the planned order.
5. **Waiting area:** `queue_depth` rows in front of the entry edge.
6. **Arrival:** on a free reachable slot, front row first, held until the resource drives on; no free slot → the
   transport waits at its origin.
7. **Entering** only when its own Process starts, from any slot (also the back row); an idle resource inside then
   swaps places with it.
8. **Nobody waits:** the resource stays in the station.
9. **Others wait, next Process elsewhere:** park; drive on from there directly.
10. **Others wait, next Process here:** called off → queue again, otherwise park.
11. **Returning** only if the next Process is here and called off; without a free slot a resource that is no longer
    called off makes way and parks.
12. **Event-based waiting:** station left, slot freed, call-off; start, finish or removal of a Process triggers a
    call-off.
13. **Moving up:** when a slot is freed, the resource behind it in the same lane moves up one cell.
14. **Evasive moves:** the moving resource goes first. If held cells block its only path, up to
    `MAX_EVASIVE_MOVES` (2) waiting resources move aside to a free cell nearby (at most `EVASION_RADIUS`, 6 cells),
    keep their place in the queue and pay the distance back on entering. Otherwise the transport retries later.
15. **Search limit:** a route search stops after `MAX_SEARCH_EXPANSIONS` (50,000) states; the abort is noted in the
    planner's warnings and the transport retries later.
16. **Order changes:** a resource whose Process was cancelled or failed keeps its slot until it drives on; when it
    drives on, it leaves the slot or the station it is at, even if its next transport starts elsewhere (no orphaned
    capacity).
