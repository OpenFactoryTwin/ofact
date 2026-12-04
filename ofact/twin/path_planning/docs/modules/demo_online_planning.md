# Modul `demo_online_planning`

## Modul-Funktionen

| Funktion | Beschreibung |
|---|---|
| `build_routing_service_from_scenario()` | Builds a RoutingService instance from an existing scenario definition.

This function uses ScenarioS1 as an example. The same pattern can be applied
to ScenarioS2 or ScenarioS3 without changing the RoutingService itself.

:return: Tuple of (RoutingService instance, list of initial TransportOrder objects). |
| `demo_online_planning()` | Runs a minimal "online planning" demonstration.

The demo:
  - Initializes a RoutingService from ScenarioS1.
  - Sorts all orders by available_from.
  - For each order:
      * aligns the order.start_time with the current routing time,
      * estimates ETA using a dry-run,
      * commits the order using the routing core if feasible,
      * advances the internal time to the order's finish time.

This approximates how a digital twin could interact with the routing core:
  - new orders arriving step by step,
  - ETA queries before final commitment,
  - time progressing according to executed routes. |
