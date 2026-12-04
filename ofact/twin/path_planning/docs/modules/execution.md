# Modul `execution`

Setup-Plan:
1. Load_zones(state_model):
    Abrufen von Zonen aus state_model.get_zones().
    Optional: Validierung auf Duplikate, Kapazitäten.
2. Load_transport_orders(state_model):
    Liste aller Transportaufträge (z.B. ProcessExecutions vom Typ Transport).
    Initialisiert TransportOrder-Objekte mit trajectory = None.
3. Load_simulation_parameters(state_model):
    Geschwindigkeit, Lade-/Entladezeit etc.
    Übergabe als Dict oder Config Objekt.
4. Load_obstacles(state_model):
    Laden statischer Hindernisse, die umfahren werden müssen.
6. Wahlmöglichkeiten:
    Validierung der Daten.
    Typ-Konvertierung oder Setzen von Standardwerten.
    Protokollierung für inkonsistente Daten.
