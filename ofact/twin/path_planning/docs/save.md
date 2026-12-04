Statuslogik (vereinfachte FSM):

| Zustand    | Reservation | Occupation  | Interpretation       |
| ---------- | ----------- | ----------- | -------------------- |
| leer       | ❌           | ❌           | frei                 |
| reserviert | ✅           | ❌           | geplant              |
| belegt     | ✅           | ✅           | aktiv blockiert      |
| vergangen  | ✅           | ✅ (t < now) | veraltet, ignorieren |
