<!-- This file was developed with AI assistance. -->

# Factotum – Chat Widget of the Assistant

## Idea
Factotum is the chat shell of the app: a header button, a startup speech bubble and a docked chat window. It is self-contained (own icon, own CSS, own callbacks) and wired in three lines.
Behind the shell works the Factotum Assistant (ADR 0044): it explains, acts and recommends through Assistant Tools; it never changes the State Model directly — an adaption is a proposal the user confirms on a card (propose → confirm → apply).
Where the parts live (ADR 0046):
- LLM and Assistant core (client, tool model, registry, Assistant Loop, docs search): `ofact/cross_cutting/llm/`
- Assistant Tools of the Factotum, adaption interpreter, applying confirmed proposals: `ofact/planning_services/assistant/`
- Data Integration Assistant (source classification, column mapping): `ofact/env/data_integration/integration_assistant/`

## Structure


ofact_ui/modules/factotum/
├── __init__.py              # public API: register, agent_widget, chat_window
├── agent.py                 # respond(message, history) – reply logic / LLM hook
├── panel.py                 # UI: button, bubble, chat window, scoped CSS, icon loader
├── callbacks.py             # register(app) – all @app.callback + CSS injection
└── assets/
    ├── factotum.css         # scoped CSS (pulse animation; injected by callbacks.py)
    └── llm_agent.png        # icon (inlined as base64 data URI)

# What goes where

| Concern                                                                          | 	File                                            |
|----------------------------------------------------------------------------------|-------------------------------------------------|
| Chat UI, styling, component IDs	| panel.py                                        |
| Callback wiring, CSS injection	| callbacks.py                                    |
| Reply text, page context, proposal card payloads | agent.py                         |
| LLM client, Assistant Loop, tool registry, docs search | `ofact/cross_cutting/llm/` |
| Assistant Tools (facts, adaption, recommend, verify), applying proposals | `ofact/planning_services/assistant/` |
| App-specific logic	| ✗ never here – stays in callbacks/, file_io/   |

Write targets and their artifacts:

| Layer  | 	Target           | 	Artifact                               |
|--------|------------------|----------------------------------------|
| Config | 	mapper_xlsx | 	data sources / columns / general sheets     |
| Config | 	mapper_yaml      | 	building_blocks.yaml                   |
| Model | 	state_model      | 	diff via sm_update.py / change handler |

## Integration


```python
from ofact_ui.modules import factotum

factotum.register(app)  # app.py – callbacks + CSS, once
factotum.agent_widget()  # ui/layout.py header – button + speech bubble
factotum.chat_window()  # ui/layout.py root – fixed chat panel, exactly once
```

## Component IDs
All IDs are prefixed factotum-: btn, bubble, btn-close-bubble, btn-open-chat, chat, chat-messages, chat-input, btn-send, btn-close-chat, scroll-anchor, store-history ([{"role", "text"}, ...]).

## Behaviour

Trigger	Effect
Page load	bubble visible, button pulses (factotum-blink)
Click on button	toggles bubble, stops the pulse permanently
"💬 Start chat"	closes bubble, opens chat
Send / Enter	appends user message + reply, clears input, scrolls to bottom
Empty input	no_update


#	Topic
1	(done, E-024) agent.py uses the Assistant Loop with the configured LLM; without LLM it answers deterministically / from the docs
2	respond() is synchronous → slow backends block the callback (needs background=True or streaming)
3	(done, E-023/E-024) StateModel adaption proposals with confirm card (ADR 0043); the planned copilot/ folder was not built — see ADR 0046 for the actual structure
4	mapper_yaml apply target missing – blocks building-blocks generation
5	Chat has no app context (store-project-path, store-filepath are not passed to respond())
6	History lives in dcc.Store only – lost on reload, no audit trail (NF-3)
7	State-model diff path (sm_update.py) is the most invasive part → build last