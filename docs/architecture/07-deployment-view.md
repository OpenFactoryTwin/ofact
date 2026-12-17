---
status: as-is
verified: 2026-09-03
---

<!-- This file was developed with AI assistance. -->

# 7. Deployment view

This chapter describes how OFacT is deployed. All facts are verifiable in the
files cited below.

## 7.1 Deployment modes

OFacT supports two deployment modes (Table 1):

| Mode | Use case | Source |
|------|----------|--------|
| Local venv | Development, testing, tutorials | `README.md`, `pyproject.toml` |
| Docker Compose | Quick start with XMPP server | `docker-compose.yml`, `Dockerfile` |

<p class="ofact-caption">Table 1: Deployment modes.</p>

## 7.2 Local development deployment

Figure 1 shows the local development deployment.

```mermaid
graph TD
    VENV[".venv (Python 3.12)"]
    OFACT_PKG["ofact/ (editable install)"]
    PROJ_PKG["projects/ (editable install)"]
    XMPP_LOCAL["PyJabber<br/>(local, port 5222)"]

    VENV -->|"uv pip install -e ."| OFACT_PKG
    VENV -->|"uv pip install -e ."| PROJ_PKG
    OFACT_PKG -->|"agent_control"| XMPP_LOCAL
```

<p class="ofact-caption">Figure 1: Local development deployment.</p>

The local development deployment uses a Python 3.12 virtual environment
(`.venv`) with an editable install via `uv`:

```bash
pip install uv
uv pip install -e .                    # core only
uv pip install -e ".[agents]"         # + multi-agent (XMPP)
uv pip install -e ".[frontend]"        # + operator dashboard
uv pip install -e ".[frontend-analytics]" # + scenario analytics API
uv pip install -e ".[learning]"        # + ML / model learning
uv pip install -e ".[all]"            # everything
```

Sources: `README.md` Installation section, `pyproject.toml` extras.

## 7.3 Docker Compose deployment

The `docker-compose.yml` at the repository root defines the XMPP service,
built from the `Dockerfile` (Python 3.12-slim) (Figure 2):

```mermaid
graph TD
    subgraph "Docker Compose"
        PJ["pyjabber<br/>XMPP server<br/>port 5222"]
    end

    PJ -->|"agents connect"| AC["Agent Control"]
```

<p class="ofact-caption">Figure 2: Docker Compose deployment.</p>

Table 2 lists the services of the compose file.

| Service | Container name | Port | Volume | Purpose |
|---------|---------------|------|--------|---------|
| `pyjabber` | `pyjabber_server` | 5222 | `pyjabber.db` | XMPP server for agent communication |

<p class="ofact-caption">Table 2: Services of the Docker Compose deployment.</p>

The `Dockerfile` installs `requirements.txt` and an optional
`private_requirements.txt` (from a project folder).
The application source is copied last to leverage Docker layer caching.

Sources: `Dockerfile`, `docker-compose.yml`, `README.md` Quick Start section.

## 7.4 Infrastructure dependencies

Table 3 lists the infrastructure dependencies.

| Dependency | Purpose | Component | Extra |
|------------|---------|-----------|-------|
| PyJabber / XMPP | Agent-to-agent messaging | `twin/agent_control/` | `[agents]` |
| MongoDB | State Model persistence (optional) | `twin/repository_services/db/` | — |
| Dash | Operator dashboard frontend | `../../ofact_ui` (submodule) | `[frontend]` |

<p class="ofact-caption">Table 3: Infrastructure dependencies.</p>
