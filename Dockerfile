# This file was developed with AI assistance.

# ── Stage 1: build the FV React bundle ─────────────────────────────────────────
# The npm toolchain lives in this stage only; the final image gets the built
# react/dist bundle and no Node.js (ADR 0015: production first, bundle served
# by the Dash server under /fv/react/).
FROM node:22-slim AS fv-react
WORKDIR /fv
# Dependency layer first for Docker cache efficiency
COPY ofact_ui/modules/factory_visualization/react/package.json \
     ofact_ui/modules/factory_visualization/react/package-lock.json ./
RUN npm ci
# Sources enter this stage only; the final stage strips them again
COPY ofact_ui/modules/factory_visualization/react/ ./
RUN npm run build

# ── Final stage: the Python application image ──────────────────────────────────
# Use official slim Python base image, pinned to a patch release so builds
# are reproducible; bump deliberately
FROM python:3.12.16-slim

# Build args (docker-compose.yml maps these; defaults apply for plain
# "docker build" and must stay in sync with the compose defaults)
ARG APP_UID=1000
ARG OFACT_EXTRAS=agents,ofact_ui,ofact_ui-analytics,grouping,copilot

# Keep Python output unbuffered so container logs appear immediately.
# uv installs into the system Python (a container is already isolated),
# copies files out of the cache instead of hardlinking across file systems,
# compiles bytecode at install time for a faster container start and fetches
# CPU-only PyTorch wheels (no CUDA libraries) whenever torch gets installed
ENV PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_TORCH_BACKEND=cpu  \
    PROJECT_ROOT=/app \
    PROJECTS_DIR=/app/projects \
    LOGS_DIR=/app/logs

# uv as a drop-in replacement for pip (the installer the README documents);
# pinned binary copied in from the official distroless image
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /uvx /bin/

# Set working directory inside the container
WORKDIR /app

# Copy dependency metadata first for better layer caching. The installer
# needs these to resolve the editable ".[all]" install: pyproject.toml +
# README.md (project metadata), requirements.txt (dynamic dependencies) and
# the package __init__.py files (dynamic version, packages list).
COPY pyproject.toml requirements.txt README.md ./
COPY ofact/__init__.py ofact/__init__.py
COPY projects/__init__.py projects/__init__.py

# Install the framework editable with all extras (agents, ofact_ui,
# ofact_ui-analytics, learning, embeddings, grouping, copilot, tutorial,
# fv-build) as documented in the README. Project requirements are NOT baked
# in; projects enter the container via the project volume mounts
# (docker-compose.yml) and bring their own dependencies at runtime. The
# BuildKit cache mount keeps downloaded wheels out of the image layer while
# surviving rebuilds
# Install the framework editable with the selected extras. Project
# requirements are NOT baked in; projects enter the container via the
# project volume mounts (docker-compose.yml) and bring their own
# dependencies at runtime. The BuildKit cache mount keeps downloaded wheels
# out of the image layer while surviving rebuilds
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -e ".[${OFACT_EXTRAS}]"

# Unprivileged runtime user; /app/data (pyjabber database volume) and
# /app/logs exist in the image owned by it, so fresh named volumes inherit
# that ownership. pyjabber writes its TLS certificate into its own package
# dir (no CLI option to relocate it), so that dir must be writable as well
RUN useradd --uid "${APP_UID}" --create-home ofact \
    && mkdir -p /app/data /app/logs \
    && chown ofact:ofact /app /app/data /app/logs \
    && python -c "import importlib.util, os, shutil; s = importlib.util.find_spec('pyjabber'); s and shutil.chown(os.path.join(os.path.dirname(s.origin), 'network', 'certs'), 'ofact', 'ofact')"

# Copy the rest of the application source code last to leverage Docker cache.
# What ends up in the image is governed by .dockerignore:
#   - projects/: only tutorial, bicycle_world and t_shirt are kept (see the
#     project policy block there); all other projects are stripped, the kept
#     ones are overlaid by host mounts at runtime via docker-compose.yml
#   - **/*.pkl: pickle files are excluded at any depth; state models and
#     results are regenerated from source data or arrive via the mounts
#   - react/: src/node_modules and any locally built dist are stripped here;
#     the production bundle arrives via the fv-react stage COPY below
COPY . .
COPY --chown=ofact:ofact . .

USER ofact

# Operator dashboard (ofact service) and XMPP (pyjabber service)
EXPOSE 8050 5222

# React bundle built by the node stage, into the module path Dash serves
COPY --from=fv-react /fv/dist/ ./ofact_ui/modules/factory_visualization/react/dist/

# Default to the operator dashboard (ofact_ui/AGENTS.md, port 8050);
# docker-compose.yml overrides this per service
CMD ["python", "ofact_ui/app.py"]
