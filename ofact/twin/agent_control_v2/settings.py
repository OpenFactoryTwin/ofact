# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the v2 agent-control deployment-settings module.

It centralises the connection/deployment knobs the v2 agent base and its
providers need at import time (XMPP server address/password, contact-provider
and time-provider endpoints). v2 owns these here rather than reaching into the
framework-level ``ofact.settings`` (which is reserved for paths, per
``ofact/AGENTS.md``). Values are read from environment variables at import time
with import-time-safe defaults so that importing v2 never fails; a live run
that actually connects to XMPP / REST providers must export the real values
(``XMPP_ALL_AGENTS_PASSWORD`` and the provider ports have no usable default).

Usage example::

    XMPP_ALL_AGENTS_PASSWORD=secret \\
    CONTACT_PROVIDER_PORT=8000 TIME_PROVIDER_PORT=8001 \\
    .venv-wsl/bin/python projects/t_shirt/main_v2.py
"""

import os
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(raise_error_if_not_found=True))

# --- XMPP server (agent-to-agent messaging backbone) -----------------------
# ``localhost`` matches the v1 project-settings comment ("usually Localhost if
# it runs on the same machine"). The password has no default: a real SPADE run
# must export it; the empty string lets imports succeed and surfaces the gap as
# a clear auth failure at run time rather than an obscure ImportError.
XMPP_SERVER_IP_ADDRESS = os.environ.get("XMPP_SERVER_IP_ADDRESS", "localhost")
XMPP_ALL_AGENTS_PASSWORD = os.environ.get("XMPP_ALL_AGENTS_PASSWORD", "")


# --- Contact provider (agent capability discovery REST service) --------------
# Only ``"rest"`` is registered in ``contact_provider.ContactProvider.create_contact_provider``.
CONTACT_PROVIDER_KIND = os.environ.get("CONTACT_PROVIDER_KIND", "rest")
CONTACT_PROVIDER_URL = os.environ.get("CONTACT_PROVIDER_URL", "localhost")
# Connect port; 0 is invalid for a real REST call but import-safe.
CONTACT_PROVIDER_PORT = int(os.environ.get("CONTACT_PROVIDER_PORT", "0"))

# --- Time provider (tick-coordination REST service) -------------------------
# ``"rest-tick"`` is the production kind; ``"test"`` (TestTimeProvider) needs no
# infrastructure. Default ``"rest-tick"`` so a live run connects; tests that
# need the no-infra provider inject ``"test"`` themselves.
TIME_PROVIDER_KIND = os.environ.get("TIME_PROVIDER_KIND", "rest-tick")
TIME_PROVIDER_URL = os.environ.get("TIME_PROVIDER_URL", "localhost")
# Connect port; 0 is invalid for a real REST call but import-safe.
TIME_PROVIDER_PORT = int(os.environ.get("TIME_PROVIDER_PORT", "0"))
# Requests-library-style total/connect timeout in seconds.
TIME_PROVIDER_TIMEOUT = int(os.environ.get("TIME_PROVIDER_TIMEOUT", "5"))
