"""
#############################################################
This program and the accompanying materials are made available under the
terms of the Apache License, Version 2.0 which is available at
https://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
License for the specific language governing permissions and limitations
under the License.

SPDX-License-Identifier: Apache-2.0
#############################################################

Public API of the agent sub-package.

Two-stage mapping pipeline
--------------------------
    IntegrationAssistant   orchestrates deterministic → LLM fallback per source.
    IntegrationSession manages multi-step workflow state and exports to the
                   OFacT pipeline mapper format (Excel / YAML).

Typical usage:
    from ofact.env.data_integration.integration_assistant.agent import IntegrationAssistant, IntegrationSession

    agent   = IntegrationAssistant(llm_client=my_llm)
    session = IntegrationSession(agent, project_path=Path("my_project"))

    proposals = session.add_sources(summaries, model="gpt-4o")
    session.refine_column("orders", "Bestellnr", state_model_class="Order'")
    session.confirm_all()
    session.export_to_excel(Path("my_project/config/mapper.xlsx"))
"""

from ofact.env.data_integration.integration_assistant.agent.integration_assistant import (
    IntegrationAssistant,
)
from ofact.env.data_integration.integration_assistant.agent.session import (
    IntegrationSession,
)

__all__ = ["IntegrationAssistant", "IntegrationSession"]
