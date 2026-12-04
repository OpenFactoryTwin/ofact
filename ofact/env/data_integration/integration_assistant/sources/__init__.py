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

Public API of the sources sub-package.
"""

from ofact.env.data_integration.integration_assistant.sources.knowledge_source_adapter import (
    SourceModality,
    SourceSummary,
    KnowledgeSourceAdapter,
    KnowledgeSourceAdapterRegistry,
)
from ofact.env.data_integration.integration_assistant.sources.structured_source import (
    XLSXKnowledgeAdapter,
    CSVKnowledgeAdapter,
)
from ofact.env.data_integration.integration_assistant.sources.document_source import (
    PDFKnowledgeAdapter,
    WordKnowledgeAdapter,
    PlainTextKnowledgeAdapter,
)

__all__ = [
    "SourceModality",
    "SourceSummary",
    "KnowledgeSourceAdapter",
    "KnowledgeSourceAdapterRegistry",
    "XLSXKnowledgeAdapter",
    "CSVKnowledgeAdapter",
    "PDFKnowledgeAdapter",
    "WordKnowledgeAdapter",
    "PlainTextKnowledgeAdapter",
]
