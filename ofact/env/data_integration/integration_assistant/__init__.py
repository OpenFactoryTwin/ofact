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

Data Integration Assistant (formerly Pipeline Copilot, ADR 0046) — integration layer over the data-integration pipeline.

Use cases
---------
UC1  integrate_source : integrates external sources (BOM, Layout, …) into the
                        StateModel via deterministic-first, LLM-fallback approach.
UC2  explain          : answers natural-language questions about the pipeline
                        (read-only).

Both use cases end in a user-confirmed, schema-valid config mutation —
pipeline execution stays deterministic and reproducible.

See integration_assistant/README.md for architecture and full usage.
"""
