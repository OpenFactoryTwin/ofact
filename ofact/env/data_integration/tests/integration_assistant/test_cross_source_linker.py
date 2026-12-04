from ofact.env.data_integration.integration_assistant.agent.integration_assistant import (
    IntegrationAssistant,
)
from ofact.env.data_integration.integration_assistant.agent.session import (
    IntegrationSession,
)
from ofact.env.data_integration.tests.integration_assistant.fixtures import (
    all_summaries,
    bom_summary,
    layout_with_generic_type,
)


def test_value_overlap_prefers_matching_part_column():
    agent = IntegrationAssistant(llm_client=None)  # deterministic only
    session = IntegrationSession(agent)

    session.add_sources(all_summaries())
    session.confirm_all()

    links = session.propose_cross_source_links()  # uses sample-value overlap

    # BOM ↔ EventLog on the overlapping PART column ('Part_ID'), NOT 'Assembly'.
    part_links = [link for link in links if link.state_model_class.startswith("Part")]
    assert part_links, "expected at least one PART cross-source link"
    assert all(link.fact_column == "Part_ID" for link in part_links), (
        f"linker must prefer Part_ID over Assembly, got {[link.fact_column for link in part_links]}"
    )

    # Overlap A100/A200/A300 fully contained in BOM sample → factor 1.0.
    assert max(link.confidence for link in part_links) > 0.7


def test_no_summaries_is_backwards_compatible():
    agent = IntegrationAssistant(llm_client=None)
    session = IntegrationSession(agent)
    session.add_sources(all_summaries())
    session.confirm_all()

    # Simulate old behaviour: drop stored summaries → class-only linking.
    session._summaries.clear()
    links = session.propose_cross_source_links()
    assert links, "class-only linking must still produce links"


def test_type_class_link_requires_value_overlap():
    agent = IntegrationAssistant(llm_client=None)
    session = IntegrationSession(agent)
    session.add_sources([bom_summary(), layout_with_generic_type()])
    session.confirm_all()

    links = session.propose_cross_source_links()

    # BOM 'Material Group' (GEAR/SHAFT/BOLT) shares nothing with Layout
    # 'Machine Type' (CNC/LATHE) → no PART_TYPE/RESOURCE_TYPE link allowed.
    type_links = [
        link for link in links if link.state_model_class in ("PartType'", "EntityType'")
    ]
    assert not type_links, f"spurious type link created: {type_links}"
