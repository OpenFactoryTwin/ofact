# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Hermetic tests for the rule-based value extraction core."""

import json

import pytest

from ofact.env.data_integration.preprocessing.preprocessing.value_extraction import (
    RULE_TEMPLATES,
    ValueExtractionConfig,
    ValueExtractor,
    extraction_report,
    normalize_text,
    suggest_extraction_rule,
)

PROVIDE = "Bereitstellen\naller Lager- und Bestellteile\nnach Stückliste"
MACHINE = (
    "Bearbeiten\nder Schenkelenden beidseitig, gemäß\n"
    "Zeichnung Gewinde M176x4 mit Dichtung\n20°\n"
    "Rohrendbearbeitung mit Metall-Protector\nschützen und Kappen verschließen\n.\n"
    "Info:\nDas Gewinde muss fertigungstechnischen\nGründen, gerollt werden.\n"
    "Grund:\nRohmaß ø190 zu gering für Gewinde M176x4\n.\n"
    "Fertigen eines Probestückes M176x4\ngerollt\n[WKZ]"
)


def _extract(value, **config):
    return ValueExtractor(ValueExtractionConfig(name="f", **config)).extract_one(value)


def test_thread_diameter_and_pitch():
    assert _extract(MACHINE, pattern=r"M(\d+)x[\d.,]+", type="float") == 176.0
    assert _extract(MACHINE, pattern=r"M\d+x([\d.,]+)", type="float") == 4.0
    assert _extract(MACHINE, pattern=r"M\d+x[\d.,]+", type="str") == "M176x4"


def test_raw_diameter_and_angle():
    assert _extract(MACHINE, pattern=r"ø\s*(\d+(?:[.,]\d+)?)", type="int") == 190
    # "Dichtung\n20°" is matchable because line breaks are normalized
    assert _extract(MACHINE, pattern=r"Dichtung (\d+)\s*°", type="float") == 20.0


def test_bool_flag():
    assert _extract(MACHINE, pattern=r"\[WKZ\]", type="bool") is True
    assert _extract(PROVIDE, pattern=r"\[WKZ\]", type="bool") is False


def test_no_match_gives_default():
    assert _extract(PROVIDE, pattern=r"ø\s*(\d+)", type="float") is None
    assert _extract(PROVIDE, pattern=r"ø\s*(\d+)", type="float", default=-1) == -1


def test_occurrence_and_decimal_comma():
    text = "Länge 12,5 mm, Länge 30 mm, Länge 7 mm"
    pattern = r"Länge ([\d.,]+)"
    assert _extract(text, pattern=pattern, type="float") == 12.5
    assert _extract(text, pattern=pattern, type="float", occurrence="last") == 7.0
    assert _extract(text, pattern=pattern, type="float", occurrence="max") == 30.0
    assert _extract(text, pattern=pattern, type="float", occurrence="min") == 7.0


def test_named_group_and_dimensions():
    pattern = r"(?P<value>\d+)\s*x\s*\d+\s*x\s*\d+\s*mm"
    assert _extract("Blech 200 x 100 x 5 mm", pattern=pattern, type="int") == 200


def test_ignore_case_and_without_normalization():
    assert _extract("gewinde m20x2", pattern=r"M(\d+)x", type="int") == 20
    assert (
        _extract(
            "Dichtung\n20°",
            pattern=r"Dichtung (\d+)°",
            type="int",
            normalize_whitespace=False,
        )
        is None
    )


def test_extract_maps_distinct_values():
    extractor = ValueExtractor(
        ValueExtractionConfig(name="raw", pattern=r"ø(\d+)", type="int")
    )
    assert extractor.extract([MACHINE, PROVIDE, MACHINE]) == {
        MACHINE: 190,
        PROVIDE: None,
    }


def test_report_one_row_per_value():
    rows = extraction_report(
        [PROVIDE, MACHINE, PROVIDE],
        [
            ValueExtractionConfig(name="thread", pattern=r"M\d+x[\d.,]+"),
            ValueExtractionConfig(name="tool", pattern=r"\[WKZ\]", type="bool"),
        ],
    )
    assert rows == [
        {"value": PROVIDE, "thread": None, "tool": False},
        {"value": MACHINE, "thread": "M176x4", "tool": True},
    ]


def test_normalize_text():
    assert normalize_text("  a\n b\t\tc  ") == "a b c"


@pytest.mark.parametrize(
    "config, message",
    [
        ({"name": "", "pattern": "x"}, "name"),
        ({"name": "f", "pattern": "("}, "compile"),
        ({"name": "f", "pattern": r"(\d)(\d)"}, "capture groups"),
        ({"name": "f", "pattern": "x", "type": "date"}, "type"),
        ({"name": "f", "pattern": "x", "occurrence": "all"}, "occurrence"),
        ({"name": "f", "pattern": "x", "occurrence": "max"}, "numeric"),
    ],
)
def test_config_validation(config, message):
    with pytest.raises(ValueError, match=message):
        ValueExtractionConfig(**config)


def test_report_rejects_duplicate_names():
    rule = ValueExtractionConfig(name="a", pattern="x")
    with pytest.raises(ValueError, match="unique"):
        extraction_report(["x"], [rule, rule])


def test_rule_templates_are_valid_and_match():
    samples = {
        "thread": ("Gewinde M176x4", "M176x4"),
        "thread_diameter": ("Gewinde M176x4", 176.0),
        "thread_pitch": ("Gewinde M176x4", 4.0),
        "diameter": ("Rohmaß ø190", 190.0),
        "length": ("Blech 200 x 100,5 x 5 mm", 200.0),
        "width": ("Blech 200 x 100,5 x 5 mm", 100.5),
        "height": ("Blech 200 x 100,5 x 5 mm", 5.0),
        "angle": ("Dichtung\n20°", 20.0),
        "largest_mm": ("Ø 48,3 x 2,6 mm, Länge 1200 mm", 1200.0),
        "marker": ("Probestück [WKZ]", True),
    }
    assert set(samples) == set(RULE_TEMPLATES)
    for key, template in RULE_TEMPLATES.items():
        config = ValueExtractionConfig(
            name=template["name"],
            pattern=template["pattern"],
            type=template["type"],
            occurrence=template.get("occurrence", "first"),
        )
        text, expected = samples[key]
        assert ValueExtractor(config).extract_one(text) == expected, key


class _FakeClient:
    """Minimal ``complete(messages, **kwargs) -> str`` stub for tests."""

    def __init__(self, response: str):
        self.response = response
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages, **kwargs):
        self.calls.append(messages)
        return self.response


def test_suggest_extraction_rule_happy_path():
    payload = {
        "name": "diameter_mm",
        "pattern": r"[øØ]\s*(\d+(?:[.,]\d+)?)",
        "type": "float",
        "unit": "mm",
    }
    client = _FakeClient(json.dumps(payload))
    result = suggest_extraction_rule(
        "the diameter in mm", ["Rohmaß ø190", "Rohmaß ø210"], client
    )
    assert result == payload
    # the sample values reached the model
    assert "ø190" in client.calls[0][0]["content"]


def test_suggest_extraction_rule_tolerates_markdown_fences():
    payload = {"name": "angle_deg", "pattern": r"(\d+)\s*°", "type": "float"}
    client = _FakeClient(f"Here you go:\n```json\n{json.dumps(payload)}\n```")
    result = suggest_extraction_rule("the angle", ["20°"], client)
    assert result == payload  # no "unit" key, since the model gave none


def test_suggest_extraction_rule_rejects_non_json_response():
    client = _FakeClient("I cannot help with that.")
    with pytest.raises(ValueError, match="not valid JSON"):
        suggest_extraction_rule("the angle", ["20°"], client)


def test_suggest_extraction_rule_rejects_missing_keys():
    client = _FakeClient(json.dumps({"name": "x"}))
    with pytest.raises(ValueError, match="missing"):
        suggest_extraction_rule("the angle", ["20°"], client)


def test_suggest_extraction_rule_rejects_invalid_pattern():
    client = _FakeClient(
        json.dumps({"name": "x", "pattern": "(", "type": "float"})
    )
    with pytest.raises(ValueError, match="not usable"):
        suggest_extraction_rule("the angle", ["20°"], client)


def test_suggest_extraction_rule_requires_client():
    with pytest.raises(ValueError, match="No api key"):
        suggest_extraction_rule("the angle", ["20°"], None)


def test_suggest_extraction_rule_requires_description_and_samples():
    client = _FakeClient("{}")
    with pytest.raises(ValueError, match="description"):
        suggest_extraction_rule("", ["20°"], client)
    with pytest.raises(ValueError, match="sample_values"):
        suggest_extraction_rule("the angle", [], client)


def test_suggest_extraction_rule_caps_and_dedupes_samples():
    client = _FakeClient(
        json.dumps({"name": "x", "pattern": r"(\d+)", "type": "int"})
    )
    values = [f"distinctval{i % 3}" for i in range(50)]  # 3 distinct, repeated
    suggest_extraction_rule("x", values, client, max_samples=2)
    content = client.calls[0][0]["content"]
    present = [v for v in ("distinctval0", "distinctval1", "distinctval2") if v in content]
    assert len(present) == 2  # capped to max_samples, de-duplicated first
