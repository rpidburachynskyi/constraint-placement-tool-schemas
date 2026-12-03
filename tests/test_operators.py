import pytest

from src.extract import extract
from src.extract import date_token_to_pattern
from src.operators import NotManipulable, build_conditions, canonical_sentence, strip_span


def test_semantic_patterns():
    import re
    us = date_token_to_pattern("MM/DD/YYYY")
    eu = date_token_to_pattern("DD/MM/YYYY")
    assert re.match(us, "12/31/2023") and not re.match(us, "31/12/2023")
    assert re.match(eu, "31/12/2023") and not re.match(eu, "12/31/2023")
    assert re.match(date_token_to_pattern("HH:MM"), "23:59") and not re.match(date_token_to_pattern("HH:MM"), "24:00")
    assert re.match(date_token_to_pattern("MM:SS"), "45:30")
    assert re.match(date_token_to_pattern("YYYY-MM-DD HH:mm:ss"), "2024-01-31 09:05:00")
    assert re.match(date_token_to_pattern("YYYY-MM-DDTHH:MM:SSZ"), "2024-01-31T09:05:00Z")


def test_strip_parenthetical():
    assert strip_span("Number of results (1-20, default 10)", "default 10") == "Number of results"


def test_strip_comma_clause():
    s = strip_span("The date of the event, formatted as 'YYYY-MM-DD'.", "YYYY-MM-DD")
    assert s == "The date of the event."


def test_strip_sentence():
    s = strip_span("The unit of measure. Default is 'cm'.", "Default is 'cm'")
    assert s == "The unit of measure."


def test_enum_from_schema_conditions():
    node = {"type": "string", "description": "The type of the Uber ride.", "enum": ["plus", "comfort", "black"]}
    out = build_conditions("type", node, True, "enum")["conditions"]
    assert out["KW"][0]["enum"] == ["plus", "comfort", "black"]
    assert "enum" not in out["PROSE"][0] and "'comfort'" in out["PROSE"][0]["description"]
    assert out["NONE"][0] == {"type": "string", "description": "The type of the Uber ride."}
    assert out["BOTH"][0]["enum"] and "Must be one of" in out["BOTH"][0]["description"]


def test_format_from_prose_conditions():
    node = {"type": "string", "description": "The date of the event, formatted as 'MM/DD/YYYY'."}
    r = build_conditions("date", node, True, "format")
    c = r["conditions"]
    assert r["source"] == "prose"
    assert c["NONE"][0]["description"] == "The date of the event."
    assert c["KW"][0]["pattern"] == date_token_to_pattern("MM/DD/YYYY") and "MM/DD/YYYY" not in c["KW"][0]["description"]
    assert c["PROSE"][0]["description"] == "The date of the event. Use the format MM/DD/YYYY."
    # the base no longer states it
    assert extract("date", c["NONE"][0], True).keywords == {}


def test_default_conditions():
    node = {"type": "string", "description": "The unit of measure (defaults to 'units' if not specified)"}
    c = build_conditions("unit", node, False, "default")["conditions"]
    assert c["KW"][0]["default"] == "units" and c["KW"][0]["description"] == "The unit of measure"
    assert c["PROSE"][0]["description"] == "The unit of measure Default is 'units'."


def test_required_conditions():
    c = build_conditions("base", {"type": "integer", "description": "The base."}, True, "required")["conditions"]
    assert c["KW"][1] is True and c["PROSE"][1] is False and c["PROSE"][0]["description"].startswith("Required.")
    assert c["NONE"] == ({"type": "integer", "description": "The base."}, False)


def test_not_manipulable():
    with pytest.raises(NotManipulable):
        build_conditions("x", {"type": "string", "description": "Anything."}, False, "enum")


def test_canonical_range():
    assert canonical_sentence("range", {"minimum": 1, "maximum": 6}) == "Must be between 1 and 6 inclusive."


def test_range_span_with_parentheticals():
    node = {"type": "number", "description": "The average rating of the service provider's review score, ranging from 1.0 (very bad) to 5.0 (excellent) in increments of 0.5."}
    out = build_conditions("avg_rating", node, False, "range")["conditions"]
    assert out["NONE"][0]["description"] == "The average rating of the service provider's review score in increments of 0.5."
    assert out["KW"][0]["minimum"] == 1.0 and out["KW"][0]["maximum"] == 5.0


def test_24_hour_template_removed():
    node = {"type": "string", "description": "The departure time for the flight in 24-hour format, such as '18:45'."}
    out = build_conditions("departure_time", node, True, "format")["conditions"]
    assert out["NONE"][0]["description"] == "The departure time for the flight."
    assert "HH:MM" in out["PROSE"][0]["description"]


def test_enum_span_keeps_next_sentence():
    node = {"type": "string", "description": "The unit to report the energy in. Options are 'joules' and 'calories'. Defaults to 'joules'."}
    out = build_conditions("unit", node, False, "enum")["conditions"]
    assert out["NONE"][0]["description"] == "The unit to report the energy in. Defaults to 'joules'."
