"""Layer 4: the answer format and the citation checks."""

import pytest
from pydantic import ValidationError

from agent.answer import SUBMIT_TOOL, check_answer, record_passages

PASSAGES = {("LM35", 4): ["10 mV per degree"]}
CITED = {"status": "answered", "answer": "10 mV per degree", "citations": [{"datasheet": "LM35", "page": 4}]}


@pytest.mark.parametrize(
    ("change", "problems"),
    [
        ({}, []),
        ({"status": "general_knowledge", "citations": []}, []),
        ({"status": "not_in_documents", "citations": []}, []),
        ({"citations": []}, ["no_citation"]),
        ({"status": "general_knowledge"}, ["contradiction"]),
        ({"status": "not_in_documents"}, ["contradiction"]),
        ({"citations": [{"datasheet": "LM35", "page": 5}]}, ["invented_citation"]),
        ({"citations": [{"datasheet": "ESP32", "page": 4}]}, ["invented_citation"]),
        ({"citations": [*CITED["citations"], {"datasheet": "LM35", "page": 5}]}, ["invented_citation"]),
    ],
)
def test_content_problems(change, problems):
    answer, found = check_answer(CITED | change, PASSAGES)
    assert found == problems
    assert answer.status == (CITED | change)["status"]


@pytest.mark.parametrize(
    "raw",
    [
        CITED | {"confidence": 0.9},
        CITED | {"citations": [{"datasheet": "LM35", "page": 4, "section": "6.1"}]},
        CITED | {"status": "nope"},
        {"status": "answered"},
        "10 mV per degree",
        None,
    ],
)
def test_wrong_shape_is_refused(raw):
    with pytest.raises(ValidationError):
        check_answer(raw, PASSAGES)


def objects_in(schema):
    """Every object description in a JSON schema, nested ones included."""
    if isinstance(schema, list):
        return [found for part in schema for found in objects_in(part)]
    if not isinstance(schema, dict):
        return []
    own = [schema] if schema.get("type") == "object" else []
    return own + [found for part in schema.values() for found in objects_in(part)]


def test_submit_tool_is_strict_and_every_object_forbids_extra_fields():
    spec = SUBMIT_TOOL["toolSpec"]
    assert (spec["name"], spec["strict"]) == ("submit_answer", True)
    objects = objects_in(spec["inputSchema"]["json"])
    assert len(objects) == 2  # the answer and a citation
    for schema in objects:
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


def test_passages_are_kept_by_datasheet_and_page_without_repeats():
    def passage(page, text):
        return {"datasheet": "LM35", "page": page, "text": text, "section": "6.1"}

    passages = {}
    record_passages({"passages": [passage(4, "a"), passage(4, "b"), passage(5, "c")]}, passages)
    record_passages({"passages": [passage(4, "a")]}, passages)
    record_passages(None, passages)  # an error outcome has no data
    assert passages == {("LM35", 4): ["a", "b"], ("LM35", 5): ["c"]}
