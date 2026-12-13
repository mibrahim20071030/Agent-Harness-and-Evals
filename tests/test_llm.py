"""Layer 1: the Converse wrapper. Uses a fake client, so no test here calls Bedrock."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from agent.config import MODELS, load_model
from agent.llm import build_request, call_model, tool_requests
from tests.fakes import FakeBedrock, converse_response

ROOT = Path(__file__).resolve().parent.parent


# The model is a setting


def test_argument_chooses_the_model(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "ergo")
    assert load_model("mistral").name == "mistral"


def test_environment_chooses_the_model_when_no_argument(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "mistral")
    assert load_model().name == "mistral"


def test_default_model_is_ergo(monkeypatch):
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    assert load_model().name == "ergo"


def test_no_model_id_outside_config():
    """Project rule 6: only agent/config.py may name a model ID, with or without its global. prefix."""
    base_ids = [spec.model_id.removeprefix("global.") for spec in MODELS.values()]
    offenders = []
    for path in ROOT.rglob("*.py"):
        if ".venv" in path.parts or path == ROOT / "agent" / "config.py":
            continue
        text = path.read_text(encoding="utf-8")
        offenders += [f"{path.relative_to(ROOT)}: {mid}" for mid in base_ids if mid in text]
    assert offenders == []


# Unknown model is refused


def test_unknown_model_is_refused():
    with pytest.raises(ValueError, match="Unknown model"):
        load_model("gpt-9")


def test_unknown_model_from_environment_is_refused(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "gpt-9")
    with pytest.raises(ValueError, match="Unknown model"):
        load_model()


# The reply is read correctly

REASONING = {"reasoningContent": {"reasoningText": {"text": "I should search.", "signature": "sig"}}}
TOOL_USE = {"toolUse": {"toolUseId": "t1", "name": "search_datasheets", "input": {"query": "ESP32 flash"}}}


def test_reply_is_read_correctly():
    content = [REASONING, {"text": "Searching."}, TOOL_USE]
    fake = FakeBedrock(converse_response(content, "tool_use", input_tokens=120, output_tokens=30, latency_ms=850))
    reply = call_model(fake, load_model("ergo"), "system", [{"role": "user", "content": [{"text": "hi"}]}], [])

    assert reply.stop_reason == "tool_use"
    assert (reply.input_tokens, reply.output_tokens, reply.latency_ms) == (120, 30, 850)
    assert reply.message == {"role": "assistant", "content": content}  # kept whole, reasoning included
    assert tool_requests(reply) == [TOOL_USE["toolUse"]]


def test_no_tool_requests_in_a_text_reply():
    fake = FakeBedrock(converse_response([{"text": "Done."}]))
    reply = call_model(fake, load_model("ergo"), "system", [], [])
    assert tool_requests(reply) == []


# The request is built correctly

EXTRA = {"text": {"format": {"strict": True}}}  # an example of model-specific request fields


def test_basic_request_leaves_out_optional_fields():
    messages = [{"role": "user", "content": [{"text": "hi"}]}]
    request = build_request(load_model("ergo"), "Be brief.", messages, [])

    assert request == {
        "modelId": MODELS["ergo"].model_id,
        "system": [{"text": "Be brief."}],
        "messages": messages,
        "inferenceConfig": {"maxTokens": 8192},
    }


def test_tools_extra_effort_and_schema_go_in_the_right_fields():
    spec = replace(load_model("judge"), effort="low", extra=EXTRA)
    tool = {"toolSpec": {"name": "t", "inputSchema": {"json": {"type": "object"}}}}
    schema = {"type": "object", "properties": {"passed": {"type": "boolean"}}, "additionalProperties": False}
    request = build_request(spec, "s", [], [tool], {"name": "verdict", "schema": schema})

    assert request["toolConfig"] == {"tools": [tool]}
    assert request["additionalModelRequestFields"] == EXTRA
    assert request["outputConfig"]["effort"] == "low"
    text_format = request["outputConfig"]["textFormat"]
    assert text_format["type"] == "json_schema"
    json_schema = text_format["structure"]["jsonSchema"]
    assert json_schema["name"] == "verdict"
    assert isinstance(json_schema["schema"], str)  # Converse wants the schema as a JSON string
    assert json.loads(json_schema["schema"]) == schema


def test_temperature_is_sent_only_when_set():
    assert "temperature" not in build_request(load_model("ergo"), "s", [], [])["inferenceConfig"]
    assert build_request(load_model("mistral"), "s", [], [])["inferenceConfig"]["temperature"] == 0.05
    spec = replace(load_model("ergo"), temperature=0.0)  # zero is a real setting, not "unset"
    assert build_request(spec, "s", [], [])["inferenceConfig"]["temperature"] == 0.0


def test_cached_tokens_are_read():
    response = converse_response([{"text": "ok"}])
    response["usage"].update(cacheReadInputTokens=900, cacheWriteInputTokens=40)
    reply = call_model(FakeBedrock(response), load_model("ergo"), "s", [], [])
    assert (reply.cache_read_tokens, reply.cache_write_tokens) == (900, 40)


def test_tool_history_without_tool_list_is_refused():
    history = [{"role": "assistant", "content": [TOOL_USE]}]
    with pytest.raises(ValueError, match="tool list"):
        build_request(load_model("ergo"), "s", history, [])


def test_request_does_not_share_the_model_setting():
    spec = replace(load_model("judge"), extra={"text": {"format": {"strict": True}}})
    request = build_request(spec, "s", [], [])
    request["additionalModelRequestFields"]["text"]["format"]["strict"] = False
    assert spec.extra == {"text": {"format": {"strict": True}}}


def test_call_model_sends_the_built_request():
    fake = FakeBedrock(converse_response([{"text": "ok"}]))
    spec = load_model("mistral")
    call_model(fake, spec, "s", [], [])
    assert fake.requests == [build_request(spec, "s", [], [])]


def test_a_tool_call_can_be_forced():
    spec, tools = load_model("ergo"), [{"toolSpec": {"name": "t", "inputSchema": {"json": {"type": "object"}}}}]
    assert build_request(spec, "s", [], tools, force_tool=True)["toolConfig"] == {"tools": tools, "toolChoice": {"any": {}}}
    assert build_request(spec, "s", [], tools)["toolConfig"] == {"tools": tools}
    with pytest.raises(ValueError, match="force_tool"):
        build_request(spec, "s", [], [], force_tool=True)
