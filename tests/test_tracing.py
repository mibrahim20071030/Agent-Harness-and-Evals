"""Layer 5: tracing, with a broken client and with the real Langfuse client writing to memory. No network."""

import asyncio
import dataclasses
import json
import logging
import uuid

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent import tools
from agent.config import load_model
from agent.loop import SYSTEM, run_agent
from agent.tools import connect_local
from agent.tracing import Tracer, make_tracer
from tests.fakes import BrokenLangfuse, CountingLimiter, FakeBedrock, converse_response, fake_search_server, run

SEARCH = "search_datasheets"
CITED = {"status": "answered", "answer": "10 mV per degree", "citations": [{"datasheet": "LM35", "page": 4}]}
NAMES = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")


def use(name, arguments, use_id):
    return converse_response([{"toolUse": {"toolUseId": use_id, "name": name, "input": arguments}}], "tool_use")


def search_then_submit():
    first = use(SEARCH, {"query": "output"}, "s1")
    first["usage"] |= {"cacheReadInputTokens": 7, "cacheWriteInputTokens": 3}
    return first, use("submit_answer", CITED, "a1")


async def one_task(tracer, replies, script=(), prompt="task"):
    server, _ = fake_search_server(*script)
    async with connect_local(server) as mcp:
        return await run_agent(prompt, load_model("mistral"), FakeBedrock(*replies), mcp, CountingLimiter(), tracer=tracer)


@pytest.fixture
def traced(monkeypatch):
    """(tracer, spans): the real client with made-up keys. spans() returns everything it would have sent."""
    for name, value in zip(NAMES, (f"pk-{uuid.uuid4()}", "sk-made-up", "http://localhost:9"), strict=True):
        monkeypatch.setenv(name, value)
    exporter = InMemorySpanExporter()
    tracer = make_tracer(True, span_exporter=exporter)

    def spans():
        tracer.flush()
        return exporter.get_finished_spans()

    return tracer, spans


def kind(span):
    return span.attributes["langfuse.observation.type"]


def level(span):
    return span.attributes.get("langfuse.observation.level")


# Tracing must not change a run


@pytest.mark.parametrize("place", ["start", "enter", "update", "trace_id", "exit"])
def test_broken_tracing_does_not_fail_a_task(place, monkeypatch, caplog):
    monkeypatch.setattr(tools, "_now", lambda: 0.0)  # so the measured times are equal
    plain = run(one_task(None, search_then_submit()))
    client = BrokenLangfuse(place)
    with caplog.at_level(logging.WARNING):
        state = run(one_task(Tracer(client), search_then_submit()))

    assert client.reached
    assert state.stop == "submitted"
    assert dataclasses.replace(state, trace_id="") == plain
    assert "RuntimeError" in caplog.text
    assert "SECRET-DETAIL" not in caplog.text


def test_broken_score_and_flush_do_not_raise():
    client = BrokenLangfuse("score", "flush")
    tracer = Tracer(client)
    tracer.score("t" * 32, "pages", True)
    tracer.flush()
    assert client.reached == ["score", "flush"]


@pytest.mark.parametrize("client", [None, BrokenLangfuse(), BrokenLangfuse("start"), BrokenLangfuse("update", "exit")])
@pytest.mark.parametrize("error", [KeyError("bug"), asyncio.CancelledError()])
def test_the_tasks_own_error_passes_through(client, error):
    with pytest.raises(type(error)) as caught, Tracer(client).observe("task"):
        raise error
    assert caught.value is error


def test_without_a_client_nothing_happens():
    tracer = make_tracer(False)
    with tracer.observe("task") as observation:
        assert observation is None
        tracer.update(observation, output="x")
        assert tracer.trace_id(observation) == ""
    tracer.score("", "pages", True)
    tracer.flush()


# What is recorded


def test_one_observation_per_task_model_call_and_tool(traced):
    """The MCP server in this process makes spans of its own. They must not be sent."""
    tracer, spans = traced
    state = run(one_task(tracer, search_then_submit(), prompt="What is the gain?"))
    sent = spans()

    assert sorted(kind(span) for span in sent) == ["agent", "generation", "generation", "tool", "tool"]
    (task,) = [span for span in sent if kind(span) == "agent"]
    assert task.parent is None
    assert {span.parent.span_id for span in sent if span is not task} == {task.context.span_id}
    assert state.trace_id == f"{task.context.trace_id:032x}"
    assert task.attributes["langfuse.observation.input"] == "What is the gain?"
    assert "10 mV per degree" in task.attributes["langfuse.observation.output"]
    assert json.loads(task.attributes["langfuse.observation.metadata.stop"]) == "submitted"
    assert json.loads(task.attributes["langfuse.observation.metadata.model"]) == "mistral"

    first = min((span for span in sent if kind(span) == "generation"), key=lambda span: span.start_time)
    assert json.loads(first.attributes["langfuse.observation.usage_details"]) == {
        "input": 10,
        "output": 5,
        "cache_read_input_tokens": 7,
        "cache_creation_input_tokens": 3,
    }
    assert first.attributes["langfuse.observation.model.name"] == load_model("mistral").model_id
    assert json.loads(first.attributes["langfuse.observation.model.parameters"]) == {"max_tokens": 8192, "temperature": 0.05}
    shown = json.loads(first.attributes["langfuse.observation.input"])
    assert shown == {"system": SYSTEM, "messages": [{"role": "user", "content": [{"text": "What is the gain?"}]}]}

    by_name = {span.name: span for span in sent if kind(span) == "tool"}
    assert set(by_name) == {SEARCH, "submit_answer"}
    search = by_name[SEARCH].attributes
    assert json.loads(search["langfuse.observation.input"]) == {"query": "output"}
    assert "10 mV per degree" in search["langfuse.observation.output"]
    assert json.loads(search["langfuse.observation.metadata.cached"]) is False
    assert json.loads(search["langfuse.observation.metadata.waited_s"]) == 0.0
    assert not [span for span in sent if level(span) == "ERROR"]


def test_parallel_tasks_do_not_mix(traced):
    tracer, spans = traced

    async def both():
        return await asyncio.gather(*(one_task(tracer, search_then_submit()) for _ in range(2)))

    states = run(both())
    sent = spans()
    assert states[0].trace_id != states[1].trace_id
    for state in states:
        mine = [span for span in sent if f"{span.context.trace_id:032x}" == state.trace_id]
        assert sorted(kind(span) for span in mine) == ["agent", "generation", "generation", "tool", "tool"]


def test_a_refused_tool_request_is_marked(traced):
    tracer, spans = traced
    general = {"status": "general_knowledge", "answer": "x", "citations": []}
    run(one_task(tracer, [use("no_such_tool", {}, "x1"), use("submit_answer", general, "a1")]))
    (marked,) = [span for span in spans() if level(span) == "ERROR"]
    assert (marked.name, kind(marked)) == ("no_such_tool", "tool")
    assert "There is no tool named" in marked.attributes["langfuse.observation.status_message"]


def test_infrastructure_is_marked_and_no_traceback_is_sent(traced):
    tracer, spans = traced
    state = run(one_task(tracer, [use(SEARCH, {"query": "q"}, "s1")], script=["This search server is switched off."]))
    sent = spans()
    assert state.stop == "infrastructure"
    marked = [span for span in sent if level(span) == "ERROR"]
    assert sorted(kind(span) for span in marked) == ["agent", "tool"]
    assert all("switched off" in span.attributes["langfuse.observation.status_message"] for span in marked)
    assert all(not span.events for span in sent)  # OpenTelemetry keeps tracebacks as span events


# Settings


@pytest.mark.parametrize("missing", NAMES)
def test_a_missing_setting_is_named(missing, monkeypatch):
    for name in NAMES:
        monkeypatch.setenv(name, "made-up-value")
    monkeypatch.setenv(missing, "")
    with pytest.raises(ValueError, match=missing) as caught:
        make_tracer(True)
    assert "made-up-value" not in str(caught.value)


@pytest.mark.parametrize(("value", "data_type"), [(True, "BOOLEAN"), (0.5, "NUMERIC"), ("wrong_answer", "CATEGORICAL")])
def test_score_types(value, data_type):
    class Client:
        def create_score(self, **fields):
            self.fields = fields

    client = Client()
    Tracer(client).score("t" * 32, "check", value, comment="why")
    expected = {"trace_id": "t" * 32, "name": "check", "value": value, "data_type": data_type, "comment": "why"}
    assert client.fields == expected


@pytest.mark.parametrize(("name", "value"), [("LANGFUSE_TRACING_ENABLED", "False"), ("OTEL_SDK_DISABLED", "true")])
def test_a_setting_that_turns_tracing_off_is_refused(name, value, monkeypatch):
    for setting in NAMES:
        monkeypatch.setenv(setting, "made-up-value")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        make_tracer(True)


def test_the_all_zero_trace_id_counts_as_none():
    """Langfuse gives it when an observation is not recorded."""

    class Observation:
        trace_id = "0" * 32

    assert Tracer(BrokenLangfuse()).trace_id(Observation()) == ""
