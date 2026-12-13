"""The basic batch runner, with a fake model and a fake search server."""

import json
from contextlib import asynccontextmanager

import pytest

from agent.config import load_model
from agent.tools import InfraError, connect_local
from agent.tracing import Tracer
from evals import run as runner
from evals.score import Task
from tests.fakes import CountingLimiter, FakeBedrock, converse_response, fake_search_server, run

LOOKUP = Task(
    id="lookup-01",
    category="lookup",
    prompt="What is the sensor gain?",
    expected_status="answered",
    should_search=True,
    expected_pages=[[("LM35", 4)]],
    expected_facts=[["10 mV"]],
)
GENERAL = Task(
    id="nosearch-01",
    category="no_search",
    prompt="What does I2C stand for?",
    expected_status="general_knowledge",
    should_search=False,
    expected_facts=[["inter-integrated circuit"]],
)
CITED = {"status": "answered", "answer": "10 mV per degree", "citations": [{"datasheet": "LM35", "page": 4}]}
UNCITED = {"status": "general_knowledge", "answer": "Inter-Integrated Circuit", "citations": []}


def use(name, arguments):
    return converse_response([{"toolUse": {"toolUseId": "t1", "name": name, "input": arguments}}], "tool_use")


SEARCH = use("search_datasheets", {"query": "gain"})


class Connections:
    """Gives out connections to the fake server. The first ones can fail."""

    def __init__(self, failures=0):
        self.failures = failures

    def __call__(self):
        if self.failures:
            self.failures -= 1
            raise InfraError("HTTP 401")
        server, _ = fake_search_server()
        return connect_local(server)


class RecordingTracer(Tracer):
    def __init__(self):
        super().__init__(None)
        self.scores = []

    def score(self, trace_id, name, value, comment=None):
        self.scores.append((name, value))


def run_batch(tmp_path, tasks, *replies, failures=0, tracer=None, connect=None):
    """Run the tasks. Returns the records as read back from the results file."""
    out = tmp_path / "runs" / "results.jsonl"
    setup = runner.Setup(
        spec=load_model("ergo"),
        mode="local",
        connect=connect or Connections(failures),
        bedrock=FakeBedrock(*replies),
        limiter=CountingLimiter(),
        tracer=tracer or Tracer(None),
    )
    run(runner.run_batch(tasks, setup, out))
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def test_a_full_record_is_saved(tmp_path):
    tracer = RecordingTracer()
    (record,) = run_batch(tmp_path, [LOOKUP], SEARCH, use("submit_answer", CITED), tracer=tracer)

    assert (record["task"], record["model"], record["mode"]) == ("lookup-01", "ergo", "local")
    assert record["model_id"] == load_model("ergo").model_id
    assert (record["passed"], record["category"], record["stop"]) == (True, "pass", "submitted")
    assert (record["steps"], record["searches"], record["total_tokens"]) == (2, 1, 30)
    assert record["answer"] == CITED
    assert record["passages"] == [["LM35", 4, ["10 mV per degree"]]]
    assert len(record["messages"]) == 4
    assert tracer.scores == list(record["checks"].items())


def test_a_failed_run_gets_a_category(tmp_path):
    (record,) = run_batch(tmp_path, [LOOKUP], use("submit_answer", CITED))
    assert (record["passed"], record["category"]) == (False, "from_memory")


def test_a_connection_failure_is_infrastructure_and_the_batch_goes_on(tmp_path):
    tracer = RecordingTracer()
    first, second = run_batch(tmp_path, [LOOKUP, GENERAL], use("submit_answer", UNCITED), failures=1, tracer=tracer)
    assert (first["passed"], first["category"], first["stop"]) == (False, "infrastructure", "infrastructure")
    assert "HTTP 401" in first["infra_error"]
    assert second["passed"]
    assert len(tracer.scores) == 6  # the second run only: the first says nothing about the agent


def test_a_passing_run_with_a_rubric_is_not_counted_before_the_judge_exists(tmp_path):
    task = LOOKUP.model_copy(update={"expected_facts": [], "rubric": ["Gives the gain"]})
    (record,) = run_batch(tmp_path, [task], SEARCH, use("submit_answer", CITED))
    assert (record["passed"], record["category"]) == (None, "not_judged")
    summary = runner.summary([record, {"category": "pass"}, {"category": "from_memory"}])
    assert "No success rate yet: 1 runs" in summary
    assert "Passed: 1. Failed the code checks: 1." in summary
    assert "Passed 1 of 2 scored runs" in runner.summary([{"category": "pass"}, {"category": "from_memory"}])

    (_, record) = run_batch(tmp_path, [task], use("submit_answer", CITED))
    assert (record["passed"], record["category"]) == (False, "from_memory")  # the code checks already failed


def test_a_failure_while_disconnecting_keeps_the_finished_run(tmp_path):
    @asynccontextmanager
    async def breaks_at_the_end():
        async with Connections()() as mcp:
            yield mcp
        raise InfraError("dropped")

    (record,) = run_batch(tmp_path, [GENERAL], use("submit_answer", UNCITED), connect=breaks_at_the_end)
    assert (record["passed"], record["steps"], record["answer"]) == (True, 1, UNCITED)


def test_a_locked_results_file_does_not_lose_the_record(tmp_path):
    out = tmp_path / "results.jsonl"
    out.mkdir()  # cannot be opened as a file
    runner.save({"task": "lookup-01"}, out)
    (other,) = tmp_path.glob("results-*.jsonl")
    assert json.loads(other.read_text(encoding="utf-8")) == {"task": "lookup-01"}


def test_the_model_setting_is_used(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "mistral")
    assert runner.agent_model(None).name == "mistral"
    assert runner.agent_model("ergo").name == "ergo"
    monkeypatch.setenv("AGENT_MODEL", "judge")
    with pytest.raises(ValueError, match="judge"):
        runner.agent_model(None)


def test_results_are_added_to_the_file(tmp_path):
    assert len(run_batch(tmp_path, [GENERAL], use("submit_answer", UNCITED))) == 1
    assert len(run_batch(tmp_path, [GENERAL], use("submit_answer", UNCITED))) == 2


def test_datasheet_names_are_checked_against_the_server():
    run(runner.check_names([LOOKUP, GENERAL], Connections()))
    for name in ("LM-35", "all"):
        wrong = LOOKUP.model_copy(update={"expected_pages": [{(name, 4)}]})
        with pytest.raises(ValueError, match=f"lookup-01: {name}"):
            run(runner.check_names([wrong], Connections()))


@pytest.mark.parametrize(("typed", "agreed"), [("yes", True), ("", False), ("y", False)])
def test_nothing_is_confirmed_without_yes(monkeypatch, typed, agreed):
    monkeypatch.setattr("builtins.input", lambda _: typed)
    assert runner.confirmed() is agreed


def test_no_terminal_counts_as_no(monkeypatch):
    def closed(_):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)
    assert runner.confirmed() is False
