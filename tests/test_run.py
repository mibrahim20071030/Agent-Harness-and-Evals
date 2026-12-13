"""The batch runner, with a fake model, a fake judge and a fake search server."""

import asyncio
import hashlib
import json
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from agent import loop, tools
from agent.answer import FinalAnswer
from agent.config import load_model
from agent.loop import RunState
from agent.tools import InfraError, connect_local
from agent.tracing import Tracer
from evals import judge as judge_module
from evals import run as runner
from evals.records import load
from evals.score import Task, score, suggest_category
from tests.fakes import CountingLimiter, FakeBedrock, FakeClock, converse_response, fake_search_server, run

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
JUDGED = LOOKUP.model_copy(update={"id": "select-01", "rubric": ["Gives the gain", "Names the sensor"]})
JUDGE = replace(load_model("judge"), usd_in=4.0, usd_out=20.0, usd_cache_read=0.2, usd_cache_write=5.0)
CITED = {"status": "answered", "answer": "10 mV per degree", "citations": [{"datasheet": "LM35", "page": 4}]}
UNCITED = {"status": "general_knowledge", "answer": "Inter-Integrated Circuit", "citations": []}


def use(name, arguments, **usage):
    response = converse_response([{"toolUse": {"toolUseId": "t1", "name": name, "input": arguments}}], "tool_use")
    response["usage"].update(usage)
    return response


SEARCH = use("search_datasheets", {"query": "gain"})
SUBMIT = use("submit_answer", CITED)
GENERAL_SUBMIT = use("submit_answer", UNCITED)


def verdicts(*passed, stop_reason="end_turn", **usage):
    """A judge reply with one verdict per criterion."""
    found = [{"criterion": number, "reason": f"reason {number}", "passed": ok} for number, ok in enumerate(passed, 1)]
    response = converse_response([{"text": json.dumps({"verdicts": found})}], stop_reason, latency_ms=50)
    response["usage"].update(usage)
    return response


def throttled():
    return ClientError({"Error": {"Code": "ThrottlingException", "Message": "Too many requests"}}, "Converse")


class Connections:
    """Gives out connections to the fake server. failures: how many of the first ones fail, or a True or False for each."""

    def __init__(self, failures=0):
        self.failures = [True] * failures if isinstance(failures, int) else list(failures)
        self.asked = 0

    def __call__(self):
        self.asked += 1
        if self.failures and self.failures.pop(0):
            raise InfraError("HTTP 401")
        server, _ = fake_search_server()
        return connect_local(server)


class RecordingTracer(Tracer):
    def __init__(self):
        super().__init__(None)
        self.scores = []

    def score(self, trace_id, name, value, comment=None):
        self.scores.append((name, value))


def make_setup(*replies, **changes):
    settings = {
        "spec": load_model("ergo"),
        "mode": "local",
        "connect": Connections(),
        "bedrock": FakeBedrock(*replies),
        "limiter": CountingLimiter(),
        "tracer": Tracer(None),
    }
    return runner.Setup(**(settings | changes))


def results(tmp_path):
    return tmp_path / "runs" / "results.jsonl"


def read(tmp_path):
    return [json.loads(line) for line in results(tmp_path).read_text(encoding="utf-8").splitlines()]


def write(tmp_path, *records):
    results(tmp_path).parent.mkdir(exist_ok=True)
    results(tmp_path).write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def run_batch(tmp_path, tasks, *replies, failures=0, tracer=None, connect=None, **changes):
    """Run the tasks. Returns the records as read back from the results file."""
    setup = make_setup(*replies, connect=connect or Connections(failures), tracer=tracer or Tracer(None), **changes)
    run(runner.run_batch(tasks, setup, results(tmp_path)))
    return read(tmp_path)


def again(tmp_path, tasks, *replies, **changes):
    """Run a batch into the same file. Returns the records of this call only, and the setup."""
    setup = make_setup(*replies, **changes)
    return run(runner.run_batch(tasks, setup, results(tmp_path))), setup


def copies(task, count):
    return [task.model_copy(update={"id": f"{task.id}-{number}"}) for number in range(1, count + 1)]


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


def test_a_passing_run_with_a_rubric_is_not_counted_without_a_judge(tmp_path):
    task = LOOKUP.model_copy(update={"expected_facts": [], "rubric": ["Gives the gain"]})
    (record,) = run_batch(tmp_path, [task], SEARCH, use("submit_answer", CITED))
    assert (record["passed"], record["category"]) == (None, "not_judged")
    summary = runner.summary([record, {"category": "pass"}, {"category": "from_memory"}])
    assert "No success rate yet: 1 runs" in summary
    assert "Passed: 1. Failed: 1." in summary
    assert "Passed 1 of 2 scored runs" in runner.summary([{"category": "pass"}, {"category": "from_memory"}])

    (record,) = run_batch(tmp_path / "other", [task], use("submit_answer", CITED))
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
    assert len(run_batch(tmp_path, [GENERAL, LOOKUP], SEARCH, SUBMIT)) == 2  # the first task is not run again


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


# The record


def test_the_record_holds_every_field_of_the_contract(tmp_path):
    spec = replace(load_model("ergo"), usd_in=1.0, usd_out=3.0, usd_cache_read=0.03, usd_cache_write=1.25)
    before = datetime.now(UTC)
    (record,) = run_batch(
        tmp_path,
        [JUDGED],
        use("search_datasheets", {"query": "gain"}, cacheWriteInputTokens=1000),
        use("submit_answer", CITED, cacheReadInputTokens=2000),
        verdicts(True, True, inputTokens=100, outputTokens=10, cacheReadInputTokens=200, cacheWriteInputTokens=40),
        spec=spec,
        judge_spec=JUDGE,
    )
    names = "run_id repeat task model model_id settings mode started passed category checks total_tokens judge"
    names += " agent_cost_usd judge_cost_usd wall_s task_sha256 scored"
    assert {*names.split(), *(field.name for field in fields(RunState))} <= record.keys()

    assert (record["run_id"], record["repeat"]) == ("ergo-local-select-01-1", 1)
    assert record["settings"] == {
        "max_tokens": spec.max_tokens,
        "temperature": None,
        "effort": None,
        "extra": {},
        "max_steps": loop.MAX_STEPS,
        "max_searches": loop.MAX_SEARCHES,
        "max_tokens_per_task": loop.MAX_TOKENS_PER_TASK,
        "system_sha256": hashlib.sha256(loop.SYSTEM.encode()).hexdigest(),
    }
    assert record["settings"] == runner.settings_of(spec)
    # Two calls of 10 tokens in and 5 out: 20 * 1 + 10 * 3 + 2000 * 0.03 + 1000 * 1.25 = 1360 per million
    assert record["total_tokens"] == 3030
    assert record["agent_cost_usd"] == pytest.approx(0.00136)
    # 100 * 4 + 10 * 20 + 200 * 0.2 + 40 * 5 = 840 per million
    assert record["judge_cost_usd"] == pytest.approx(0.00084)
    assert record["judge"] == {
        "model_id": JUDGE.model_id,
        "system_sha256": hashlib.sha256(judge_module.SYSTEM.encode()).hexdigest(),
        "rubric": JUDGED.rubric,
        "passed": True,
        "verdicts": [
            {"criterion": 1, "reason": "reason 1", "passed": True},
            {"criterion": 2, "reason": "reason 2", "passed": True},
        ],
        "error": "",
        "input_tokens": 100,
        "output_tokens": 10,
        "cache_read_tokens": 200,
        "cache_write_tokens": 40,
        "ms": 50,
    }
    assert 0 <= record["wall_s"] < 30
    assert re.search(r"\.\d{6}", record["scored"])
    scored = datetime.fromisoformat(record["scored"])
    assert scored.utcoffset() == timedelta(0)
    assert before <= scored <= datetime.now(UTC)


def test_the_settings_follow_the_model():
    settings = runner.settings_of(replace(load_model("mistral"), temperature=0.05, effort="low", extra={"a": 1}))
    assert (settings["temperature"], settings["effort"], settings["extra"]) == (0.05, "low", {"a": 1})


def test_a_bug_in_one_run_is_infrastructure_and_the_batch_goes_on(tmp_path):
    first, second = run_batch(tmp_path, copies(GENERAL, 2), RuntimeError("a bug"), GENERAL_SUBMIT)
    assert (first["passed"], first["category"]) == (False, "infrastructure")
    assert "a bug" in first["infra_error"]
    assert second["passed"]


def test_a_connection_failure_still_has_a_full_record(tmp_path):
    (record,) = run_batch(tmp_path, [JUDGED], failures=1, judge_spec=JUDGE)
    assert (record["run_id"], record["repeat"], record["judge"]) == ("ergo-local-select-01-1", 1, None)
    assert (record["agent_cost_usd"], record["judge_cost_usd"], record["total_tokens"]) == (0, 0, 0)
    assert record["scored"]
    assert record["wall_s"] >= 0


def test_no_tasks_is_an_empty_batch(tmp_path):
    records, setup = again(tmp_path, [])
    assert records == []
    assert setup.connect.asked == 0


# Restart


def test_a_finished_run_is_not_run_again(tmp_path):
    saved = run_batch(tmp_path, [LOOKUP, GENERAL], SEARCH, SUBMIT, SEARCH, GENERAL_SUBMIT)
    assert [record["passed"] for record in saved] == [True, False]  # a failed run is finished too
    records, setup = again(tmp_path, [LOOKUP, GENERAL])
    assert records == []
    assert (setup.bedrock.requests, setup.connect.asked) == ([], 0)
    assert read(tmp_path) == saved


def test_a_run_whose_request_was_refused_is_not_run_again(tmp_path):
    refused = ClientError({"Error": {"Code": "ValidationException", "Message": "bad tool name"}}, "Converse")
    (record,) = run_batch(tmp_path, [GENERAL], refused)
    assert (record["stop"], record["category"]) == ("request_refused", "needs_review")
    records, setup = again(tmp_path, [GENERAL])
    assert (records, setup.bedrock.requests) == ([], [])


def test_an_infrastructure_run_is_run_again(tmp_path):
    run_batch(tmp_path, [LOOKUP, GENERAL], GENERAL_SUBMIT, failures=1)
    records, _ = again(tmp_path, [LOOKUP, GENERAL], SEARCH, SUBMIT)
    assert [(record["run_id"], record["passed"]) for record in records] == [("ergo-local-lookup-01-1", True)]
    assert len(read(tmp_path)) == 3  # the failed attempt stays in the file
    assert again(tmp_path, [LOOKUP, GENERAL])[0] == []


def test_a_run_that_waits_for_the_judge_gets_only_the_judge(tmp_path):
    (waiting,) = run_batch(tmp_path, [JUDGED], SEARCH, SUBMIT)
    assert (waiting["passed"], waiting["judge"]) == (None, None)

    tracer = RecordingTracer()
    records, setup = again(tmp_path, [JUDGED], verdicts(True, True), judge_spec=JUDGE, tracer=tracer)
    assert [request["modelId"] for request in setup.bedrock.requests] == [JUDGE.model_id]
    assert setup.connect.asked == 0
    assert tracer.scores == [("judge", True)]
    (record,) = records
    assert (record["passed"], record["category"]) == (True, "pass")
    assert read(tmp_path) == [waiting, record]
    changed = {name for name in record if record[name] != waiting[name]}
    assert changed == {"passed", "category", "judge", "judge_cost_usd", "scored"}


def test_a_run_whose_judge_failed_is_judged_again(tmp_path):
    run_batch(tmp_path, [JUDGED], SEARCH, SUBMIT, throttled(), judge_spec=JUDGE)
    (record,), setup = again(tmp_path, [JUDGED], verdicts(True, False), judge_spec=JUDGE)
    assert (record["passed"], record["category"]) == (False, "wrong_answer")
    assert len(setup.bedrock.requests) == 1


def test_every_task_gets_its_first_repeat_before_any_gets_its_second(tmp_path):
    records = run_batch(tmp_path, copies(GENERAL, 2), *[GENERAL_SUBMIT] * 4, repeats=2)
    assert [record["run_id"] for record in records] == [
        "ergo-local-nosearch-01-1-1",
        "ergo-local-nosearch-01-2-1",
        "ergo-local-nosearch-01-1-2",
        "ergo-local-nosearch-01-2-2",
    ]
    assert [record["repeat"] for record in records] == [1, 1, 2, 2]


def test_more_repeats_continue_a_batch(tmp_path):
    saved = run_batch(tmp_path, [LOOKUP, GENERAL], GENERAL_SUBMIT, failures=1)
    to_run, to_judge = runner.plan([LOOKUP, GENERAL], make_setup(repeats=3), saved)
    assert [(task.id, repeat) for task, repeat in to_run] == [
        ("lookup-01", 1),  # failed for infrastructure reasons
        ("lookup-01", 2),
        ("nosearch-01", 2),
        ("lookup-01", 3),
        ("nosearch-01", 3),
    ]
    assert to_judge == []


def test_the_plan_for_an_empty_file_is_every_run():
    to_run, to_judge = runner.plan([LOOKUP, GENERAL], make_setup(), [])
    assert (to_run, to_judge) == ([(LOOKUP, 1), (GENERAL, 1)], [])


def test_the_plan_uses_the_last_record_of_a_run(tmp_path):
    (failed,) = run_batch(tmp_path / "a", [JUDGED], failures=1)
    (waiting,) = run_batch(tmp_path / "b", [JUDGED], SEARCH, SUBMIT)
    done = {**waiting, "passed": True, "category": "pass"}
    setup = make_setup()
    assert runner.plan([JUDGED], setup, [failed, waiting]) == ([], [(JUDGED, waiting)])
    assert runner.plan([JUDGED], setup, [failed, waiting, done]) == ([], [])
    assert runner.plan([JUDGED], setup, [failed]) == ([(JUDGED, 1)], [])


def test_saved_runs_of_tasks_that_are_not_asked_for_are_ignored(tmp_path):
    saved = run_batch(tmp_path, [JUDGED], SEARCH, SUBMIT)  # waits for the judge
    assert runner.plan([GENERAL], make_setup(), saved) == ([(GENERAL, 1)], [])


def without_run_id(record):
    del record["run_id"]


def other_settings(record):
    record["settings"]["system_sha256"] = "0" * 64


def other_model_id(record):
    record["model_id"] = "another.model"


def other_prompt(record):
    record["messages"][0]["content"][0]["text"] = "What was the sensor gain?"


@pytest.mark.parametrize("change", [without_run_id, other_settings, other_model_id, other_prompt])
def test_a_file_that_does_not_fit_is_refused_before_any_call(tmp_path, change):
    (record,) = run_batch(tmp_path, [LOOKUP], SEARCH, SUBMIT)
    change(record)
    write(tmp_path, record)
    setup = make_setup(GENERAL_SUBMIT)
    with pytest.raises(ValueError, match="--out"):
        run(runner.run_batch([GENERAL, LOOKUP], setup, results(tmp_path)))
    assert (setup.bedrock.requests, setup.connect.asked) == ([], 0)
    assert read(tmp_path) == [record]


def test_an_old_record_of_another_model_is_refused_too():
    with pytest.raises(ValueError, match="--out"):
        runner.plan([GENERAL], make_setup(), [{"task": "lookup-01", "model": "mistral", "mode": "http"}])


def test_a_failed_connection_has_no_prompt_to_compare(tmp_path):
    (record,) = run_batch(tmp_path, [LOOKUP], failures=1)
    record["messages"] = []
    assert runner.plan([LOOKUP], make_setup(), [record]) == ([(LOOKUP, 1)], [])


def test_records_of_another_model_or_mode_are_left_alone(tmp_path):
    (record,) = run_batch(tmp_path, [GENERAL], GENERAL_SUBMIT)
    other = {"model_id": "another.model", "settings": {"temperature": 0.05}}
    mistral = {**record, **other, "model": "mistral", "run_id": "mistral-local-nosearch-01-1"}
    deployed = {**record, **other, "mode": "http", "run_id": "ergo-http-nosearch-01-1", "passed": None}
    write(tmp_path, mistral, deployed)
    records, _ = again(tmp_path, [GENERAL], GENERAL_SUBMIT)
    assert [record["run_id"] for record in records] == ["ergo-local-nosearch-01-1"]
    assert read(tmp_path) == [mistral, deployed, *records]


# The judge


def test_the_judge_is_not_asked_when_the_code_checks_fail(tmp_path):
    (record,), setup = again(tmp_path, [JUDGED], SUBMIT, judge_spec=JUDGE)  # an answer without a search
    assert (record["passed"], record["category"], record["judge"]) == (False, "from_memory", None)
    assert record["judge_cost_usd"] == 0.0
    assert len(setup.bedrock.requests) == 1


def test_the_judge_is_not_asked_without_a_rubric(tmp_path):
    (record,), setup = again(tmp_path, [LOOKUP], SEARCH, SUBMIT, judge_spec=JUDGE)
    assert (record["passed"], record["category"], record["judge"]) == (True, "pass", None)
    assert record["judge_cost_usd"] == 0.0
    assert len(setup.bedrock.requests) == 2


def test_without_a_judge_model_the_run_stays_not_judged(tmp_path):
    (record,), setup = again(tmp_path, [JUDGED], SEARCH, SUBMIT)
    assert (record["passed"], record["category"], record["judge"]) == (None, "not_judged", None)
    assert record["judge_cost_usd"] == 0.0
    assert len(setup.bedrock.requests) == 2


@pytest.mark.parametrize(
    ("reply", "passed", "category"),
    [(verdicts(True, True), True, "pass"), (verdicts(True, False), False, "wrong_answer")],
)
def test_the_judge_decides_a_run_that_passed_the_code_checks(tmp_path, reply, passed, category):
    tracer = RecordingTracer()
    (record,) = run_batch(tmp_path, [JUDGED], SEARCH, SUBMIT, reply, judge_spec=JUDGE, tracer=tracer)
    assert (record["passed"], record["category"], record["judge"]["passed"]) == (passed, category, passed)
    assert all(record["checks"].values())
    assert "judge" not in record["checks"]
    assert sorted(tracer.scores) == sorted([*record["checks"].items(), ("judge", passed)])


@pytest.mark.parametrize(
    ("reply", "error", "tokens"),
    [
        (verdicts(True, True, stop_reason="max_tokens"), "JudgeError: ", (10, 5)),
        (verdicts(True), "JudgeError: ", (10, 5)),
        (throttled(), "ClientError: ", (0, 0)),
        (EndpointConnectionError(endpoint_url="https://example.invalid"), "EndpointConnectionError: ", (0, 0)),
    ],
    ids=["cut off", "one verdict missing", "ClientError", "BotoCoreError"],
)
def test_a_judge_without_a_verdict_is_not_an_agent_failure(tmp_path, reply, error, tokens):
    tracer = RecordingTracer()
    (record,) = run_batch(tmp_path, [JUDGED], SEARCH, SUBMIT, reply, judge_spec=JUDGE, tracer=tracer)
    assert (record["passed"], record["category"], record["stop"]) == (None, "not_judged", "submitted")
    entry = record["judge"]
    assert entry.pop("error").startswith(error)
    assert entry == {
        "model_id": JUDGE.model_id,
        "system_sha256": hashlib.sha256(judge_module.SYSTEM.encode()).hexdigest(),
        "rubric": JUDGED.rubric,
        "passed": None,
        "verdicts": [],
        "input_tokens": tokens[0],
        "output_tokens": tokens[1],
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "ms": 50 if tokens[0] else 0,
    }
    assert record["judge_cost_usd"] == pytest.approx((tokens[0] * 4 + tokens[1] * 20) / 1e6)  # an unusable reply is paid for
    assert tracer.scores == list(record["checks"].items())


def finished_state():
    return RunState(
        stop="submitted",
        answer=FinalAnswer.model_validate(CITED),
        passages={("LM35", 4): ["10 mV per degree"]},
        calls=[{"tool": "search_datasheets", "arguments": {}, "error": None, "cached": False, "tool_s": 0.1}],
        steps=2,
        searches=1,
    )


def test_grading_gives_the_scoring_fields_and_judges_in_a_thread():
    class Bedrock(FakeBedrock):
        def converse(self, **request):
            self.thread = threading.get_ident()
            return super().converse(**request)

    bedrock = Bedrock(verdicts(True, True))
    graded = run(runner.grade(JUDGED, finished_state(), make_setup(bedrock=bedrock, judge_spec=JUDGE)))
    assert graded.keys() == {"passed", "category", "checks", "judge", "judge_cost_usd", "task_sha256", "scored"}
    assert graded["passed"] is True
    assert bedrock.thread != threading.get_ident()  # a blocking call would hold up the other runs


def test_a_saved_verdict_is_used_only_for_the_same_rubric_and_judge():
    first = run(runner.grade(JUDGED, finished_state(), make_setup(verdicts(True, False), judge_spec=JUDGE)))

    setup = make_setup(judge_spec=JUDGE)
    reused = run(runner.grade(JUDGED, finished_state(), setup, first["judge"]))
    assert setup.bedrock.requests == []
    assert {**reused, "scored": "", "judge_cost_usd": 0} == {**first, "scored": "", "judge_cost_usd": 0}
    assert reused["judge_cost_usd"] == 0  # no call was made

    for task, saved in [
        (JUDGED.model_copy(update={"rubric": ["Another", "Rubric"]}), first["judge"]),
        (JUDGED, {**first["judge"], "passed": None, "verdicts": [], "error": "JudgeError: cut off"}),
        (JUDGED, {**first["judge"], "model_id": "another.judge"}),
        (JUDGED, {**first["judge"], "system_sha256": "another prompt"}),
    ]:
        setup = make_setup(verdicts(True, True), judge_spec=JUDGE)
        graded = run(runner.grade(task, finished_state(), setup, saved))
        assert (graded["passed"], graded["judge"]["rubric"]) == (True, task.rubric)
        assert len(setup.bedrock.requests) == 1


# Reading a record back, and scoring again


@pytest.mark.parametrize(
    ("replies", "category"),
    [
        ([SEARCH, SUBMIT], "pass"),
        ([SUBMIT], "from_memory"),
        ([SEARCH, use("submit_answer", {**CITED, "citations": [{"datasheet": "ESP32", "page": 9}]})], "wrong_citation"),
        ([converse_response([{"text": "10 mV"}])], "format_error"),
        ([SEARCH, throttled()], "infrastructure"),
    ],
    ids=["pass", "from memory", "wrong citation", "no answer", "infrastructure"],
)
def test_a_record_read_back_is_graded_the_same(tmp_path, replies, category):
    (record,) = run_batch(tmp_path, [LOOKUP], *replies)
    assert record["category"] == category
    state = runner.state_of(record)
    assert isinstance(state, RunState)
    assert score(LOOKUP, state) == record["checks"]
    if category != "pass":
        assert suggest_category(LOOKUP, state) == category
    assert state.total_tokens == record["total_tokens"]
    assert state.answer is None or isinstance(state.answer, FinalAnswer)
    assert (state.answer and state.answer.model_dump()) == record["answer"]
    assert [[*page, texts] for page, texts in state.passages.items()] == record["passages"]
    for field in fields(RunState):
        if field.name not in ("answer", "passages"):
            assert getattr(state, field.name) == record[field.name]


def rescore(tmp_path, tasks, *replies, **changes):
    """Score again. Returns the records given back and the setup."""
    setup = make_setup(*replies, **changes)
    return run(runner.rescore(tasks, setup, results(tmp_path))), setup


def test_a_corrected_fact_changes_the_result_without_a_new_run(tmp_path):
    wrong = LOOKUP.model_copy(update={"expected_facts": [["20 mV"]]})
    before, other = run_batch(tmp_path, [wrong, GENERAL], SEARCH, SUBMIT, GENERAL_SUBMIT)
    assert before["passed"] is False

    tracer = RecordingTracer()
    records, setup = rescore(tmp_path, [LOOKUP, GENERAL], tracer=tracer)
    (after,) = records  # GENERAL did not change
    assert (after["run_id"], after["passed"], after["category"]) == (before["run_id"], True, "pass")
    assert (setup.bedrock.requests, setup.connect.asked, tracer.scores) == ([], 0, [])
    assert read(tmp_path) == [before, other, after]
    assert {name for name in after if after[name] != before[name]} == {"passed", "category", "checks", "task_sha256", "scored"}
    assert load(results(tmp_path))[-1] == after

    assert rescore(tmp_path, [LOOKUP, GENERAL])[0] == []
    assert len(read(tmp_path)) == 3


def test_rescoring_uses_the_saved_verdict_until_the_rubric_changes(tmp_path):
    (first,) = run_batch(tmp_path, [JUDGED], SEARCH, SUBMIT, verdicts(True, True), judge_spec=JUDGE)
    records, setup = rescore(tmp_path, [JUDGED], judge_spec=JUDGE)
    assert (records, setup.bedrock.requests) == ([], [])
    assert len(read(tmp_path)) == 1

    changed = JUDGED.model_copy(update={"rubric": ["Gives the gain with its unit"]})
    (record,), setup = rescore(tmp_path, [changed], verdicts(False), judge_spec=JUDGE)
    assert [request["modelId"] for request in setup.bedrock.requests] == [JUDGE.model_id]
    assert (record["passed"], record["category"]) == (False, "wrong_answer")
    assert record["judge"]["rubric"] == changed.rubric
    assert record["judge_cost_usd"] == pytest.approx(2 * first["judge_cost_usd"])  # both calls were paid for
    assert len(read(tmp_path)) == 2


def test_rescoring_leaves_other_records_alone(tmp_path):
    wrong = LOOKUP.model_copy(update={"expected_facts": [["20 mV"]]})
    record, failed = run_batch(tmp_path, [wrong, GENERAL], SEARCH, SUBMIT, failures=[False, True])
    mistral = {**record, "model": "mistral", "run_id": "mistral-local-lookup-01-1"}
    deployed = {**record, "mode": "http", "run_id": "ergo-http-lookup-01-1"}
    not_asked = {**record, "task": "lookup-99", "run_id": "ergo-local-lookup-99-1"}
    write(tmp_path, failed, mistral, deployed, not_asked)
    records, setup = rescore(tmp_path, [LOOKUP, GENERAL])
    assert (records, setup.bedrock.requests) == ([], [])
    assert read(tmp_path) == [failed, mistral, deployed, not_asked]


def test_rescoring_accepts_other_settings_but_not_another_prompt(tmp_path):
    wrong = LOOKUP.model_copy(update={"expected_facts": [["20 mV"]]})
    (record,) = run_batch(tmp_path, [wrong], SEARCH, SUBMIT)
    other_settings(record)
    write(tmp_path, record)
    (after,), _ = rescore(tmp_path, [LOOKUP])
    assert after["passed"] is True
    assert after["settings"] == record["settings"]
    with pytest.raises(ValueError):
        rescore(tmp_path, [LOOKUP.model_copy(update={"prompt": "Another question?"})])


# Runs at the same time


def test_three_runs_go_at_the_same_time_and_never_more(tmp_path):
    together = threading.Barrier(3, timeout=10)  # breaks, and fails the runs, unless three wait at once

    class Bedrock:
        def converse(self, **request):
            if len(request["messages"]) > 1:
                return SUBMIT
            together.wait()
            return SEARCH

    open_now = most_open = 0

    @asynccontextmanager
    async def connect():
        nonlocal open_now, most_open
        open_now += 1
        most_open = max(most_open, open_now)
        try:
            async with Connections()() as mcp:
                yield mcp
        finally:
            open_now -= 1

    tasks = copies(LOOKUP, 6)
    records, setup = again(tmp_path, tasks, bedrock=Bedrock(), connect=connect, parallel=3)
    assert [record["infra_error"] for record in records] == [""] * 6
    assert most_open == 3
    assert read(tmp_path) == records  # every line is complete, in the order the runs finished
    assert {record["task"] for record in records} == {task.id for task in tasks}
    assert all(record["passed"] for record in records)
    assert setup.limiter.calls == 6  # one search per run, all through the same limiter


def test_three_infrastructure_failures_in_a_row_stop_the_batch(tmp_path, capsys):
    assert runner.MAX_INFRA_IN_A_ROW == 3
    records, setup = again(tmp_path, copies(GENERAL, 5), connect=Connections(5))
    assert [record["category"] for record in records] == ["infrastructure"] * 3
    assert read(tmp_path) == records
    assert (setup.connect.asked, setup.bedrock.requests) == (3, [])
    assert capsys.readouterr().out


def test_a_success_in_between_resets_the_count(tmp_path):
    failures = [True, True, False, True, True, False, True]
    records, _ = again(tmp_path, copies(GENERAL, 7), GENERAL_SUBMIT, GENERAL_SUBMIT, connect=Connections(failures))
    assert [record["category"] == "infrastructure" for record in records] == failures


def test_a_run_in_progress_is_finished_and_saved_when_the_batch_stops(tmp_path):
    asked = 0

    @asynccontextmanager
    async def connect():
        nonlocal asked
        asked += 1
        if asked > 1:
            raise InfraError("HTTP 401")
        while not results(tmp_path).is_file() or len(read(tmp_path)) < 3:  # until three others have failed
            await asyncio.sleep(0.01)
        async with Connections()() as mcp:
            yield mcp

    records, _ = again(tmp_path, copies(GENERAL, 7), GENERAL_SUBMIT, connect=connect, parallel=2)
    assert [record["category"] for record in records] == ["infrastructure"] * 3 + ["pass"]
    assert read(tmp_path) == records
    assert asked == 4


# The deployed server


class Deployed:
    """Replaces the login and the connection to the deployed server."""

    def __init__(self, monkeypatch, *errors):
        self.clock = FakeClock()
        self.errors = list(errors)
        self.asked_for = []  # the min_left_s of each token request
        self.connected = []  # (url, token, time)
        self.overlapped = False
        self._asking = threading.Lock()
        self._second = threading.Event()
        monkeypatch.setattr(tools, "_now", self.clock.time)
        monkeypatch.setattr(tools, "_sleep", self.clock.sleep)
        monkeypatch.setattr(runner, "get_access_token", self.get_access_token)
        monkeypatch.setattr(runner, "connect_http", self.connect_http)

    def get_access_token(self, min_left_s=120):
        self.asked_for.append(min_left_s)
        number = len(self.asked_for)
        if not self._asking.acquire(blocking=False):
            self.overlapped = True
            self._second.set()
            return "overlapped"
        try:
            self._second.wait(0.2)  # gives another task the time to get in, if nothing stops it
            if self.errors:
                raise self.errors.pop(0)
            return f"token-{number}"
        finally:
            self._asking.release()

    @asynccontextmanager
    async def connect_http(self, url, token):
        self.connected.append((url, token, self.clock.now))
        yield "client"


async def use_connection(connect):
    async with connect() as mcp:
        return mcp


def test_deployed_connections_take_turns(monkeypatch):
    deployed = Deployed(monkeypatch)
    connect = runner.http_connect("https://example.invalid/mcp")

    async def both():
        return await asyncio.gather(use_connection(connect), use_connection(connect))

    assert run(both()) == ["client", "client"]
    assert not deployed.overlapped
    assert deployed.asked_for == [runner.TOKEN_MIN_LEFT_S] * 2
    assert [(url, token) for url, token, _ in deployed.connected] == [
        ("https://example.invalid/mcp", "token-1"),
        ("https://example.invalid/mcp", "token-2"),
    ]
    assert runner.CONNECT_INTERVAL_S == 5
    assert deployed.connected[1][2] - deployed.connected[0][2] >= runner.CONNECT_INTERVAL_S


def test_a_failed_login_does_not_block_the_next_connection(monkeypatch):
    deployed = Deployed(monkeypatch, RuntimeError("login failed"))
    connect = runner.http_connect("https://example.invalid/mcp")

    async def both():
        return await asyncio.gather(use_connection(connect), use_connection(connect), return_exceptions=True)

    first, second = run(both())
    assert isinstance(first, RuntimeError)
    assert second == "client"
    assert len(deployed.connected) == 1
