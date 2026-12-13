"""The report, from hand-made records with hand-worked numbers."""

import json
import re
import subprocess
import sys

import pytest

from agent.config import ROOT
from evals.records import reviews_path, run_id
from evals.report import summarize, to_markdown
from evals.score import Task, task_sha256

LOOKUP = Task(
    id="lookup-01",
    category="lookup",
    prompt="SECRET-PROMPT What is the gain?",
    expected_status="answered",
    should_search=True,
    expected_pages=[[("LM35", 4)]],
    expected_facts=[["SECRET-FACT"]],
)
MULTI = LOOKUP.model_copy(update={"id": "multi-01", "category": "multi_step", "rubric": ["SECRET-RUBRIC"]})
GENERAL = Task(
    id="nosearch-01",
    category="no_search",
    prompt="SECRET-PROMPT What does I2C stand for?",
    expected_status="general_knowledge",
    should_search=False,
    expected_facts=[["SECRET-FACT"]],
)
TASKS = [LOOKUP, MULTI, GENERAL]
TASK_HASHES = {task.id: task_sha256(task) for task in TASKS}
SETTINGS = {
    "max_tokens": 8192,
    "temperature": None,
    "effort": None,
    "extra": {},
    "max_steps": 8,
    "max_searches": 6,
    "max_tokens_per_task": 150_000,
    "system_sha256": "a" * 64,
}


def call(tool_s=0.0, tool="search_datasheets", cached=False, error=None):
    return {"tool": tool, "arguments": {"query": "SECRET-QUERY"}, "error": error, "cached": cached, "tool_s": tool_s}


def record(task="lookup-01", repeat=1, model="ergo", mode="local", passed=True, category="pass", **fields):
    """One record as evals/run.py saves it. Every text that must stay out of the report holds SECRET."""
    steps, tokens = fields.pop("steps", 2), fields.pop("tokens", 100)
    return {
        "run_id": run_id(model, mode, task, repeat),
        "repeat": repeat,
        "task": task,
        "model": model,
        "model_id": f"id.{model}",
        "settings": SETTINGS,
        "mode": mode,
        "started": "2026-12-13T10:00:00+00:00",
        "scored": "2026-12-13T10:00:00.000000+00:00",
        "task_sha256": TASK_HASHES.get(task, ""),
        "passed": passed,
        "category": category,
        "checks": {"submitted": True},
        "judge": {
            "model_id": "id.judge",
            "system_sha256": "b" * 64,
            "rubric": ["SECRET-RUBRIC"],
            "passed": passed,
            "verdicts": [{"criterion": 1, "reason": "SECRET-REASON", "passed": bool(passed)}],
            "error": "SECRET-JUDGE-ERROR",
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "ms": 50,
        },
        "agent_cost_usd": 0.01,
        "judge_cost_usd": 0.001,
        "wall_s": 3.0,
        "stop": "submitted",
        "problems": [],
        "messages": [{"role": "user", "content": [{"text": "SECRET-PROMPT"}]}],
        "calls": [call(), call(tool="submit_answer")],
        "steps": steps,
        "searches": 1,
        "tool_errors": 0,
        "input_tokens": tokens,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "total_tokens": tokens,
        "model_ms": 100,
        "tool_s": 0.0,
        "waited_s": 0.0,
        "infra_error": "",
        "trace_id": "",
        "answer": {"status": "answered", "answer": "SECRET-ANSWER", "citations": [{"datasheet": "LM35", "page": 4}]},
        "passages": [["LM35", 4, ["SECRET-PASSAGE"]]],
        **fields,
    }


def failed(task="lookup-01", category="wrong_answer", **fields):
    return record(task, passed=False, category=category, **fields)


def infrastructure(task="lookup-01", **fields):
    lost = {"stop": "infrastructure", "answer": None, "judge": None, "infra_error": "SECRET-INFRA-ERROR"}
    return failed(task, "infrastructure", **(lost | fields))


def review(name, category, note="Read the trace."):
    return {name: {"run_id": name, "category": category, "note": note}}


def one(records, reviews=None, tasks=TASKS):
    """The summary of records that all belong to one model and mode."""
    (summary,) = summarize(records, reviews or {}, tasks)
    return summary


def full_set():
    """3 tasks with 2 repeats each: 5 of 6 pass. The first run failed twice for infrastructure reasons before it passed."""
    return [
        infrastructure(agent_cost_usd=0.5, judge_cost_usd=0.5, steps=7, tokens=9999),
        infrastructure(agent_cost_usd=0.5, judge_cost_usd=0.5, steps=7, tokens=9999),
        record("lookup-01", 1, steps=3, tokens=500, agent_cost_usd=0.01, judge_cost_usd=0.001),
        record("multi-01", 1, steps=8, tokens=2000, agent_cost_usd=0.02, judge_cost_usd=0.002),
        record("nosearch-01", 1, steps=1, tokens=100, agent_cost_usd=0.03, judge_cost_usd=0.0),
        record("lookup-01", 2, steps=2, tokens=300, agent_cost_usd=0.04, judge_cost_usd=0.001),
        failed("multi-01", "under_search", repeat=2, steps=4, tokens=1000, agent_cost_usd=0.05, judge_cost_usd=0.003),
        record("nosearch-01", 2, steps=1, tokens=200, agent_cost_usd=0.06, judge_cost_usd=0.0),
    ]


# The numbers


def test_the_numbers_of_a_complete_set():
    summary = one(full_set())
    assert (summary["model"], summary["mode"], summary["model_id"]) == ("ergo", "local", "id.ergo")
    assert summary["settings"] == SETTINGS
    assert (summary["repeats"], summary["expected"], summary["finished"], summary["passed"]) == (2, 6, 6, 5)
    assert (summary["missing"], summary["not_judged"], summary["eval_errors"]) == ([], [], [])
    assert summary["success_rate"] == pytest.approx(5 / 6)
    assert summary["tasks_always_passed"] == 2
    categories = {name: tuple(summary["by_task_category"][name]) for name in ("lookup", "multi_step", "no_search")}
    assert categories == {"lookup": (2, 2), "multi_step": (1, 2), "no_search": (2, 2)}
    assert summary["failures"] == {"under_search": 1}
    assert [tuple(entry) for entry in summary["failed_runs"]] == [("ergo-local-multi-01-2", "under_search")]
    assert summary["median_steps"] == 2.5  # 1 1 2 3 4 8
    assert summary["median_tokens"] == 400  # 100 200 300 500 1000 2000
    assert summary["agent_cost_usd"] == pytest.approx(0.21)
    assert summary["judge_cost_usd"] == pytest.approx(0.007)
    assert summary["agent_cost_per_run"] == pytest.approx(0.035)
    assert summary["infrastructure"] == 2


def test_a_complete_set_has_a_percentage():
    markdown = to_markdown(summarize(full_set(), {}, TASKS), {})
    assert re.search(r"\b83(\.\d+)? ?%", markdown)
    assert "not complete" not in markdown.lower()


def test_one_run():
    summary = one([record(steps=3, tokens=700)], tasks=[LOOKUP])
    assert (summary["repeats"], summary["expected"], summary["finished"], summary["passed"]) == (1, 1, 1, 1)
    assert (summary["success_rate"], summary["tasks_always_passed"]) == (1.0, 1)
    assert (summary["median_steps"], summary["median_tokens"]) == (3, 700)
    assert (summary["failures"], summary["failed_runs"], summary["infrastructure"]) == ({}, [], 0)


def test_a_rate_of_zero_is_a_rate():
    summary = one([failed()], tasks=[LOOKUP])
    assert (summary["success_rate"], summary["tasks_always_passed"]) == (0.0, 0)
    assert re.search(r"\b0(\.0+)? ?%", to_markdown([summary], {}))


def test_no_records():
    assert summarize([], {}, TASKS) == []
    assert "%" not in to_markdown([], {})


def test_nothing_finished():
    summary = one([infrastructure()], tasks=[LOOKUP])
    assert (summary["finished"], summary["passed"], summary["infrastructure"]) == (0, 0, 1)
    assert summary["missing"] == ["ergo-local-lookup-01-1"]
    for name in ("success_rate", "tasks_always_passed", "median_steps", "median_tokens", "agent_cost_per_run", "search_s"):
        assert summary[name] is None, name
    assert (summary["agent_cost_usd"], summary["judge_cost_usd"]) == (0, 0)
    assert "%" not in to_markdown([summary], {})


# No rate for a set that is not complete


NOT_JUDGED = record("multi-01", passed=None, category="not_judged")


@pytest.mark.parametrize(
    ("last", "reviews", "field"),
    [
        ([], {}, "missing"),
        ([infrastructure("multi-01")], {}, "missing"),
        ([NOT_JUDGED], {}, "not_judged"),
        ([failed("multi-01")], review("ergo-local-multi-01-1", "eval_error"), "eval_errors"),
    ],
    ids=["no record", "only infrastructure", "not judged", "eval_error"],
)
def test_there_is_no_rate_while_a_run_is_undecided(last, reviews, field):
    summary = one([record("lookup-01"), record("nosearch-01"), *last], reviews)
    undecided = {name: summary[name] for name in ("missing", "not_judged", "eval_errors")}
    assert undecided == {"missing": [], "not_judged": [], "eval_errors": [], field: ["ergo-local-multi-01-1"]}
    assert (summary["success_rate"], summary["tasks_always_passed"]) == (None, None)
    markdown = to_markdown([summary], reviews)
    assert "not complete" in markdown.lower()
    assert "%" not in markdown


def test_a_run_that_is_not_judged_is_not_finished():
    summary = one([record("lookup-01"), record("nosearch-01"), NOT_JUDGED])
    assert (summary["finished"], summary["passed"], summary["failures"]) == (2, 2, {})


def test_a_missing_repeat_is_found():
    summary = one([record("lookup-01", 1), record("lookup-01", 3)], tasks=[LOOKUP])
    assert (summary["repeats"], summary["expected"], summary["missing"]) == (3, 3, ["ergo-local-lookup-01-2"])


def test_one_model_that_is_not_complete_does_not_take_the_rate_of_the_other():
    complete, partial = summarize([record(), infrastructure(model="mistral")], {}, [LOOKUP])
    assert (complete["success_rate"], partial["success_rate"]) == (1.0, None)
    markdown = to_markdown([complete, partial], {})
    assert re.search(r"\b100(\.0+)? ?%", markdown)
    assert "not complete" in markdown.lower()


# Reviews


def test_retrieval_or_data_counts_as_not_passed():
    records = [record("lookup-01"), record("nosearch-01"), failed("multi-01", "needs_review")]
    summary = one(records, review("ergo-local-multi-01-1", "retrieval_or_data"))
    assert (summary["finished"], summary["passed"]) == (3, 2)
    assert summary["success_rate"] == pytest.approx(2 / 3)
    assert summary["failures"] == {"retrieval_or_data": 1}


def test_a_review_replaces_the_suggested_category():
    records = [failed("lookup-01", "needs_review"), failed("multi-01", "needs_review"), failed("nosearch-01", "over_search")]
    summary = one(records, review("ergo-local-lookup-01-1", "ignored_error"))
    assert summary["failures"] == {"ignored_error": 1, "needs_review": 1, "over_search": 1}
    assert sorted(tuple(entry) for entry in summary["failed_runs"]) == [
        ("ergo-local-lookup-01-1", "ignored_error"),
        ("ergo-local-multi-01-1", "needs_review"),
        ("ergo-local-nosearch-01-1", "over_search"),
    ]
    assert summary["needs_review"] == ["ergo-local-multi-01-1"]
    assert summary["success_rate"] == 0.0  # a run that needs a review is still a decided one
    assert "ergo-local-multi-01-1" in to_markdown([summary], {})


def test_a_review_of_a_run_that_passed_is_ignored():
    summary = one([record()], review("ergo-local-lookup-01-1", "eval_error"), tasks=[LOOKUP])
    assert (summary["passed"], summary["success_rate"]) == (1, 1.0)
    assert (summary["failures"], summary["eval_errors"], summary["failed_runs"]) == ({}, [], [])


# Several lines, models and modes


def test_the_last_line_of_a_run_counts():
    first = failed(agent_cost_usd=0.02, steps=5)
    again = record(agent_cost_usd=0.02, steps=5)
    summary = one([first, again], tasks=[LOOKUP])
    assert (summary["finished"], summary["passed"], summary["failures"]) == (1, 1, {})
    assert summary["agent_cost_usd"] == pytest.approx(0.02)
    summary = one([again, first], tasks=[LOOKUP])
    assert (summary["finished"], summary["passed"]) == (1, 0)


def test_local_and_deployed_runs_are_kept_apart():
    runs = [("ergo", "http"), ("mistral", "local"), ("ergo", "local"), ("mistral", "http")]
    summaries = summarize([record(model=model, mode=mode) for model, mode in runs], {}, [LOOKUP])
    assert [(summary["model"], summary["mode"]) for summary in summaries] == [
        ("ergo", "local"),
        ("mistral", "local"),
        ("ergo", "http"),
        ("mistral", "http"),
    ]
    assert [summary["finished"] for summary in summaries] == [1, 1, 1, 1]


def without_run_id():
    old = record("multi-01")
    del old["run_id"]
    return old


@pytest.mark.parametrize(
    "bad",
    [
        record("multi-01", settings={**SETTINGS, "temperature": 0.05}),
        record("multi-01", model_id="another.model"),
        without_run_id(),
        record("unknown-01"),
    ],
    ids=["settings", "model ID", "no run_id", "unknown task"],
)
def test_records_that_do_not_fit_together_are_refused(bad):
    with pytest.raises(ValueError):
        summarize([record(), bad], {}, TASKS)


def test_two_models_may_have_different_settings():
    records = [record(), record(model="mistral", settings={**SETTINGS, "temperature": 0.05})]
    assert len(summarize(records, {}, [LOOKUP])) == 2


@pytest.mark.parametrize("name", ["system_sha256", "max_steps", "max_searches", "max_tokens_per_task"])
def test_models_with_other_instructions_or_limits_are_not_compared(name):
    records = [record(), record(model="mistral", settings={**SETTINGS, name: 1})]
    with pytest.raises(ValueError, match=name):
        summarize(records, {}, [LOOKUP])


def test_runs_scored_with_an_older_task_are_refused():
    changed = LOOKUP.model_copy(update={"expected_facts": [["Another fact"]]})
    with pytest.raises(ValueError, match="--rescore"):
        summarize([record()], {}, [changed])
    old = record(task_sha256="old", scored="2026-12-13T09:00:00.000000+00:00")
    assert one([old, record()], tasks=[LOOKUP])["finished"] == 1  # it was scored again since


@pytest.mark.parametrize("name", ["model_id", "system_sha256"])
def test_verdicts_of_different_judges_are_refused(name):
    other = record(model="mistral")
    other["judge"] = {**other["judge"], name: "other"}
    with pytest.raises(ValueError, match="judge"):
        summarize([record(), other], {}, [LOOKUP])


def test_failures_that_wait_for_a_review_are_not_called_none():
    assert "None so far" in to_markdown(summarize([failed(category="needs_review")], {}, [LOOKUP]), {})


# Search times


def test_search_times_come_from_uncached_deployed_searches_that_worked():
    calls = [call(2.0), call(0.0, cached=True), call(50.0, error="SECRET-TOOL-ERROR"), call(0.0, tool="submit_answer")]
    records = [
        record(mode="http", calls=calls),
        record("multi-01", mode="http", calls=[call(9.0), call(4.0)]),
        infrastructure("nosearch-01", mode="http", calls=[call(70.0)]),
    ]
    assert one(records)["search_s"] == {"count": 3, "median": 4.0, "max": 9.0}
    records[1]["calls"] = [call(5.0)]
    assert one(records)["search_s"] == {"count": 2, "median": 3.5, "max": 5.0}


def test_there_are_no_search_times_without_such_a_search():
    assert one([record(calls=[call(2.0)])], tasks=[LOOKUP])["search_s"] is None  # local
    calls = [call(0.0, cached=True), call(0.0, tool="submit_answer")]
    assert one([record(mode="http", calls=calls)], tasks=[LOOKUP])["search_s"] is None


# The Markdown


def test_the_report_holds_notes_but_no_private_text():
    records = [
        failed("lookup-01", calls=[call(1.0, error="SECRET-TOOL-ERROR")]),
        failed("multi-01", "needs_review"),
        infrastructure("nosearch-01"),
        record("lookup-01", mode="http", calls=[call(1.5)]),
        record("multi-01", mode="http", passed=None, category="not_judged"),
        failed("nosearch-01", "needs_review", mode="http", stop="request_refused", infra_error="SECRET-INFRA-ERROR"),
    ]
    reviews = review("ergo-local-lookup-01-1", "wrong_answer", "Gave the gain of the wrong part.")
    markdown = to_markdown(summarize(records, reviews, TASKS), reviews)
    assert "Gave the gain of the wrong part." in markdown
    assert "SECRET" not in markdown


def test_a_bar_in_a_note_does_not_break_the_table():
    reviews = review("ergo-local-lookup-01-1", "under_search", "Searched gain | never searched range")
    markdown = to_markdown(summarize([failed()], reviews, [LOOKUP]), reviews)
    assert "Searched gain" in markdown
    assert "never searched range" in markdown
    tables = re.findall(r"(?:^\|.*\n?)+", markdown, re.MULTILINE)
    assert tables
    for table in tables:
        assert len({len(re.findall(r"(?<!\\)\|", row)) for row in table.splitlines()}) == 1, table


def test_the_report_says_how_the_numbers_were_made():
    records = [
        record(),
        record(mode="http", calls=[call(1.5)]),
        record(model="mistral", settings={**SETTINGS, "temperature": 0.05}),
    ]
    markdown = " ".join(to_markdown(summarize(records, {}, [LOOKUP]), {}).split())
    for words in ("system prompt", "these same tasks|these tasks|same tasks", "unseen"):  # the prompt was tuned on them
        assert re.search(words, markdown, re.IGNORECASE), words
    for words in ("Aurora", "cache", "deployed", "uncached", "embedding", "model default", r"0\.05"):
        assert re.search(words, markdown, re.IGNORECASE), words


# The command line


def write_lines(path, *entries):
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")


def report(*arguments):
    command = [sys.executable, "-m", "evals.report", *map(str, arguments)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, timeout=60, check=False)


def test_the_command_line_writes_the_report(tmp_path):
    tasks, first, second, out = (tmp_path / name for name in ("tasks.jsonl", "a.jsonl", "b.jsonl", "RESULTS.md"))
    tasks.write_text(LOOKUP.model_dump_json() + "\n", encoding="utf-8")
    write_lines(first, failed(category="needs_review"))
    write_lines(second, failed(model="mistral"))
    note = "Read 10 µV as 10 Ω."  # characters a Windows console cannot always print
    write_lines(reviews_path(first), *review("ergo-local-lookup-01-1", "wrong_answer", note).values())
    write_lines(reviews_path(second), *review("mistral-local-lookup-01-1", "loop", "Asked twice.").values())

    done = report(first, second, "--tasks", tasks, "--write", out)
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    for markdown in (out.read_text(encoding="utf-8"), done.stdout.decode("utf-8")):
        assert note in markdown
        assert "Asked twice." in markdown
        assert "SECRET" not in markdown


def test_a_run_in_two_files_is_refused(tmp_path):
    tasks, first, second = (tmp_path / name for name in ("tasks.jsonl", "a.jsonl", "b.jsonl"))
    tasks.write_text(LOOKUP.model_dump_json() + "\n", encoding="utf-8")
    write_lines(first, record())
    write_lines(second, record())
    done = report(first, second, "--tasks", tasks)
    assert done.returncode != 0
    assert b"ergo-local-lookup-01-1" in done.stderr


def test_without_write_the_report_is_only_printed(tmp_path):
    tasks, results = tmp_path / "tasks.jsonl", tmp_path / "results.jsonl"
    tasks.write_text(LOOKUP.model_dump_json() + "\n", encoding="utf-8")
    write_lines(results, record())
    done = report(results, "--tasks", tasks)
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert "ergo" in done.stdout.decode("utf-8")
    assert {path.name for path in tmp_path.iterdir()} == {"tasks.jsonl", "results.jsonl"}
