"""Layer 6: the task file and the checks done by code. Pages and values here are made up."""

import json
from pathlib import Path

import pytest

from agent.answer import FinalAnswer
from agent.loop import RunState
from evals.score import Task, load_tasks, passed, score, suggest_category, task_sha256

REAL_TASKS = Path(__file__).resolve().parent.parent / "evals" / "tasks.jsonl"

LOOKUP = {
    "id": "lookup-01",
    "category": "lookup",
    "prompt": "What is the maximum supply voltage?",
    "expected_status": "answered",
    "should_search": True,
    "expected_pages": [[["ESP32", 10], ["ESP32", 11]], [["ESP32", 42]]],
    "expected_facts": [["ESP32"], ["3.6 V", "3.6 volts"]],
}
NO_SEARCH = {
    "id": "nosearch-01",
    "category": "no_search",
    "prompt": "What does I2C stand for?",
    "expected_status": "general_knowledge",
    "should_search": False,
    "expected_facts": [["inter-integrated circuit"]],
}
ABSENT = {
    "id": "absent-01",
    "category": "not_in_documents",
    "prompt": "What does the ESP32 cost?",
    "expected_status": "not_in_documents",
    "should_search": True,
}
SEARCHED = {"tool": "search_datasheets", "arguments": {"query": "supply"}, "error": None, "cached": False}
FAILED_SEARCH = {**SEARCHED, "error": "num_results must be at most 10"}
ALL_TRUE = {"submitted": True, "status": True, "search": True, "pages": True, "facts": True, "grounded": True}


def task(base=LOOKUP, **changes):
    return Task(**{**base, **changes})


def good_run(**changes):
    """A run that passes LOOKUP, with some fields replaced."""
    fields = {
        "stop": "submitted",
        "answer": answer(),
        "passages": {("ESP32", 10): ["I2C"], ("ESP32", 42): ["3.6 V"]},
        "searches": 2,
        "calls": [FAILED_SEARCH, SEARCHED],
    }
    return RunState(**{**fields, **changes})


def answer(text="The ESP32: 3.6 V.", status="answered", pages=(("ESP32", 10), ("ESP32", 42))):
    return FinalAnswer(status=status, answer=text, citations=[{"datasheet": d, "page": p} for d, p in pages])


def write(tmp_path, *lines):
    path = tmp_path / "tasks.jsonl"
    path.write_text("\n".join(line if isinstance(line, str) else json.dumps(line) for line in lines), encoding="utf-8")
    return path


# The task file


def test_tasks_are_loaded(tmp_path):
    first, second, third = load_tasks(write(tmp_path, LOOKUP, "", NO_SEARCH, ABSENT))
    assert first.expected_pages == [{("ESP32", 10), ("ESP32", 11)}, {("ESP32", 42)}]
    assert (first.rubric, second.expected_pages, third.expected_facts) == ([], [], [])


def test_special_characters_are_read_correctly(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({**LOOKUP, "expected_facts": [["10 mV/°C"]]}, ensure_ascii=False), encoding="utf-8")
    assert load_tasks(path)[0].expected_facts == [["10 mV/°C"]]


def test_duplicate_ids_are_refused(tmp_path):
    with pytest.raises(ValueError, match="line 3.*lookup-01"):
        load_tasks(write(tmp_path, LOOKUP, NO_SEARCH, LOOKUP))


@pytest.mark.parametrize(
    ("base", "changes"),
    [
        (LOOKUP, {"expected_page": []}),  # a misspelt field name
        (LOOKUP, {"category": "look_up"}),
        (LOOKUP, {"prompt": " "}),
        (LOOKUP, {"expected_pages": []}),
        (LOOKUP, {"expected_pages": [[]]}),
        (LOOKUP, {"expected_pages": [[["ESP32", 0]]]}),
        (LOOKUP, {"expected_facts": []}),  # and no rubric
        (LOOKUP, {"expected_facts": [[]]}),
        (LOOKUP, {"expected_facts": [["3.6 V", " "]]}),
        (LOOKUP, {"expected_facts": [["**"]]}),  # nothing is left once Markdown is removed
        (LOOKUP, {"expected_facts": ["3.6 V"]}),  # a fact must be a list of spellings
        (LOOKUP, {"rubric": [""]}),
        (LOOKUP, {"should_search": False}),
        (LOOKUP, {"expected_status": "general_knowledge", "expected_pages": []}),
        (NO_SEARCH, {"should_search": True}),
        (NO_SEARCH, {"expected_facts": []}),  # any answer would pass
        (NO_SEARCH, {"expected_pages": [[["ESP32", 10]]]}),
        (ABSENT, {"expected_status": "answered"}),
    ],
)
def test_a_bad_task_is_refused_with_its_line_number(tmp_path, base, changes):
    with pytest.raises(ValueError, match="line 2"):
        load_tasks(write(tmp_path, {**ABSENT, "id": "other"}, {**base, **changes}))


def test_a_line_that_is_not_json_is_refused_with_its_line_number(tmp_path):
    with pytest.raises(ValueError, match="line 2"):
        load_tasks(write(tmp_path, LOOKUP, "{not json"))


def test_a_rubric_can_replace_the_facts():
    assert task(expected_facts=[], rubric=["Names the ESP32"]).rubric == ["Names the ESP32"]


@pytest.mark.skipif(not REAL_TASKS.is_file(), reason="evals/tasks.jsonl is not written yet")
def test_the_real_task_file_loads():
    assert load_tasks(REAL_TASKS)


# The checks


def test_a_good_run_passes_every_check():
    assert score(task(), good_run()) == ALL_TRUE
    assert passed(score(task(), good_run()))


def test_no_accepted_answer_fails():
    checks = score(task(), good_run(stop="step_limit", answer=None))
    assert checks == {"submitted": False}
    assert not passed(checks)


@pytest.mark.parametrize(
    ("check", "changes"),
    [
        ("status", {"answer": answer(status="not_in_documents")}),
        ("search", {"searches": 0, "calls": []}),
        ("search", {"calls": [FAILED_SEARCH, FAILED_SEARCH]}),  # it never saw the documents
        ("pages", {"answer": answer(pages=[("ESP32", 10), ("ESP32", 11)])}),  # nothing from the second group
        ("facts", {"answer": answer("The ESP32: 3.3 V.")}),
        ("grounded", {"problems": ["invented_citation"]}),
    ],
)
def test_each_check_can_fail_alone(check, changes):
    checks = score(task(), good_run(**changes))
    assert checks == {**ALL_TRUE, check: False}
    assert not passed(checks)


def test_searching_for_a_general_question_fails_the_search_check():
    run = good_run(answer=answer("Inter-Integrated Circuit", "general_knowledge", []), searches=1)
    assert score(task(NO_SEARCH), run) == {**ALL_TRUE, "search": False}


@pytest.mark.parametrize(
    ("fact", "text", "found"),
    [
        ("3.6 V", "It is 3.6 V.", True),
        ("3.6 V", "It is **3.6** V, at most", True),
        ("3.6 V", "It is 3.6\u00a0V", True),  # a non-breaking space
        ("3.6 V", "2.3 V to 3.6 V", True),
        ("3.6 V", "2.3-3.6 V", True),  # a range, not a minus sign
        ("3.6 V", "It is 13.6 V", False),
        ("3.6 V", "It is -3.6 V", False),
        ("3.6 V", "It is \u22123.6 V", False),  # the typographic minus sign
        ("6 V", "It is 3.6 V", False),
        ("3", "It is 3.6 V", False),
        ("3.6 V", "It is 3.6 VA", False),
        ("-55 °C", "From \u221255 °C", True),
        ("-55 °C", "From 55 °C", False),
        ("10 µA", "10 \u03bcA", True),  # the Greek letter mu in place of the micro sign
        ("3.6 V", "It is 3.6V", True),
        ("3.6V", "It is 3.6 V", True),
        ("60%", "40%\u201360%", True),  # ranges with a symbol before the dash
        ("125 °C", "-40°\u2013125 °C", True),
        ("90°", "0°-90°", True),
        ("520 KB", "It has 520 Kb", False),  # capitals change the meaning of a unit
        ("10 mW", "It is 10 MW", False),
        ("10 mA/MHz", "It is 10 mA/mHz", False),
        ("12 channels", "12 Channels", True),  # but not of a word
        ("ESP32", "the esp32", True),
        ("I2C", "over i2c", True),
        ("1,000", "It is 11,000", False),
        ("000", "It is 1,000", False),
        ("3.6 V", "3.3 V, 13.6 V or 3.6 V", True),  # a later match counts
    ],
)
def test_facts_are_matched_as_whole_values(fact, text, found):
    run = good_run(answer=answer(text))
    assert score(task(expected_facts=[[fact]]), run)["facts"] is found


# The suggested failure category


@pytest.mark.parametrize(
    ("category", "changes"),
    [
        ("infrastructure", {"stop": "infrastructure", "answer": None, "infra_error": "HTTP 401"}),
        ("loop", {"stop": "step_limit", "answer": None}),
        ("format_error", {"stop": "format_error", "answer": None}),
        ("needs_review", {"stop": "request_refused", "answer": None, "infra_error": "bad tool name"}),
        ("needs_review", {"stop": "token_limit", "answer": None}),
        ("needs_review", {"stop": "max_tokens", "answer": None}),
        ("from_memory", {"searches": 0, "calls": [], "passages": {}}),
        ("bad_arguments", {"calls": [FAILED_SEARCH], "passages": {}}),
        # The page was never found, so the wrong status came second.
        ("needs_review", {"passages": {("ESP32", 10): ["I2C"]}, "answer": answer(status="not_in_documents", pages=[])}),
        ("wrong_status", {"answer": answer(status="not_in_documents", pages=[])}),
        ("wrong_citation", {"answer": answer(pages=[("ESP32", 10)])}),
        ("wrong_citation", {"problems": ["invented_citation"]}),
        ("needs_review", {"answer": answer("The ESP32: 3.3 V.")}),
    ],
)
def test_suggested_category(category, changes):
    assert suggest_category(task(), good_run(**changes)) == category


def test_searching_for_a_general_question_is_over_search():
    run = good_run(answer=answer("Inter-Integrated Circuit", "general_knowledge", []), searches=1)
    assert suggest_category(task(NO_SEARCH), run) == "over_search"


def test_the_task_hash_changes_with_the_task_and_not_with_the_order_of_pages():
    pages = [("LM35", page) for page in range(1, 9)]
    task = Task(
        id="t", category="lookup", prompt="p", expected_status="answered", should_search=True, expected_pages=[pages],
        expected_facts=[["1 V"]],
    )  # fmt: skip
    assert task_sha256(task) == task_sha256(Task.model_validate_json(task.model_dump_json()))
    assert task_sha256(task) == task_sha256(task.model_copy(update={"expected_pages": [{("LM35", page) for page in range(8, 0, -1)}]}))
    for change in ({"expected_facts": [["2 V"]]}, {"rubric": ["Gives the value"]}, {"prompt": "q"}):
        assert task_sha256(task) != task_sha256(task.model_copy(update=change))
