"""Turn results files into the results table (Markdown). Free: only reads files, no model is called.

Run from the repo root:
  .venv/Scripts/python.exe -m evals.report runs/results.jsonl [MORE FILES] [--write RESULTS.md]
The reviews of results.jsonl are read from results-reviews.jsonl next to it.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from agent.answer import SUBMIT_NAME
from agent.config import ROOT
from evals.records import CATEGORIES, SEPARATE, final, load, load_reviews, reviews_path, run_id
from evals.score import Task, load_tasks, task_sha256

# Two models may differ in temperature and output limit, but must have had the same instructions and limits.
SHARED_SETTINGS = ("system_sha256", "max_steps", "max_searches", "max_tokens_per_task")
MAX_IDS = 10  # run IDs written out in a "not complete" line

MEANINGS = {
    "bad_arguments": "No search worked, because of how the agent called the tool",
    "under_search": "Stopped searching too early",
    "over_search": "Searched although the task needed no search",
    "ignored_error": "Carried on as if a tool error had not happened",
    "loop": "Used all its steps without handing in an answer",
    "from_memory": "Answered from memory instead of from the documents",
    "wrong_citation": "Cited a wrong page, a page it never retrieved, or no page",
    "wrong_answer": "The answer is wrong or leaves something out",
    "wrong_status": "Wrong about whether the documents hold the answer",
    "format_error": "Did not hand in its answer through the required tool",
    "infrastructure": "The run broke outside the agent, such as a network fault. Not in the success rate; every attempt is counted",
    "retrieval_or_data": "The search or the stored documents did not supply what was needed. Counts as not passed",
    "eval_error": "The task or its check was wrong. It must be fixed and scored again",
}

HOW_TO_READ = """\
- **local**: the search server (Project 3) ran inside the test runner, on the Aurora database. Its per-user and daily \
limits were off, and tool results were cached (saved and used again for the same search).
- **http**: the agent used the deployed server over the internet, with no tool cache.
- Search times come only from uncached searches on the deployed server. Waiting for rate limits is not included. \
The server keeps the vector of every question (an embedding, a list of numbers that stands for its meaning) and the \
reranker's scores (a second model that orders the passages). A question sent before can skip one or both paid calls, \
and is then faster. The saved scores of our earlier test questions are deleted before each deployed pass \
(scripts/clear_test_reranks.py); the vectors are kept.
- The system prompt (the agent's fixed instructions) was changed after seeing failures on these same tasks. \
The success rate is therefore not a measure on unseen tasks.
- One expected outcome was corrected after the final runs. A right answer to `multi-05` had failed because it cited \
page 11 of the agentic AI foundations guide, which also supports the answer but was not on the list of accepted pages. \
The page was added and every saved run was scored again. This moved ergo, local from 89 to 90 of 90; no other run \
changed between pass and fail.
- A run passes if every check done by code passes and, for tasks with yes or no criteria, a separate model \
(the judge) finds that all of them are met.
- Steps, tokens and costs cover finished runs only. Tokens include cached ones, and so do the costs."""


def summarize(records: list[dict], reviews: dict[str, dict], tasks: list[Task]) -> list[dict]:
    """One summary per model and mode. Give it the records in the order of load()."""
    _check_records(records, tasks)
    groups = {}
    for record in records:
        groups.setdefault((record["mode"], record["model"]), []).append(record)
    order = sorted(groups, key=lambda key: (key[0] != "local", key))
    return [_summarize_group(groups[key], reviews, tasks) for key in order]


def _check_records(records: list[dict], tasks: list[Task]) -> None:
    """Refuse records that cannot be counted together."""
    known, first = {task.id: task_sha256(task) for task in tasks}, {}
    for record in records:
        if not record.get("run_id"):
            raise ValueError("A record has no run_id: the file is in the old format. Make new runs with evals.run")
        if record["task"] not in known:
            raise ValueError(f"{record['run_id']}: the task {record['task']} is not in the task file")
        other = first.setdefault((record["model"], record["mode"]), record)
        for name in ("model_id", "settings"):
            if record[name] != other[name]:
                raise ValueError(f"{record['run_id']} and {other['run_id']} were made with a different {name}")
    for name in SHARED_SETTINGS:
        if len({record["settings"][name] for record in first.values()}) > 1:
            raise ValueError(f"The models were run with a different {name}, so they cannot be compared. Run all tasks again")
    _check_scoring([record for record in final(records).values() if _is_finished(record)], known)


def _check_scoring(finished: list[dict], known: dict[str, str]) -> None:
    """Refuse runs that were not all scored by the same rules. Older lines of a run do not matter."""
    for record in finished:
        if record["task_sha256"] != known[record["task"]]:
            raise ValueError(f"{record['run_id']} was scored with another version of its task. Use evals.run --rescore")
    judges = {(r["judge"]["model_id"], r["judge"]["system_sha256"]) for r in finished if r["judge"]}
    if len(judges) > 1:
        raise ValueError("The runs were judged by different judges or judge prompts. Use evals.run --rescore for each model")


def _is_finished(record: dict) -> bool:
    return record["category"] != "infrastructure" and record["passed"] is not None


def _summarize_group(records: list[dict], reviews: dict[str, dict], tasks: list[Task]) -> dict:
    """The summary of one model in one mode."""
    model, mode = records[0]["model"], records[0]["mode"]
    latest = final(records)
    repeats = max(record["repeat"] for record in records)
    ids = {task.id: [run_id(model, mode, task.id, repeat) for repeat in range(1, repeats + 1)] for task in tasks}
    every_id = [name for names in ids.values() for name in names]  # in the order of the task file

    missing = [name for name in every_id if name not in latest or latest[name]["category"] == "infrastructure"]
    finished = {name: latest[name] for name in every_id if name in latest and _is_finished(latest[name])}
    not_judged = [name for name in every_id if name not in missing and name not in finished]
    won = {name for name, record in finished.items() if record["passed"]}
    failed = [
        (name, reviews[name]["category"] if name in reviews else record["category"])
        for name, record in finished.items()
        if name not in won
    ]
    eval_errors = [name for name, category in failed if category == "eval_error"]
    complete = bool(finished) and not (missing or not_judged or eval_errors)
    agent_cost = sum(record["agent_cost_usd"] for record in finished.values())
    return {
        "model": model,
        "mode": mode,
        "model_id": records[0]["model_id"],
        "settings": records[0]["settings"],
        "repeats": repeats,
        "expected": len(every_id),
        "finished": len(finished),
        "passed": len(won),
        "missing": missing,
        "not_judged": not_judged,
        "eval_errors": eval_errors,
        "needs_review": [name for name, category in failed if category == "needs_review"],
        "success_rate": len(won) / len(finished) if complete else None,
        "tasks_always_passed": sum(won.issuperset(names) for names in ids.values()) if complete else None,
        "by_task_category": _by_task_category(finished, tasks),
        "failures": dict(Counter(category for _, category in failed)),
        "failed_runs": failed,
        "median_steps": _median(finished, "steps"),
        "median_tokens": _median(finished, "total_tokens"),
        "agent_cost_usd": agent_cost,
        "judge_cost_usd": sum(record["judge_cost_usd"] for record in finished.values()),
        "agent_cost_per_run": agent_cost / len(finished) if finished else None,
        "infrastructure": sum(record["category"] == "infrastructure" for record in records),
        "search_s": _search_times(finished) if mode == "http" else None,
    }


def _by_task_category(finished: dict[str, dict], tasks: list[Task]) -> dict[str, tuple[int, int]]:
    """task category -> (passed, finished)."""
    category_of = {task.id: task.category for task in tasks}
    runs = Counter(category_of[record["task"]] for record in finished.values())
    won = Counter(category_of[record["task"]] for record in finished.values() if record["passed"])
    return {category: (won[category], runs[category]) for category in dict.fromkeys(category_of.values())}


def _median(finished: dict[str, dict], field: str) -> float | None:
    return median(record[field] for record in finished.values()) if finished else None


def _search_times(finished: dict[str, dict]) -> dict | None:
    """Seconds per search that worked and did not come from the cache."""
    calls = [call for record in finished.values() for call in record["calls"] if call["tool"] != SUBMIT_NAME]
    times = [call["tool_s"] for call in calls if not call["cached"] and call["error"] is None]
    return {"count": len(times), "median": median(times), "max": max(times)} if times else None


def to_markdown(summaries: list[dict], reviews: dict[str, dict]) -> str:
    """The whole report. The only free text in it is the reviewed notes."""
    if not summaries:
        return "# Results: tool-calling agent\n\nThere are no runs yet.\n"
    sections = [
        _intro(summaries),
        "## Results\n\n" + _main_table(summaries),
        _not_complete(summaries),
        "## Success per kind of task\n\nRuns that passed, of the finished runs.\n\n" + _task_table(summaries),
        "## Failures\n\n" + _failures(summaries),
        _waiting_for_review(summaries),
        "## Failed runs\n\n" + _failed_runs(summaries, reviews),
        "## Search times\n\n" + _search_table(summaries),
        "## How to read these numbers\n\n" + HOW_TO_READ + "\n" + _temperatures(summaries),
    ]
    return "\n\n".join(section for section in sections if section) + "\n"


def _intro(summaries: list[dict]) -> str:
    tasks = summaries[0]["expected"] // summaries[0]["repeats"]
    repeats = sorted({summary["repeats"] for summary in summaries})
    times = "once" if repeats == [1] else f"{' or '.join(map(str, repeats))} times"
    return (
        "# Results: tool-calling agent\n\n"
        "An agent (a language model that can call tools) answered questions with one search tool over 12 documents: "
        "4 electronic datasheets and 8 AWS guides. "
        f"There are {tasks} tasks, and each model was given every task {times}. In some tasks the right move is not to search."
    )


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _cell(text: str) -> str:
    """Free text that cannot break a table: one line, and no bare "|"."""
    return " ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|")


def _name(summary: dict) -> str:
    return f"{summary['model']}, {summary['mode']}"


def _compare(first: str, summaries: list[dict], rows: list[tuple]) -> str:
    """A table with one column per model and mode. rows: (label, function that gives a summary's cell)."""
    body = [[label, *(str(show(summary)) for summary in summaries)] for label, show in rows]
    return _table([first, *map(_name, summaries)], body)


def _number(value: float | None) -> str:
    return "none" if value is None else f"{value:,.1f}".removesuffix(".0")


def _dollars(value: float | None, digits: int = 2) -> str:
    return "none" if value is None else f"${value:.{digits}f}"


def _rate(summary: dict) -> str:
    if summary["success_rate"] is None:
        return "not complete"
    return f"{summary['passed']} of {summary['finished']} ({summary['success_rate']:.0%})"


def _always(summary: dict) -> str:
    if summary["tasks_always_passed"] is None:
        return "not complete"
    return f"{summary['tasks_always_passed']} of {summary['expected'] // summary['repeats']}"


def _main_table(summaries: list[dict]) -> str:
    rows = [
        ("Model ID", lambda s: s["model_id"]),
        ("Finished runs", lambda s: f"{s['finished']} of {s['expected']}"),
        ("**Success rate** (runs that passed)", _rate),
        ("Tasks passed every time", _always),
        ("Median steps per run (a step is one model call)", lambda s: _number(s["median_steps"])),
        ("Median tokens per run (a token is a piece of a word)", lambda s: _number(s["median_tokens"])),
        ("Agent model cost per run", lambda s: _dollars(s["agent_cost_per_run"], 4)),
        ("Agent model cost in total", lambda s: _dollars(s["agent_cost_usd"])),
        ("Judge cost in total (the model that grades answers)", lambda s: _dollars(s["judge_cost_usd"])),
        ("Infrastructure failures (not the agent's doing)", lambda s: s["infrastructure"]),
    ]
    return _compare("", summaries, rows)


def _not_complete(summaries: list[dict]) -> str:
    """Why a success rate is not given."""
    lines = []
    for summary in summaries:
        if summary["success_rate"] is not None:
            continue
        reasons = [
            ("missing (no result yet)", summary["missing"]),
            ("waiting for the judge", summary["not_judged"]),
            ("with a wrong task or check (eval_error)", summary["eval_errors"]),
        ]
        why = "; ".join(f"{len(ids)} {_runs(ids)} {reason}: {_some(ids)}" for reason, ids in reasons if ids)
        lines.append(f"- **{_name(summary)} is not complete**, so it has no success rate. {why}.")
    return "\n".join(lines)


def _runs(ids: list[str]) -> str:
    return "run" if len(ids) == 1 else "runs"


def _some(ids: list[str]) -> str:
    more = f" and {len(ids) - MAX_IDS} more" if len(ids) > MAX_IDS else ""
    return ", ".join(ids[:MAX_IDS]) + more


def _task_table(summaries: list[dict]) -> str:
    def show(category):
        return lambda summary: "{} of {}".format(*summary["by_task_category"][category])

    return _compare("Kind of task", summaries, [(name, show(name)) for name in summaries[0]["by_task_category"]])


def _failures(summaries: list[dict]) -> str:
    """Two tables: the agent's failures, and those that are reported separately."""
    seen = {category for summary in summaries for category in summary["failures"]}
    agent = [category for category in CATEGORIES if category in seen]
    parts = [
        "Each failed run has one category: the first thing that went wrong.",
        "### Agent failures",
        _failure_table(summaries, agent) if agent else _no_agent_failures(summaries),
        "### Not the agent's doing, reported separately",
        _failure_table(summaries, SEPARATE),
    ]
    return "\n\n".join(parts)


def _no_agent_failures(summaries: list[dict]) -> str:
    waiting = any(summary["needs_review"] for summary in summaries)
    return "None so far. Some failed runs still need a review, see below." if waiting else "None."


def _failure_table(summaries: list[dict], categories) -> str:
    def count(summary, category):
        return summary["infrastructure"] if category == "infrastructure" else summary["failures"].get(category, 0)

    rows = [[name, *(str(count(summary, name)) for summary in summaries), MEANINGS[name]] for name in categories]
    return _table(["Category", *map(_name, summaries), "Meaning"], rows)


def _waiting_for_review(summaries: list[dict]) -> str:
    ids = [name for summary in summaries for name in summary["needs_review"]]
    if not ids:
        return ""
    lines = "\n".join(f"- {name}" for name in ids)
    return f"### Still need a review (needs_review)\n\nThese runs failed, but the cause is not decided yet:\n\n{lines}"


def _failed_runs(summaries: list[dict], reviews: dict[str, dict]) -> str:
    failed = [run for summary in summaries for run in summary["failed_runs"]]
    if not failed:
        return "None."
    rows = [[name, category, _cell(reviews[name]["note"]) if name in reviews else ""] for name, category in failed]
    intro = "A run with a note was reviewed. Without a note, the category is the one suggested by code."
    return f"{intro}\n\n{_table(['Run', 'Category', 'Note'], rows)}"


def _search_table(summaries: list[dict]) -> str:
    timed = [summary for summary in summaries if summary["search_s"]]
    if not timed:
        return "None: there are no finished runs with a search on the deployed server."
    rows = [
        ("Searches", lambda s: s["search_s"]["count"]),
        ("Median time", lambda s: f"{s['search_s']['median']:.2f} s"),
        ("Longest time", lambda s: f"{s['search_s']['max']:.2f} s"),
    ]
    return _compare("", timed, rows)


def _temperatures(summaries: list[dict]) -> str:
    """One line with the temperature of every model and mode."""
    values = []
    for summary in summaries:
        value = summary["settings"].get("temperature")
        values.append(f"{_name(summary)}: {'model default' if value is None else value}")
    return f"- Temperature (how randomly a model picks the next word): {'; '.join(values)}."


def read_reviews(files: list[Path]) -> dict[str, dict]:
    """The reviews of all results files together."""
    reviews = {}
    for file in files:
        new = load_reviews(reviews_path(file))
        twice = sorted(reviews.keys() & new.keys())
        if twice:
            raise ValueError(f"{reviews_path(file)}: already reviewed in another file: {', '.join(twice)}")
        reviews.update(new)
    return reviews


def warn_unused(records: list[dict], reviews: dict[str, dict]) -> None:
    """Name the reviews that change nothing. On stderr, so they stay out of a redirected report."""
    latest = final(records)
    for name in reviews:
        if name not in latest:
            print(f"Warning: the review of {name} belongs to no record.", file=sys.stderr)
        elif latest[name]["passed"]:
            print(f"Warning: the review of {name} is ignored: the run passed.", file=sys.stderr)
        elif not _is_finished(latest[name]):
            print(f"Warning: the review of {name} is ignored: the run has no result yet.", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+", type=Path, metavar="FILE", help="a results file of evals.run")
    parser.add_argument("--tasks", type=Path, default=ROOT / "evals" / "tasks.jsonl")
    parser.add_argument("--write", type=Path, help="also write the report to this file")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    records, seen = [], set()
    for file in args.files:
        found = load(file)
        if not found:
            parser.error(f"{file} does not exist or holds no records")
        ids = {record["run_id"] for record in found if "run_id" in record}
        if ids & seen:  # only one of the two would be counted
            parser.error(f"{file} holds runs that another file holds too, such as {min(ids & seen)}")
        seen |= ids
        records += found
    records.sort(key=lambda record: record.get("scored", ""))  # load() sorts each file only
    reviews = read_reviews(args.files)
    summaries = summarize(records, reviews, load_tasks(args.tasks))
    warn_unused(records, reviews)
    text = to_markdown(summaries, reviews)
    print(text)
    if args.write:
        args.write.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
