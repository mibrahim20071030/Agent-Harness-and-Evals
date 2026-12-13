"""Layer 7 real check: judge the hand-labelled answers twice, and compare the verdicts with the labels.

PAID. Prints the calls and the worst-case cost, then runs only after "yes" or --yes.
Run from the repo root:  .venv/Scripts/python.exe scripts/judge_check.py [--name judge] [--hidden | --report]
--hidden judges before the labels are written and prints no verdict, so the labels stay independent.
--report makes no call: it compares the last saved run with the labels.
Reads runs/<name>-cases.jsonl and runs/<name>-labels.txt (one "case-01: pass" or "case-01: fail" per line).
Adds every verdict to runs/<name>-check-results.jsonl. These files hold datasheet text, so they stay out of git.
"""

import argparse
import json
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from botocore.exceptions import BotoCoreError, ClientError

from agent.answer import FinalAnswer
from agent.config import load_env, load_model
from agent.llm import make_client
from evals.judge import JudgeError, judge, judge_report
from evals.run import confirmed, cost, save
from evals.score import load_tasks

ROUNDS = 2
LABELS = {"pass": True, "fail": False}


def read_labels(path: Path, case_ids: list[str]) -> dict[str, bool]:
    """The human's label of every case. A missing or misspelt label stops the check before any paid call."""
    labels = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        case_id, _, label = (part.strip() for part in line.partition(":"))
        if case_id in labels or case_id not in case_ids or label.lower() not in LABELS:
            raise ValueError(f"{path}: cannot use the line {line!r}. Write one 'case-01: pass' or 'case-01: fail' per case")
        labels[case_id] = LABELS[label.lower()]
    missing = [case_id for case_id in case_ids if case_id not in labels]
    if missing:
        raise ValueError(f"{path}: no label for {', '.join(missing)}")
    return labels


def read_lines(path: Path) -> list[dict]:
    """One JSON object per line. Not splitlines(): it also splits on rare characters that text can hold."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def passages_of(case: dict) -> dict:
    """The cited text in the shape of RunState.passages."""
    return {(datasheet, page): texts for datasheet, page, texts in case["passages"]}


def check_cases(cases: list[dict], tasks: dict) -> None:
    """Find a case that cannot be judged before the first paid call."""
    for case in cases:
        if case["task"] not in tasks or not tasks[case["task"]].rubric:
            raise ValueError(f"{case['id']}: {case['task']} is not a task with a rubric")
        FinalAnswer.model_validate(case["answer"])
        passages_of(case)
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("two cases have the same id")


def word(passed: bool) -> str:
    return "pass" if passed else "fail"


def run_round(number, cases, tasks, spec, client, run_id, hidden) -> Iterator[dict]:
    """Judge every case once. Gives one record per case, as soon as it is there."""
    for case in cases:
        record = {"run": run_id, "model_id": spec.model_id, "round": number, "case": case["id"], "task": case["task"]}
        try:
            result = judge(client, spec, tasks[case["task"]], FinalAnswer(**case["answer"]), passages_of(case))
        except (JudgeError, ClientError, BotoCoreError) as error:
            record["error"] = f"{type(error).__name__}: {error}"
            print(f"  {case['id']}: NO VERDICT ({type(error).__name__})" + ("" if hidden else f" {error}"))
        else:
            input_tokens = result.input_tokens + result.cache_read_tokens + result.cache_write_tokens
            record |= {"passed": result.passed, "verdicts": [verdict.model_dump() for verdict in result.verdicts]}
            record |= {"input_tokens": input_tokens, "output_tokens": result.output_tokens, "ms": result.latency_ms}
            print(f"  {case['id']}: {'judged' if hidden else word(result.passed)}")
        yield record


def print_costs(records, spec) -> None:
    judged = [record for record in records if "error" not in record]
    total = sum(cost(spec, record["input_tokens"], record["output_tokens"]) for record in judged)
    print(f"\n{len(judged)} verdicts, {len(records) - len(judged)} calls without one.")
    print(f"Cost: ${total:.4f}, cached tokens at the full input price. Calls without a verdict are not included.")


def print_report(records, labels) -> None:
    """Compare each round with the labels, and the rounds with each other."""
    rounds = []
    for number in range(1, ROUNDS + 1):
        judged = {r["case"]: r for r in records if r["round"] == number and "error" not in r}
        rounds.append(judged)
        print(f"\nRound {number}: {len(judged)} of {len(labels)} cases have a verdict")
        if not judged:
            continue
        for name, value in judge_report([(labels[case_id], r["passed"]) for case_id, r in judged.items()]).items():
            print(f"  {name}: {value}")
        for case_id, record in judged.items():
            if record["passed"] != labels[case_id]:
                print(f"  {case_id}: you said {word(labels[case_id])}, the judge said {word(record['passed'])}")
                for verdict in record["verdicts"]:
                    print(f"    criterion {verdict['criterion']}, {word(verdict['passed'])}: {verdict['reason']}")
    first, second = rounds
    both = [case_id for case_id in first if case_id in second]
    changed = [case_id for case_id in both if first[case_id]["passed"] != second[case_id]["passed"]]
    print(f"\nVerdicts that changed between the rounds: {', '.join(changed) or 'none'}")
    print(f"  compared: {len(both)} of {len(labels)} cases" + ("" if both else ", so this was NOT MEASURED"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", default="judge", help="which set of cases in runs/")
    parser.add_argument("--yes", action="store_true", help="the cost is already confirmed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hidden", action="store_true", help="judge without labels and print no verdict")
    mode.add_argument("--report", action="store_true", help="compare the last saved run with the labels, no calls")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    runs = ROOT / "runs"
    out = runs / f"{args.name}-check-results.jsonl"
    cases = read_lines(runs / f"{args.name}-cases.jsonl")
    labels = None if args.hidden else read_labels(runs / f"{args.name}-labels.txt", [case["id"] for case in cases])
    spec = load_model("judge")
    if args.report:
        saved = read_lines(out)
        records = [record for record in saved if record["run"] == saved[-1]["run"]]
        print_report(records, labels)
        print_costs(records, spec)
        return

    tasks = {task.id: task for task in load_tasks(ROOT / "evals" / "tasks.jsonl")}
    check_cases(cases, tasks)
    out.open("a").close()  # a locked file is found before the first paid call
    # One token per two characters is more than English text needs. The 1,000 covers the prompt and the rubric.
    worst = ROUNDS * sum(cost(spec, 1000 + len(json.dumps(case)) // 2, spec.max_tokens) for case in cases)
    print(f"{ROUNDS * len(cases)} calls to {spec.model_id}. Worst case ${worst:.2f}, if every reply hits the token limit.")
    if not args.yes and not confirmed():
        print("Not run.")
        return

    load_env()
    client = make_client()
    run_id = datetime.now(UTC).isoformat(timespec="seconds")
    records = []
    for number in range(1, ROUNDS + 1):
        print(f"\nJudging, round {number}")
        for record in run_round(number, cases, tasks, spec, client, run_id, args.hidden):
            records.append(record)
            save(record, out)
    if labels:
        print_report(records, labels)
    print_costs(records, spec)


if __name__ == "__main__":
    main()
