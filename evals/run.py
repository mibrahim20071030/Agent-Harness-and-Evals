"""Run the tasks with one model, score and judge each run, and add one record per run to the results file.

PAID. Prints what is still to do and what it can cost, then runs only after "yes" or --yes.
Run from the repo root:
  .venv/Scripts/python.exe -m evals.run [--model mistral] [--repeats 3] [--parallel 3] [--only lookup-01]
      [--mode http --url URL] [--out FILE] [--no-trace] [--rescore]
The same command continues a batch that was stopped: finished runs are skipped, infrastructure failures are run
again, and runs that wait for the judge are judged. --rescore scores the saved runs again after a task was corrected.
It runs no agent and no search.
Local mode runs the Project 3 server in this process: it needs the datasheet-rag folder on PYTHONPATH and
its database settings. Only one process at a time may run this: the tool cache file and the search limiter are
shared by the tasks of one process, not between processes.
"""

import argparse
import asyncio
import hashlib
import sys
import time
from collections import Counter, deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError
from langfuse import get_client

from agent.answer import FinalAnswer
from agent.auth import get_access_token
from agent.config import ROOT, ModelSpec, load_env, load_model
from agent.llm import make_client
from agent.loop import MAX_SEARCHES, MAX_STEPS, MAX_TOKENS_PER_TASK, SYSTEM, RunState, run_agent
from agent.tools import Cache, Limiter, connect_http, connect_local, discover_tools
from agent.tracing import Tracer, make_tracer
from evals.judge import SYSTEM as JUDGE_SYSTEM
from evals.judge import JudgeError, judge
from evals.records import cost, final, load, run_id, save
from evals.score import Task, load_tasks, passed, score, suggest_category, task_sha256

AGENT_MODELS = ("ergo", "mistral")
SEARCH_INTERVAL_S = 21  # the server allows one paid rerank per 20 s and 3 searches per minute
CONNECT_INTERVAL_S = 5  # the gateway allows a burst of 5 requests, then 1 per second
TOKEN_MIN_LEFT_S = 1800  # longer than the longest task, so the token cannot expire during one
MAX_INFRA_IN_A_ROW = 3

# Measured on saved runs, 2026-12-13.
TYPICAL_RUN_USD = {"ergo": 0.013, "mistral": 0.004}
TYPICAL_JUDGE_USD = 0.012
SEARCHES_PER_RUN = 1.6
DAILY_SEARCHES = 100  # the deployed server's limit, across all users


@dataclass
class Setup:
    """What every run of a batch shares."""

    spec: ModelSpec
    mode: str  # local or http
    connect: Callable  # opens a new MCP connection
    bedrock: object
    limiter: Limiter
    tracer: Tracer
    cache: Cache | None = None
    judge_spec: ModelSpec | None = None  # None: runs that need the judge stay "not_judged"
    repeats: int = 1
    parallel: int = 1


def _dearest(spec: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    """The cost if every input token has the dearer of the input and the cache-write price."""
    return max(cost(spec, input_tokens, output_tokens), cost(spec, 0, output_tokens, cache_write=input_tokens))


def worst_cost(spec: ModelSpec) -> float:
    """The token limit, plus one last call that starts just under it, with full output on every step."""
    return _dearest(spec, 2 * MAX_TOKENS_PER_TASK, MAX_STEPS * spec.max_tokens)


def worst_judge_cost(spec: ModelSpec) -> float:
    """One call that reads as much text as a whole run may, with full output."""
    return _dearest(spec, MAX_TOKENS_PER_TASK, spec.max_tokens)


async def check_names(tasks: list[Task], connect: Callable) -> None:
    """Refuse tasks that expect a datasheet the server does not have: they could never pass."""
    async with connect() as mcp:
        tools = await discover_tools(mcp)
    known = {name for tool in tools for name in _choices(tool["toolSpec"]["inputSchema"]["json"], "datasheet")}
    known.discard("all")  # a search setting, not a datasheet
    if not known:
        raise ValueError("The server's tool list does not say which datasheets it has")
    wrong = [
        f"{task.id}: {name}" for task in tasks for group in task.expected_pages for name, _ in group if name not in known
    ]
    if wrong:
        raise ValueError(f"Unknown datasheets in the tasks: {'; '.join(wrong)}. Known: {', '.join(sorted(known))}")


def _choices(schema: dict, name: str) -> list[str]:
    """The values the schema allows for one argument."""
    return schema.get("properties", {}).get(name, {}).get("enum", [])


def http_connect(url: str) -> Callable:
    """A connect function for the deployed server. It spaces the connections out, because of the gateway's limit."""
    lock = asyncio.Lock()  # one task at a time: two must not refresh the token or open the login page together
    limiter = Limiter(CONNECT_INTERVAL_S)

    @asynccontextmanager
    async def connect():
        async with lock:
            token = await asyncio.to_thread(get_access_token, TOKEN_MIN_LEFT_S)
        await limiter.wait()
        async with connect_http(url, token) as mcp:
            yield mcp

    return connect


def settings_of(spec: ModelSpec) -> dict:
    """Everything that can change a result besides the model and the task."""
    return {
        "max_tokens": spec.max_tokens,
        "temperature": spec.temperature,
        "effort": spec.effort,
        "extra": spec.extra,
        "max_steps": MAX_STEPS,
        "max_searches": MAX_SEARCHES,
        "max_tokens_per_task": MAX_TOKENS_PER_TASK,
        "system_sha256": _sha256(SYSTEM),
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# Scoring


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


async def grade(task: Task, state: RunState, setup: Setup, saved_judge: dict | None = None) -> dict:
    """The code checks, then the judge if they pass and the task has a rubric. A saved verdict is used again.

    judge_cost_usd is the cost of the call made here, 0 if there was none. _regrade adds what was paid before.
    """
    checks = score(task, state)
    ok, verdict, judge_cost = passed(checks), None, 0.0
    category = "pass" if ok else suggest_category(task, state)
    if ok and task.rubric:
        if _can_reuse(saved_judge, task, setup.judge_spec):
            verdict = saved_judge
        elif setup.judge_spec:
            verdict = await _ask_judge(task, state, setup)
            judge_cost = _usage_cost(setup.judge_spec, verdict)
        ok = verdict["passed"] if verdict else None
        category = {True: "pass", False: "wrong_answer", None: "not_judged"}[ok]
    return {
        "passed": ok,
        "category": category,
        "checks": checks,
        "judge": verdict,
        "judge_cost_usd": judge_cost,
        "task_sha256": task_sha256(task),
        "scored": _now(),
    }


async def _regrade(task: Task, record: dict, setup: Setup) -> dict:
    """The record, scored again. Its judge cost covers every call made for this run."""
    graded = await grade(task, state_of(record), setup, record["judge"])
    graded["judge_cost_usd"] += record["judge_cost_usd"]
    return {**record, **graded}


def _can_reuse(saved_judge: dict | None, task: Task, judge_spec: ModelSpec | None) -> bool:
    """Only a verdict on the same criteria, from the same judge with the same prompt."""
    if not saved_judge or saved_judge["passed"] is None or (judge_spec and saved_judge["model_id"] != judge_spec.model_id):
        return False
    return saved_judge["rubric"] == task.rubric and saved_judge["system_sha256"] == _sha256(JUDGE_SYSTEM)


async def _ask_judge(task: Task, state: RunState, setup: Setup) -> dict:
    """One paid call. A judge that gives no usable verdict says nothing about the agent, so its error is only noted."""
    entry = {
        "model_id": setup.judge_spec.model_id,
        "system_sha256": _sha256(JUDGE_SYSTEM),
        "rubric": list(task.rubric),
        "passed": None,
        "verdicts": [],
        "error": "",
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "ms": 0,
    }
    try:
        # The call blocks, so it runs in a thread and other tasks can go on.
        result = await asyncio.to_thread(judge, setup.bedrock, setup.judge_spec, task, state.answer, state.passages)
    except (JudgeError, ClientError, BotoCoreError) as error:
        reply = getattr(error, "reply", None)  # an unusable reply is paid for too
        return entry | {"error": f"{type(error).__name__}: {error}"} | (_judge_usage(reply) if reply else {})
    verdicts = [verdict.model_dump() for verdict in result.verdicts]
    return entry | {"passed": result.passed, "verdicts": verdicts} | _judge_usage(result)


def _judge_usage(reply) -> dict:
    """The tokens and the time of a ModelReply or a Judgement."""
    return {
        "input_tokens": reply.input_tokens,
        "output_tokens": reply.output_tokens,
        "cache_read_tokens": reply.cache_read_tokens,
        "cache_write_tokens": reply.cache_write_tokens,
        "ms": reply.latency_ms,
    }


def _usage_cost(spec: ModelSpec, usage: dict) -> float:
    names = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
    return cost(spec, *(usage[name] for name in names))


def _send_judge_score(setup: Setup, trace_id: str, verdict: dict | None) -> None:
    if verdict and verdict["passed"] is not None:
        setup.tracer.score(trace_id, "judge", verdict["passed"])


def state_of(record: dict) -> RunState:
    """The run as it was before it became a record."""
    state = RunState(**{field.name: record[field.name] for field in fields(RunState)})
    state.answer = FinalAnswer(**record["answer"]) if record["answer"] else None
    state.passages = {(datasheet, page): texts for datasheet, page, texts in record["passages"]}
    return state


# Running


async def run_one(task: Task, setup: Setup, repeat: int = 1) -> dict:
    """Run and score one task. Returns its record."""
    started = datetime.now(UTC).isoformat(timespec="seconds")
    clock = time.monotonic()
    state = None
    try:
        async with setup.connect() as mcp:
            state = await run_agent(
                task.prompt, setup.spec, setup.bedrock, mcp, setup.limiter, setup.cache, setup.tracer
            )
    except Exception as error:  # noqa: BLE001  one task must not end the batch. Read the message: it can be a bug
        if state is None:
            state = RunState(stop="infrastructure", infra_error=f"{type(error).__name__}: {error}")
        else:  # the run had finished, so its result stands
            print(f"{task.id}: the connection failed while closing: {type(error).__name__}")
    wall_s = round(time.monotonic() - clock, 3)

    graded = await _grade_safely(task, state, setup)
    if state.stop != "infrastructure":  # such a run says nothing about the agent
        for name, value in graded["checks"].items():
            setup.tracer.score(state.trace_id, name, value)
        _send_judge_score(setup, state.trace_id, graded["judge"])
    spec = setup.spec
    usage = asdict(state)
    return {
        "run_id": run_id(spec.name, setup.mode, task.id, repeat),
        "task": task.id,
        "repeat": repeat,
        "model": spec.name,
        "model_id": spec.model_id,
        "settings": settings_of(spec),
        "mode": setup.mode,
        "started": started,
        "wall_s": wall_s,
        **graded,
        "total_tokens": state.total_tokens,
        "agent_cost_usd": _usage_cost(spec, usage),
        **usage,
        "answer": state.answer.model_dump() if state.answer else None,
        "passages": [[datasheet, page, texts] for (datasheet, page), texts in state.passages.items()],
    }


async def _grade_safely(task: Task, state: RunState, setup: Setup) -> dict:
    """grade(), but a bug or Ctrl+C in it does not lose the run, which is paid for. The next batch grades it again."""
    try:
        return await grade(task, state, setup)
    except (Exception, asyncio.CancelledError) as error:  # noqa: BLE001  _run_all stops after a cancel
        print(f"{task.id}: the run is kept, but could not be scored: {type(error).__name__}: {error}")
        ungraded = {"passed": None, "category": "not_judged", "checks": {}, "judge": None, "judge_cost_usd": 0.0}
        return {**ungraded, "task_sha256": task_sha256(task), "scored": _now()}


def _of_batch(records: list[dict], setup: Setup) -> list[dict]:
    """The records of this model and mode. Records of an older format cannot be told apart, so they are refused."""
    if any("run_id" not in record for record in records):
        raise ValueError("The results file holds records of an older format, without run_id. Use a new --out")
    return [record for record in records if (record["model"], record["mode"]) == (setup.spec.name, setup.mode)]


def _check_prompt(task: Task, record: dict) -> None:
    messages = record["messages"]  # empty if the run never started
    if messages and messages[0]["content"][0]["text"] != task.prompt:
        raise ValueError(f"{record['run_id']} was made with another prompt for this task. Use a new --out")


def plan(tasks: list[Task], setup: Setup, saved: list[dict]) -> tuple[list[tuple[Task, int]], list[tuple[Task, dict]]]:
    """What is left to do: the (task, repeat) pairs to run, and the (task, record) pairs that wait for the judge."""
    records = _of_batch(saved, setup)
    by_id = {task.id: task for task in tasks}
    for record in records:
        if (record["model_id"], record["settings"]) != (setup.spec.model_id, settings_of(setup.spec)):
            raise ValueError(f"{record['run_id']} was made with another model ID or other settings. Use a new --out")
        if record["task"] in by_id:
            _check_prompt(by_id[record["task"]], record)

    done = final(records)
    to_run = []
    for repeat in range(1, setup.repeats + 1):  # every task once before any task twice
        for task in tasks:
            record = done.get(run_id(setup.spec.name, setup.mode, task.id, repeat))
            if record is None or record["category"] == "infrastructure":
                to_run.append((task, repeat))
    to_judge = [(by_id[r["task"]], r) for r in done.values() if r["task"] in by_id and r["passed"] is None]
    return to_run, to_judge


async def run_batch(tasks: list[Task], setup: Setup, out: Path) -> list[dict]:
    """Do what is left to do. Each record is saved as soon as it is done. Returns the records saved by this call."""
    out.parent.mkdir(parents=True, exist_ok=True)
    to_run, to_judge = plan(tasks, setup, load(out))
    records = []
    if setup.judge_spec:
        await _judge_waiting(to_judge, setup, out, records)
    await _run_all(to_run, setup, out, records)
    return records


async def _judge_waiting(to_judge: list[tuple[Task, dict]], setup: Setup, out: Path, records: list[dict]) -> None:
    for task, record in to_judge:
        try:
            new = await _regrade(task, record, setup)
        except Exception as error:  # noqa: BLE001  the record stays as it is, and waits for the next batch
            print(f"{record['run_id']}: could not be judged: {type(error).__name__}: {error}")
            continue
        _keep(new, out, records)
        _send_judge_score(setup, record["trace_id"], new["judge"])


async def _run_all(to_run: list[tuple[Task, int]], setup: Setup, out: Path, records: list[dict]) -> None:
    """Run setup.parallel tasks at a time, until none is left or too many fail for reasons outside the agent."""
    waiting = deque(to_run)
    in_a_row = 0

    async def worker():
        nonlocal in_a_row
        while waiting:
            task, repeat = waiting.popleft()
            try:
                record = await run_one(task, setup, repeat)
                _keep(record, out, records)
            except BaseException:  # not saved, so stop paying for more. The runs in progress still finish
                waiting.clear()
                raise
            if asyncio.current_task().cancelling():  # Ctrl+C while the judge was working
                raise asyncio.CancelledError
            in_a_row = in_a_row + 1 if record["category"] == "infrastructure" else 0
            if in_a_row == MAX_INFRA_IN_A_ROW:
                print(f"{in_a_row} infrastructure failures in a row: no new run starts. Not started: {len(waiting)}.")
                waiting.clear()

    workers = [worker() for _ in range(min(setup.parallel, len(to_run)))]
    for result in await asyncio.gather(*workers, return_exceptions=True):
        if isinstance(result, BaseException):
            raise result


def _keep(record: dict, out: Path, records: list[dict]) -> None:
    """Save one record and print its result."""
    save(record, out)
    records.append(record)
    failed = [name for name, ok in record["checks"].items() if not ok]
    notes = [f"failed: {', '.join(failed)}" if failed else "", record["infra_error"], (record["judge"] or {}).get("error")]
    print(f"{record['run_id']}: {record['category']}", *filter(None, notes))


# Scoring again


def _to_rescore(tasks: list[Task], setup: Setup, saved: list[dict]) -> list[tuple[Task, dict]]:
    by_id = {task.id: task for task in tasks}
    finals = final(_of_batch(saved, setup)).values()
    pairs = [(by_id[r["task"]], r) for r in finals if r["task"] in by_id and r["category"] != "infrastructure"]
    for task, record in pairs:
        _check_prompt(task, record)
    return pairs


def _needs_judge(task: Task, record: dict, setup: Setup) -> bool:
    """Whether scoring this record again needs a judge call."""
    reuse = _can_reuse(record["judge"], task, setup.judge_spec)
    return bool(task.rubric) and not reuse and passed(score(task, state_of(record)))


async def rescore(tasks: list[Task], setup: Setup, out: Path) -> list[dict]:
    """Score the saved runs again with the tasks as they are now. Saves and returns the records that changed."""
    changed = []
    for task, record in _to_rescore(tasks, setup, load(out)):
        new = await _regrade(task, record, setup)
        if new != {**record, "scored": new["scored"]}:
            save(new, out)
            changed.append(new)
    return changed


# The command line


def agent_model(name: str | None) -> ModelSpec:
    """The model named by the argument, else by AGENT_MODEL, else the default. The judge is not an agent."""
    spec = load_model(name)
    if spec.name not in AGENT_MODELS:
        raise ValueError(f"{spec.name} is not an agent model. Choose one of: {', '.join(AGENT_MODELS)}")
    return spec


def confirmed() -> bool:
    try:
        return input("Type yes to run: ").strip().lower() == "yes"
    except EOFError:  # nobody can type here: treat as no
        return False


def summary(records: list[dict]) -> str:
    counts = Counter(record["category"] for record in records)
    scored = len(records) - counts["infrastructure"] - counts["not_judged"]
    if counts["not_judged"]:  # a rate would leave out these runs but count the failed runs of the same tasks
        lines = [f"No success rate yet: {counts['not_judged']} runs passed the code checks and wait for the judge."]
        lines.append(f"Passed: {counts['pass']}. Failed: {scored - counts['pass']}.")
    else:
        lines = [f"Passed {counts['pass']} of {scored} scored runs."]
    lines.append(f"Infrastructure failures: {counts['infrastructure']}.")
    lines += [f"  {name}: {n}" for name, n in counts.most_common() if name not in ("pass", "infrastructure")]
    return "\n".join(lines)


def _count(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=AGENT_MODELS, help="default: AGENT_MODEL, else ergo")
    parser.add_argument("--mode", choices=["local", "http"], default="local")
    parser.add_argument("--url", help="the deployed server's address, for --mode http")
    parser.add_argument("--repeats", type=_count, default=1, help="how often to run each task")
    parser.add_argument("--parallel", type=_count, default=1, help="how many tasks to run at a time")
    parser.add_argument("--tasks", type=Path, default=ROOT / "evals" / "tasks.jsonl")
    parser.add_argument("--only", help="run one task, by its id")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "results.jsonl")
    parser.add_argument("--rescore", action="store_true", help="score the saved runs again, without running the agent")
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--yes", action="store_true", help="the cost is already confirmed")
    args = parser.parse_args()
    if args.mode == "http" and not args.url and not args.rescore:
        parser.error("--mode http needs --url")
    args.tasks = [task for task in load_tasks(args.tasks) if args.only in (None, task.id)]
    if not args.tasks:
        parser.error("there is no such task")
    return args


def print_plan(setup: Setup, tasks: list[Task], to_run: list, to_judge: list) -> None:
    """What is left to do, and what it can cost."""
    runs, waiting = len(to_run), len(to_judge)
    asked_and_waiting = sum(record["repeat"] <= setup.repeats for _, record in to_judge)
    print(f"{setup.spec.name}, {setup.mode} mode, {len(tasks)} tasks x {setup.repeats}:")
    print(f"  runs to do: {runs}, up to {runs * MAX_STEPS} model calls")
    print(f"  finished runs, skipped: {len(tasks) * setup.repeats - runs - asked_and_waiting}")
    print(f"  runs that only wait for the judge: {waiting}")
    judge_calls = waiting + sum(bool(task.rubric) for task, _ in to_run)
    print_cost(setup, runs, judge_calls)
    if setup.mode == "http":
        searches = round(runs * SEARCHES_PER_RUN)
        print(f"About {searches} searches. The deployed server allows {DAILY_SEARCHES} per day, across all users.")
        if searches > DAILY_SEARCHES:
            print("WARNING: that is more than one day allows. The batch will stop, and can be continued the next day.")


def print_cost(setup: Setup, runs: int, judge_calls: int) -> None:
    print(f"  judge calls: at most {judge_calls}")
    worst = runs * worst_cost(setup.spec) + judge_calls * worst_judge_cost(setup.judge_spec)
    typical = runs * TYPICAL_RUN_USD[setup.spec.name] + judge_calls * TYPICAL_JUDGE_USD
    print(f"Worst case ${worst:.2f}, typical ${typical:.2f}, for the agent and the judge.")
    if runs:
        print("Reranking and the database cost extra.")


def rescore_command(args: argparse.Namespace, setup: Setup) -> None:
    before = final(load(args.out))
    pairs = _to_rescore(args.tasks, setup, list(before.values()))
    judge_calls = sum(_needs_judge(task, record, setup) for task, record in pairs)
    print(f"{len(pairs)} saved runs of {setup.spec.name} in {setup.mode} mode to score again.")
    print_cost(setup, 0, judge_calls)
    if judge_calls:
        if not args.yes and not confirmed():
            print("Not run.")
            return
        setup.bedrock = make_client()
    changed = asyncio.run(rescore(args.tasks, setup, args.out))
    print(f"{len(changed)} records changed. The category was and is:")
    for record in changed:
        print(f"  {record['run_id']}: {before[record['run_id']]['category']} -> {record['category']}")


def batch_command(args: argparse.Namespace, setup: Setup) -> None:
    to_run, to_judge = plan(args.tasks, setup, load(args.out))
    if not to_run and not to_judge:
        print("Nothing is left to do: every run is finished.")
        print_summary(setup, args.out)
        return
    # Everything that can be wrong with the setup is found before the first paid call.
    if to_run:
        asyncio.run(check_names(args.tasks, setup.connect))
    setup.tracer = make_tracer(not args.no_trace)
    if not args.no_trace and not get_client().auth_check():
        raise ValueError("Langfuse refused the keys in .env. Fix them, or use --no-trace")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.open("a").close()
    print_plan(setup, args.tasks, to_run, to_judge)
    if not args.yes and not confirmed():
        print("Not run.")
        return

    setup.bedrock = make_client()
    try:
        asyncio.run(run_batch(args.tasks, setup, args.out))
        print_summary(setup, args.out)
    finally:
        setup.tracer.flush()


def print_summary(setup: Setup, out: Path) -> None:
    """Over every run of this model and mode in the file, not only the new ones."""
    records = list(final(_of_batch(load(out), setup)).values())
    print(f"\nAll {len(records)} runs of {setup.spec.name} in {setup.mode} mode in {out}:")
    print(summary(records))


def main() -> None:
    args = read_arguments()
    sys.stdout.reconfigure(encoding="utf-8")
    load_env()
    local = args.mode == "local"
    setup = Setup(
        spec=agent_model(args.model),
        mode=args.mode,
        connect=connect_local if local else http_connect(args.url),
        bedrock=None,  # made after the cost is confirmed
        limiter=Limiter(SEARCH_INTERVAL_S),
        tracer=Tracer(None),
        cache=Cache(ROOT / "runs" / "cache.json") if local and not args.rescore else None,
        judge_spec=load_model("judge"),
        repeats=args.repeats,
        parallel=args.parallel,
    )
    command = rescore_command if args.rescore else batch_command
    try:
        command(args, setup)
    except KeyboardInterrupt:
        print(f"\nStopped. Every finished run is saved in {args.out}. The same command continues from there.")


if __name__ == "__main__":
    main()
