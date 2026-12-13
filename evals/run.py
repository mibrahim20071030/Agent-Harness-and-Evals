"""Run the tasks with one model, score each run, and add one record per run to the results file.

PAID. Prints the number of runs and the worst-case cost, then runs only after "yes" or --yes.
Run from the repo root:
  .venv/Scripts/python.exe -m evals.run [--model mistral] [--only lookup-01] [--mode http --url URL] [--no-trace]
Local mode runs the Project 3 server in this process: it needs the datasheet-rag folder on PYTHONPATH and
its database settings. This is the basic form: layer 8 adds repeats, parallel runs, restarts, the judge and cost.
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from langfuse import get_client

from agent.auth import get_access_token
from agent.config import ROOT, ModelSpec, load_env, load_model
from agent.llm import make_client
from agent.loop import MAX_STEPS, MAX_TOKENS_PER_TASK, RunState, run_agent
from agent.tools import Cache, Limiter, connect_http, connect_local, discover_tools
from agent.tracing import Tracer, make_tracer
from evals.score import Task, load_tasks, passed, score, suggest_category

AGENT_MODELS = ("ergo", "mistral")
SEARCH_INTERVAL_S = 21  # the server allows one paid rerank per 20 s and 3 searches per minute
TOKEN_MIN_LEFT_S = 1800  # longer than the longest task, so the token cannot expire during one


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


def cost(spec: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * spec.usd_in + output_tokens * spec.usd_out) / 1_000_000


def worst_cost(spec: ModelSpec) -> float:
    """The token limit, plus one last call that starts just under it, with full output on every step."""
    return cost(spec, 2 * MAX_TOKENS_PER_TASK, MAX_STEPS * spec.max_tokens)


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


async def run_one(task: Task, setup: Setup) -> dict:
    """Run and score one task. Returns its record."""
    started = datetime.now(UTC).isoformat(timespec="seconds")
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

    checks = score(task, state)
    ok = passed(checks)
    category = "pass" if ok else suggest_category(task, state)
    if ok and task.rubric:  # only the judge (layer 7) can say whether it passed
        ok, category = None, "not_judged"
    if state.stop != "infrastructure":  # such a run says nothing about the agent
        for name, value in checks.items():
            setup.tracer.score(state.trace_id, name, value)
    spec = setup.spec
    return {
        "task": task.id,
        "model": spec.name,
        "model_id": spec.model_id,
        "settings": {
            "max_tokens": spec.max_tokens,
            "temperature": spec.temperature,
            "effort": spec.effort,
            "extra": spec.extra,
        },
        "mode": setup.mode,
        "started": started,
        "passed": ok,
        "category": category,
        "checks": checks,
        "total_tokens": state.total_tokens,
        **asdict(state),
        "answer": state.answer.model_dump() if state.answer else None,
        "passages": [[datasheet, page, texts] for (datasheet, page), texts in state.passages.items()],
    }


def save(record: dict, out: Path) -> None:
    """Add one record to the file. If it cannot be opened (Windows locks files), use a new file: the run is paid for."""
    line = json.dumps(record, default=str) + "\n"  # str: a hidden reasoning block holds bytes
    try:
        with out.open("a", encoding="utf-8") as file:
            file.write(line)
    except OSError as error:
        other = out.with_name(f"{out.stem}-{datetime.now(UTC):%Y%m%dT%H%M%S%f}{out.suffix}")
        other.write_text(line, encoding="utf-8")
        print(f"{out} could not be written ({type(error).__name__}). This record is in {other}")


async def run_batch(tasks: list[Task], setup: Setup, out: Path) -> list[dict]:
    """Run the tasks one after the other. Each record is saved as soon as its run ends."""
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for task in tasks:
        record = await run_one(task, setup)
        save(record, out)
        records.append(record)
        failed = [name for name, ok in record["checks"].items() if not ok]
        print(f"{task.id}: {record['category']}", f"failed: {', '.join(failed)}" if failed else "", record["infra_error"])
    return records


def agent_model(name: str | None) -> ModelSpec:
    """The model named by the argument, else by AGENT_MODEL, else the default. The judge is not an agent."""
    spec = load_model(name)
    if spec.name not in AGENT_MODELS:
        raise ValueError(f"{spec.name} is not an agent model. Choose one of: {', '.join(AGENT_MODELS)}")
    return spec


def print_cost(runs: int, spec: ModelSpec) -> None:
    print(f"{runs} runs with {spec.name}, up to {runs * MAX_STEPS} model calls.")
    print(f"Worst case ${runs * worst_cost(spec):.2f} for the model. The small test runs cost about $0.002 each;")
    print("real passages are longer, so expect more than that. Reranking and the database cost extra.")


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
        lines.append(f"Passed: {counts['pass']}. Failed the code checks: {scored - counts['pass']}.")
    else:
        lines = [f"Passed {counts['pass']} of {scored} scored runs."]
    lines.append(f"Infrastructure failures: {counts['infrastructure']}.")
    lines += [f"  {name}: {n}" for name, n in counts.most_common() if name not in ("pass", "infrastructure")]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=AGENT_MODELS, help="default: AGENT_MODEL, else ergo")
    parser.add_argument("--mode", choices=["local", "http"], default="local")
    parser.add_argument("--url", help="the deployed server's address, for --mode http")
    parser.add_argument("--tasks", type=Path, default=ROOT / "evals" / "tasks.jsonl")
    parser.add_argument("--only", help="run one task, by its id")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "results.jsonl")
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--yes", action="store_true", help="the cost is already confirmed")
    args = parser.parse_args()
    if args.mode == "http" and not args.url:
        parser.error("--mode http needs --url")
    sys.stdout.reconfigure(encoding="utf-8")

    tasks = [task for task in load_tasks(args.tasks) if args.only in (None, task.id)]
    if not tasks:
        parser.error("there is no such task")
    load_env()
    spec = agent_model(args.model)

    def connect():
        if args.mode == "local":
            return connect_local()
        return connect_http(args.url, get_access_token(TOKEN_MIN_LEFT_S))

    # Everything that can be wrong with the setup is found before the first paid call.
    asyncio.run(check_names(tasks, connect))
    tracer = make_tracer(not args.no_trace)
    if not args.no_trace and not get_client().auth_check():
        raise ValueError("Langfuse refused the keys in .env. Fix them, or use --no-trace")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.open("a").close()
    print_cost(len(tasks), spec)
    if not args.yes and not confirmed():
        print("Not run.")
        return

    setup = Setup(
        spec=spec,
        mode=args.mode,
        connect=connect,
        bedrock=make_client(),
        limiter=Limiter(SEARCH_INTERVAL_S),
        tracer=tracer,
        cache=Cache(ROOT / "runs" / "cache.json") if args.mode == "local" else None,
    )
    try:
        print(summary(asyncio.run(run_batch(tasks, setup, args.out))))
    finally:
        tracer.flush()


if __name__ == "__main__":
    main()
