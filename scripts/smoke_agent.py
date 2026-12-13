"""Layers 3 to 5 real check: the whole loop with real models and fake search data.

PAID (Bedrock only). Prints the runs and the worst-case cost, then runs only after confirmation:
type yes at the prompt, or pass --yes after confirming the cost elsewhere.
The search server is the real Project 3 build_server with one fake passage, so no database and no login.
Run from the repo root, with the datasheet-rag folder on PYTHONPATH:
  .venv/Scripts/python.exe scripts/smoke_agent.py [--model mistral] [--task search] [--repeats 10] [--trace]
--trace also sends each run to Langfuse and reads it back (free). It needs the LANGFUSE_ settings in .env.
"""

import argparse
import asyncio
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasheet_mcp.server import build_server
from datasheet_mcp.tools import Deps
from langfuse import get_client

from agent.config import load_env, load_model
from agent.llm import make_client
from agent.loop import MAX_STEPS, MAX_TOKENS_PER_TASK, run_agent
from agent.tools import Limiter, connect_local
from agent.tracing import Tracer, make_tracer

PASSAGE = {
    "document": "lm35",
    "page": 4,
    "page_label": "3",
    "section": "6.5 Electrical Characteristics",
    "text": "Sensor gain (average slope): 10 mV per degree C.",
    "score": 0.91,
}
TASKS = {
    "search": "According to its datasheet, what is the sensor gain of the LM35?",
    "general": "What does the abbreviation I2C stand for?",
}
MODELS = ["ergo", "mistral"]


class UsageClient:
    """Passes calls to Bedrock and keeps the raw usage fields of each reply."""

    def __init__(self, client):
        self._client = client
        self.usage = []

    def converse(self, **request):
        response = self._client.converse(**request)
        self.usage.append(response["usage"])
        return response


def fake_data_server():
    def retrieve(conn, query, document=None, k=None, rerank_client=None):
        return {"passages": [PASSAGE], "reranked": True}

    documents = {"lm35": {"part": "LM35", "revision": "TEST"}}
    return build_server(
        Deps(connect=lambda: nullcontext(object()), retrieve=retrieve, documents=documents, limits=None, enabled=True)
    )


def cost(spec, input_tokens, output_tokens):
    return (input_tokens * spec.usd_in + output_tokens * spec.usd_out) / 1_000_000


def worst_cost(spec):
    """The token limit, plus one last call that starts just under it, with full output on every step."""
    return cost(spec, 2 * MAX_TOKENS_PER_TASK, MAX_STEPS * spec.max_tokens)


def show_trace(tracer, trace_id, expected):
    """Read the trace back from Langfuse. New data can take 15 to 30 s to appear."""
    tracer.flush()
    client = get_client()
    print(f"  trace: {client.get_trace_url(trace_id=trace_id)}")
    deadline = time.monotonic() + 60
    while True:
        found = client.api.observations.get_many(trace_id=trace_id, limit=100).data
        if len(found) >= expected or time.monotonic() > deadline:
            break
        time.sleep(5)
    print(f"  Langfuse holds {len(found)} observations, expected {expected}")
    for item in found:
        print(f"    {item.type}: {item.name}")


async def run_one(bedrock, spec, prompt, tracer):
    client = UsageClient(bedrock)
    async with connect_local(fake_data_server()) as mcp:
        state = await run_agent(prompt, spec, client, mcp, Limiter(0), tracer=tracer)
    print(f"  stop={state.stop} steps={state.steps} searches={state.searches} tool_errors={state.tool_errors}")
    print(f"  answer: {state.answer}")
    print(f"  problems: {state.problems}")
    for call in state.calls:
        print(f"  call: {call}")
    for message in state.messages:
        print(f"  {message['role']}: {[next(iter(block)) for block in message['content']]}")
    for usage in client.usage:
        print(f"  usage: {usage}")
    if state.stop == "format_error":
        print(f"  the model wrote: {[block['text'] for block in state.messages[-1]['content'] if 'text' in block]}")
    if state.infra_error:
        print(f"  infra_error: {state.infra_error}")
    if state.trace_id:
        try:
            show_trace(tracer, state.trace_id, 1 + state.steps + len(state.calls))
        except Exception as error:  # noqa: BLE001  the run is already paid for, so its result must still be counted
            print(f"  the trace could not be read back: {type(error).__name__}")
    # Cached tokens are charged here at the full input price. The real cache prices are not looked up yet.
    return state.stop, cost(spec, state.total_tokens - state.output_tokens, state.output_tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=MODELS, help="one model (default: both)")
    parser.add_argument("--task", choices=TASKS, help="one task (default: both)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--trace", action="store_true", help="send the runs to Langfuse and read them back")
    parser.add_argument("--yes", action="store_true", help="the cost is already confirmed")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    specs = [load_model(name) for name in ([args.model] if args.model else MODELS)]
    tasks = [args.task] if args.task else list(TASKS)
    plan = [(spec, task) for spec in specs for task in tasks for _ in range(args.repeats)]
    worst = sum(worst_cost(spec) for spec, _ in plan)
    print(f"{len(plan)} runs: models {[spec.name for spec in specs]}, tasks {tasks}, up to {MAX_STEPS} calls per run")
    print(f"Worst case ${worst:.2f}. A typical run costs about $0.002, so about ${0.002 * len(plan):.2f}")
    if not args.yes:
        try:
            answer = input("Type yes to run: ")
        except EOFError:  # nobody can type here: treat as no
            answer = ""
        if answer.strip().lower() != "yes":
            print("Not run.")
            return

    tracer = Tracer(None)
    if args.trace:  # checked before any paid call
        load_env()
        tracer = make_tracer(True)
        get_client().auth_check()
        print("Langfuse accepted the keys.")

    bedrock = make_client()
    total = 0.0
    stops = Counter()
    for spec, task in plan:
        print(f"\n== {spec.name}: {TASKS[task]}")
        stop, run_cost = asyncio.run(run_one(bedrock, spec, TASKS[task], tracer))
        stops[spec.name, task, stop] += 1
        total += run_cost
        print(f"  cost=${run_cost:.5f}")
    print(f"\nTotal cost: ${total:.5f}")
    for (model, task, stop), count in stops.items():
        print(f"{model}, {task}: {stop} x{count}")


if __name__ == "__main__":
    main()
