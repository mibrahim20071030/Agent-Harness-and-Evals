"""Layer 1 real check: one small Converse call per model, plus Ergo at low and max effort.

PAID. Prints the calls and the worst-case cost, then runs only after confirmation:
type yes at the prompt, or pass --yes after confirming the cost elsewhere.
Run from the repo root:  .venv/Scripts/python.exe scripts/smoke_llm.py
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from botocore.exceptions import BotoCoreError, ClientError

from agent.config import load_model
from agent.llm import call_model, make_client

PROMPT = [{"role": "user", "content": [{"text": "Reply with the single word: ok"}]}]
SYSTEM = "You are a test. Follow the instruction exactly."
JUDGE_PROMPT = [{"role": "user", "content": [{"text": "Is 2 + 2 equal to 4? Give a short reason, then passed."}]}]
JUDGE_SCHEMA = {
    "name": "verdict",
    "schema": {
        "type": "object",
        "properties": {"reason": {"type": "string"}, "passed": {"type": "boolean"}},
        "required": ["reason", "passed"],
        "additionalProperties": False,
    },
}

ergo = load_model("ergo")
CALLS = [
    ("ergo, default effort", ergo, PROMPT, None),
    ("ergo, effort low", replace(ergo, effort="low"), PROMPT, None),
    ("ergo, effort max", replace(ergo, effort="max"), PROMPT, None),
    ("haiku", load_model("haiku"), PROMPT, None),
    ("judge, strict JSON output", load_model("judge"), JUDGE_PROMPT, JUDGE_SCHEMA),
]


def cost(spec, input_tokens, output_tokens):
    return (input_tokens * spec.usd_in + output_tokens * spec.usd_out) / 1_000_000


def main():
    print("Planned calls:")
    worst = 0.0
    for label, spec, _, _ in CALLS:
        call_worst = cost(spec, 200, spec.max_tokens)
        worst += call_worst
        print(f"  {label:28} model={spec.name:6} max output {spec.max_tokens} tokens, worst case ${call_worst:.4f}")
    print(f"{len(CALLS)} calls, worst case total ${worst:.2f} (a typical run is far less)")
    if "--yes" not in sys.argv:
        try:
            answer = input("Type yes to run: ")
        except EOFError:  # nobody can type here: treat as no
            answer = ""
        if answer.strip().lower() != "yes":
            print("Not run.")
            return

    client = make_client()
    total = 0.0
    for label, spec, messages, schema in CALLS:
        print(f"\n== {label}")
        try:
            reply = call_model(client, spec, SYSTEM, messages, [], schema)
        except (ClientError, BotoCoreError) as error:  # report and go on to the next model
            print(f"  FAILED: {type(error).__name__}: {error}")
            continue
        call_cost = cost(spec, reply.input_tokens, reply.output_tokens)
        total += call_cost
        blocks = [next(iter(block)) for block in reply.message["content"]]
        text = " ".join(block["text"] for block in reply.message["content"] if "text" in block).strip()
        print(f"  stop={reply.stop_reason} in={reply.input_tokens} out={reply.output_tokens} "
              f"latency={reply.latency_ms} ms cost=${call_cost:.5f}")
        print(f"  content blocks: {blocks}")
        print(f"  text: {text[:200]!r}")
        if schema:
            try:
                parsed = json.loads(text)
                print(f"  parsed JSON ok, keys={sorted(parsed)}")
            except json.JSONDecodeError:
                print("  text is NOT valid JSON")
    print(f"\nTotal cost: ${total:.5f}")


if __name__ == "__main__":
    main()
