"""The results file: one JSON line per run, only ever added to. evals/run.py writes it, evals/report.py reads it.

A run that was repeated after an infrastructure failure, judged later or scored again has more than one line.
The one scored last counts.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from agent.config import ModelSpec

# The agent's failures.
CATEGORIES = (
    "bad_arguments",
    "under_search",
    "over_search",
    "ignored_error",
    "loop",
    "from_memory",
    "wrong_citation",
    "wrong_answer",
    "wrong_status",
    "format_error",
)
SEPARATE = ("infrastructure", "retrieval_or_data", "eval_error")  # not the agent's doing
REVIEWABLE = (*CATEGORIES, "retrieval_or_data", "eval_error")  # an infrastructure failure is run again, not reviewed


def cost(spec: ModelSpec, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
    """US dollars. Bedrock reports cached tokens outside inputTokens, so the four groups do not overlap."""
    read_price = spec.usd_in if spec.usd_cache_read is None else spec.usd_cache_read
    write_price = spec.usd_in if spec.usd_cache_write is None else spec.usd_cache_write
    total = input_tokens * spec.usd_in + output_tokens * spec.usd_out
    return (total + cache_read * read_price + cache_write * write_price) / 1_000_000


def run_id(model: str, mode: str, task_id: str, repeat: int) -> str:
    return f"{model}-{mode}-{task_id}-{repeat}"


def save(record: dict, out: Path) -> None:
    """Add one record to the file. If it cannot be opened (Windows locks files), use a spare file: the run is paid for."""
    line = json.dumps(record, default=str) + "\n"  # str: a hidden reasoning block holds bytes
    try:
        with out.open("ab+") as file:
            if file.tell():
                file.seek(-1, 2)
                if file.read(1) != b"\n":  # a crash left half a line
                    line = "\n" + line
            file.write(line.encode())
    except OSError as error:
        other = out.with_name(f"{out.stem}-{datetime.now(UTC):%Y%m%dT%H%M%S%f}{out.suffix}")
        other.write_text(line, encoding="utf-8")
        print(f"{out} could not be written ({type(error).__name__}). This record is in {other}")


def load(path: Path) -> list[dict]:
    """Every record of the file and of its spare files, in the order they were scored."""
    spares = sorted(path.parent.glob(f"{path.stem}-{'[0-9]' * 8}T*{path.suffix}"))
    records = [record for file in (path, *spares) if file.is_file() for record in _read(file)]
    return sorted(records, key=lambda record: record.get("scored", ""))


def _read(path: Path) -> list[dict]:
    records = []
    for number, line in _lines(path):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"{path}, line {number} is not complete and is skipped. Its run counts as not done.")
    return records


def _lines(path: Path) -> list[tuple[int, str]]:
    """The numbered lines that hold something. Not splitlines(): it also splits on rare characters a text can hold."""
    lines = path.read_text(encoding="utf-8-sig").split("\n")
    return [(number, line) for number, line in enumerate(lines, 1) if line.strip()]


def final(records: list[dict]) -> dict[str, dict]:
    """run_id -> the record that counts. Give it the records in the order of load()."""
    return {record["run_id"]: record for record in records}


def reviews_path(results: Path) -> Path:
    """Where the reviews of a results file are: results.jsonl -> results-reviews.jsonl."""
    return results.with_name(f"{results.stem}-reviews{results.suffix}")


def load_reviews(path: Path) -> dict[str, dict]:
    """run_id -> {run_id, category, note}: the category a human confirmed for a failed run. No file means no reviews."""
    reviews = {}
    for number, line in _lines(path) if path.is_file() else []:
        where = f"{path}, line {number}"
        try:
            review = json.loads(line)
            name, category, note = review["run_id"], review["category"], review["note"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(f"{where}: needs run_id, category and note as JSON ({type(error).__name__})") from None
        if category not in REVIEWABLE:
            raise ValueError(f"{where}: {category!r} cannot be used. Use one of: {', '.join(REVIEWABLE)}")
        if not isinstance(note, str) or not note.strip():
            raise ValueError(f"{where}: the note must not be blank")
        if name in reviews:
            raise ValueError(f"{where}: {name} is already reviewed")
        reviews[name] = review
    return reviews
