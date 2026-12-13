"""Delete the saved rerank scores of our own test searches, so a deployed pass measures real search times.

Project 3 keeps every rerank score in the table rerank_cache, under the SHA-256 hash of the query. The deployed
server would reuse the scores our local runs left there. Only rows of queries found in runs/ go: from the records,
failed and unfinished searches included, and from the tool cache. Not found: a deployed run stopped with Ctrl+C,
and the one query of scripts/smoke_mcp.py --search. A query that Project 3's own work sent word for word is matched
too; the saved copy can put such rows back.

Run from the repo root, with the datasheet-rag folder on PYTHONPATH. It opens the database named in .env:
  .venv/Scripts/python.exe scripts/clear_test_reranks.py                   counts the rows, changes nothing
  .venv/Scripts/python.exe scripts/clear_test_reranks.py --delete          saves them to runs/, then deletes them
  .venv/Scripts/python.exe scripts/clear_test_reranks.py --restore FILE    puts saved rows back
"""

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.config import load_env

COLUMNS = "question_sha256, text_sha256, model, score"


def our_queries(runs: Path) -> set[str]:
    """Every query in the records and the tool cache, as the server searched it: without spaces at the ends."""
    cache = runs / "cache.json"
    arguments = [json.loads(key)[1] for key in json.loads(cache.read_text(encoding="utf-8"))] if cache.is_file() else []
    for path in runs.rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").split("\n"):
            try:
                record = json.loads(line) if line.strip() else {}
            except json.JSONDecodeError:  # a crash left half a line
                print(f"{path}: skipped a line that is not complete. Its queries are not included.")
                continue
            arguments += [call["arguments"] for call in record.get("calls", [])]
            # What the model asked for. A search that ended the run is here and not in calls.
            blocks = [block for message in record.get("messages", []) for block in message["content"]]
            arguments += [block["toolUse"]["input"] for block in blocks if "toolUse" in block]
    queries = [item.get("query") for item in arguments if isinstance(item, dict)]
    return {query.strip() for query in queries if isinstance(query, str)}


def hashes(queries: set[str]) -> list[str]:
    """The table's key, made as rag/embed.py text_hash() makes it."""
    return sorted(hashlib.sha256(query.encode()).hexdigest() for query in queries)


def count(conn, keys: list[str]) -> tuple[int, int]:
    """(our rows, all rows)"""
    ours = "SELECT count(*) FROM rerank_cache WHERE question_sha256 = ANY(%s)"
    return conn.execute(ours, (keys,)).fetchone()[0], conn.execute("SELECT count(*) FROM rerank_cache").fetchone()[0]


def delete(conn, keys: list[str], backup: Path) -> int:
    """Delete our rows. They are saved before the deletion becomes final: if saving fails, nothing is deleted."""
    with conn.transaction():
        statement = f"DELETE FROM rerank_cache WHERE question_sha256 = ANY(%s) RETURNING {COLUMNS}"
        rows = conn.execute(statement, (keys,)).fetchall()
        backup.write_text(json.dumps(rows), encoding="utf-8")
    return len(rows)


def restore(conn, backup: Path) -> int:
    """Put saved rows back. A row that exists again is kept as it is."""
    rows = json.loads(backup.read_text(encoding="utf-8"))
    with conn.transaction(), conn.cursor() as cursor:
        cursor.executemany(f"INSERT INTO rerank_cache ({COLUMNS}) VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING", rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--delete", action="store_true")
    action.add_argument("--restore", type=Path, metavar="FILE")
    args = parser.parse_args()

    load_env()  # before the import: Project 3 reads its settings when it is imported
    from rag import config, db

    runs = ROOT / "runs"
    queries = our_queries(runs)
    keys = hashes(queries)
    with db.connect() as conn:  # closed at the end: an open connection keeps Aurora from pausing
        print(f"Database: {config.DB_TARGET}")
        if args.restore:
            print(f"Put back {restore(conn, args.restore)} rows.")
            return
        ours, total = count(conn, keys)
        print(f"{len(queries)} of our queries. {ours} of the {total} rows in rerank_cache belong to them.")
        if args.delete and ours:
            backup = runs / f"rerank-backup-{datetime.now(UTC):%Y%m%dT%H%M%S}.json"
            print(f"Deleted {delete(conn, keys, backup)} rows. A copy is in {backup}")


if __name__ == "__main__":
    main()
