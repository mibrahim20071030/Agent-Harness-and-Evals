"""Clearing our rerank scores: only our queries, and never without a saved copy. The database is a fake."""

import hashlib
import json
from contextlib import contextmanager

import pytest

from scripts.clear_test_reranks import delete, hashes, our_queries


class FakeConnection:
    def __init__(self, rows):
        self.rows = rows
        self.kept = False  # whether the transaction was made final
        self.asked = None

    @contextmanager
    def transaction(self):
        yield
        self.kept = True

    def execute(self, statement, values):
        assert "WHERE question_sha256 = ANY(%s)" in statement
        self.asked = values
        return self

    def fetchall(self):
        return self.rows


def test_our_queries_come_from_the_saved_records(tmp_path):
    calls = [
        {"tool": "search_datasheets", "arguments": {"query": " LM35 gain "}},
        {"tool": "search_datasheets", "arguments": "not an object"},
        {"tool": "submit_answer", "arguments": {"answer": "10 mV"}},
    ]
    unfinished = {"toolUse": {"toolUseId": "t", "name": "search_datasheets", "input": {"query": "ESP32 current"}}}
    messages = [{"role": "user", "content": [{"text": "task"}]}, {"role": "assistant", "content": [unfinished]}]
    key = json.dumps(["search_datasheets", {"query": "stopped run"}])
    (tmp_path / "cache.json").write_text(json.dumps({key: {}}), encoding="utf-8")
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "batch.jsonl").write_text(json.dumps({"calls": calls, "messages": messages}) + '\n{"calls": [', encoding="utf-8")
    (tmp_path / "labels.jsonl").write_text('{"case": "case-01"}\n', encoding="utf-8")
    assert our_queries(tmp_path) == {"LM35 gain", "ESP32 current", "stopped run"}


def test_the_key_is_the_hash_project_3_uses():
    assert hashes({"LM35 gain"}) == [hashlib.sha256(b"LM35 gain").hexdigest()]


def test_rows_are_saved_before_they_are_gone(tmp_path):
    conn = FakeConnection([("q", "t", "m", 0.5)])
    assert delete(conn, ["q"], tmp_path / "backup.json") == 1
    assert conn.asked == (["q"],)
    assert conn.kept
    assert json.loads((tmp_path / "backup.json").read_text(encoding="utf-8")) == [["q", "t", "m", 0.5]]


def test_nothing_is_deleted_if_the_copy_cannot_be_saved(tmp_path):
    conn = FakeConnection([("q", "t", "m", 0.5)])
    with pytest.raises(OSError):
        delete(conn, ["q"], tmp_path / "missing" / "backup.json")
    assert not conn.kept
