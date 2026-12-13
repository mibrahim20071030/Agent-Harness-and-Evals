"""The results file: cost, saving, loading and the human's reviews."""

import json
from dataclasses import replace

import pytest

from agent.config import load_model
from evals.records import cost, final, load, load_reviews, reviews_path, run_id, save


def test_cached_tokens_have_their_own_price():
    spec = replace(load_model("ergo"), usd_in=1.0, usd_out=3.0, usd_cache_read=0.03, usd_cache_write=1.25)
    million = 1_000_000
    assert cost(spec, million, million) == pytest.approx(4.0)
    assert cost(spec, 0, 0, cache_read=million) == pytest.approx(0.03)
    assert cost(spec, 0, 0, cache_write=million) == pytest.approx(1.25)


def test_cached_tokens_without_a_price_cost_the_full_input_price():
    spec = replace(load_model("mistral"), usd_in=0.5, usd_cache_read=None, usd_cache_write=None)
    assert cost(spec, 0, 0, cache_read=1_000_000, cache_write=1_000_000) == pytest.approx(1.0)


def test_a_run_id_names_the_run():
    assert run_id("ergo", "local", "multi-05", 2) == "ergo-local-multi-05-2"


def test_the_last_scored_record_of_a_run_counts(tmp_path):
    out = tmp_path / "results.jsonl"
    save({"run_id": "a", "scored": "2026-12-13T10:00:00", "passed": False}, out)
    save({"run_id": "b", "scored": "2026-12-13T10:01:00", "passed": True}, out)
    save({"run_id": "a", "scored": "2026-12-13T10:02:00", "passed": True}, out)
    records = load(out)
    assert len(records) == 3
    assert {name: record["passed"] for name, record in final(records).items()} == {"a": True, "b": True}


def test_a_missing_file_has_no_records(tmp_path):
    assert load(tmp_path / "results.jsonl") == []


def test_a_half_written_line_is_skipped_and_does_not_spoil_the_next_one(tmp_path, capsys):
    out = tmp_path / "results.jsonl"
    save({"run_id": "a"}, out)
    with out.open("a", encoding="utf-8") as file:
        file.write('{"run_id": "b", "pas')  # the process died here
    save({"run_id": "c"}, out)
    assert [record["run_id"] for record in load(out)] == ["a", "c"]
    assert "line 2" in capsys.readouterr().out


def test_rare_line_characters_in_a_text_do_not_split_a_record(tmp_path):
    out = tmp_path / "results.jsonl"
    out.write_text(json.dumps({"run_id": "a", "text": "x y"}, ensure_ascii=False) + "\n", encoding="utf-8")
    assert load(out) == [{"run_id": "a", "text": "x y"}]


def test_records_saved_while_the_file_was_locked_are_loaded(tmp_path, monkeypatch):
    out = tmp_path / "results.jsonl"
    save({"run_id": "a", "scored": "1"}, out)
    (tmp_path / "results-reviews.jsonl").write_text('{"run_id": "x"}\n', encoding="utf-8")  # not a spare file
    with monkeypatch.context() as patch:
        patch.setattr("pathlib.Path.open", _locked)
        save({"run_id": "b", "scored": "3"}, out)
    save({"run_id": "c", "scored": "2"}, out)
    assert [record["run_id"] for record in load(out)] == ["a", "c", "b"]  # in the order they were scored


def _locked(self, mode="r", *args, **kwargs):
    if self.name == "results.jsonl":
        raise PermissionError("locked")
    return open(self, mode, *args, **kwargs)


def review(**fields):
    return json.dumps({"run_id": "ergo-local-multi-05-2", "category": "under_search", "note": "One search.", **fields})


def test_reviews_are_read_by_run(tmp_path):
    path = reviews_path(tmp_path / "results.jsonl")
    assert path.name == "results-reviews.jsonl"
    assert load_reviews(path) == {}
    path.write_text(review() + "\n\n", encoding="utf-8")
    assert load_reviews(path)["ergo-local-multi-05-2"]["category"] == "under_search"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (review(category="needs_review"), "line 1.*needs_review"),
        (review(category="typo"), "line 1.*typo"),
        (review(category="infrastructure"), "line 1.*infrastructure"),
        (review() + "\n" + review(), "line 2.*already"),
        (review(note=" "), "line 1.*note"),
        ('{"run_id": "a"}', "line 1"),
        ("not json", "line 1"),
    ],
)
def test_a_bad_review_is_refused(tmp_path, text, message):
    path = tmp_path / "reviews.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_reviews(path)
