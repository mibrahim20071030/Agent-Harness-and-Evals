"""The judge, with a fake model. Whether the real judge can be trusted is measured by scripts/judge_check.py."""

import json

import pytest

from agent.answer import Citation, FinalAnswer
from agent.config import load_model
from evals.judge import JudgeError, judge, judge_report
from evals.score import Task
from tests.fakes import FakeBedrock, converse_response

SPEC = load_model("judge")
TASK = Task(
    id="select-01",
    category="selection",
    prompt="Which sensor should I choose?",
    expected_status="answered",
    should_search=True,
    expected_pages=[[("LM35", 4)]],
    expected_facts=[["SECRET-FACT"]],
    rubric=["The answer recommends the LM35.", "The answer gives a supported reason."],
)
ANSWER = FinalAnswer(status="answered", answer="Take the LM35.", citations=[Citation(datasheet="LM35", page=4)])
PASSAGES = {("LM35", 4): ["10 mV per degree", "4 V to 30 V"], ("ESP32", 9): ["not cited"]}


def verdict(criterion, passed=True):
    return {"criterion": criterion, "reason": f"reason {criterion}", "passed": passed}


def reply(*verdicts, **fields):
    return converse_response([{"text": json.dumps({"verdicts": list(verdicts)})}], **fields)


def ask(response, task=TASK, answer=ANSWER):
    bedrock = FakeBedrock(response)
    return judge(bedrock, SPEC, task, answer, PASSAGES), bedrock


def test_one_failed_criterion_fails_the_answer():
    result, _ = ask(reply(verdict(1), verdict(2, passed=False)))
    assert result.passed is False
    assert [(v.criterion, v.reason, v.passed) for v in result.verdicts] == [(1, "reason 1", True), (2, "reason 2", False)]


def test_all_criteria_passed_is_a_pass():
    result, _ = ask(reply(verdict(1), verdict(2), input_tokens=30, output_tokens=7, latency_ms=50))
    assert result.passed is True
    assert (result.input_tokens, result.output_tokens, result.latency_ms) == (30, 7, 50)


def test_the_judge_sees_the_rubric_the_answer_and_the_cited_text_only():
    _, bedrock = ask(reply(verdict(1), verdict(2)))
    (request,) = bedrock.requests
    assert request["modelId"] == SPEC.model_id
    (message,) = request["messages"]
    assert json.loads(message["content"][0]["text"]) == {
        "task": TASK.prompt,
        "criteria": {"1": TASK.rubric[0], "2": TASK.rubric[1]},
        "answer": {"status": "answered", "answer": "Take the LM35."},
        "cited_passages": [{"datasheet": "LM35", "page": 4, "texts": PASSAGES["LM35", 4]}],
    }
    assert "SECRET-FACT" not in json.dumps(request)


def test_the_schema_asks_for_the_reason_before_the_verdict():
    _, bedrock = ask(reply(verdict(1), verdict(2)))
    output = bedrock.requests[0]["outputConfig"]["textFormat"]["structure"]["jsonSchema"]
    schema = json.loads(output["schema"])
    properties = list(schema["$defs"]["Verdict"]["properties"])
    assert properties.index("reason") < properties.index("passed")
    assert schema["additionalProperties"] is schema["$defs"]["Verdict"]["additionalProperties"] is False


def test_reasoning_blocks_are_skipped():
    response = reply(verdict(1), verdict(2))
    response["output"]["message"]["content"].insert(0, {"reasoningContent": {"reasoningText": {"text": "hmm"}}})
    result, _ = ask(response)
    assert result.passed


def test_a_page_cited_twice_is_sent_once():
    answer = ANSWER.model_copy(update={"citations": ANSWER.citations * 2})
    _, bedrock = ask(reply(verdict(1), verdict(2)), answer=answer)
    assert len(json.loads(bedrock.requests[0]["messages"][0]["content"][0]["text"])["cited_passages"]) == 1


def test_an_answer_without_citations_can_be_judged():
    answer = FinalAnswer(status="not_in_documents", answer="It is not there.", citations=[])
    result, bedrock = ask(reply(verdict(1), verdict(2)), answer=answer)
    assert result.passed
    assert json.loads(bedrock.requests[0]["messages"][0]["content"][0]["text"])["cited_passages"] == []


@pytest.mark.parametrize(
    "response",
    [
        reply(verdict(1), verdict(2), stop_reason="max_tokens"),
        converse_response([{"text": '{"verdicts": ['}]),
        converse_response([{"reasoningContent": {"reasoningText": {"text": "hmm"}}}]),
        reply(),
        reply(verdict(1)),
        reply(verdict(1), verdict(1)),
        reply(verdict(1), verdict(2), verdict(2)),
        reply(verdict(1), verdict(3)),
    ],
    ids=["cut off", "invalid JSON", "no text", "no verdicts", "one missing", "repeated", "extra repeat", "unknown"],
)
def test_an_unusable_reply_is_an_error_and_not_a_verdict(response):
    with pytest.raises(JudgeError) as caught:
        ask(response)
    assert caught.value.reply.output_tokens == response["usage"]["outputTokens"]  # it is paid for all the same


def test_a_task_without_a_rubric_is_refused():
    bedrock = FakeBedrock()
    with pytest.raises(ValueError, match="select-01"):
        judge(bedrock, SPEC, TASK.model_copy(update={"rubric": []}), ANSWER, PASSAGES)
    assert bedrock.requests == []


def test_the_report_compares_the_judge_with_the_human():
    # (human, judge): 2 both pass, 1 false fail, 3 both fail, 1 false pass
    pairs = [(True, True)] * 2 + [(True, False)] + [(False, False)] * 3 + [(False, True)]
    assert judge_report(pairs) == {
        "pairs": 7,
        "agreement": 5 / 7,
        "human_fails": 4,
        "false_passes": 1,
        "false_fails": 1,
        "false_pass_rate": 1 / 4,
    }


def test_without_a_failed_answer_there_is_no_false_pass_rate():
    assert judge_report([(True, True)])["false_pass_rate"] is None


def test_an_empty_report_is_refused():
    with pytest.raises(ValueError):
        judge_report([])
