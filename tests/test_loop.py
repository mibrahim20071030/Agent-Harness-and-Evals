"""Layer 3: the agent loop, with a fake model and a fake search server."""

import pytest
from botocore.exceptions import ClientError, ParamValidationError

from agent import loop
from agent.answer import SUBMIT_TOOL
from agent.config import load_model
from agent.loop import MAX_SEARCHES, MAX_STEPS, run_agent
from agent.tools import connect_local
from tests.fakes import CountingLimiter, FakeBedrock, converse_response, fake_search_server, run

SEARCH = "search_datasheets"
REASONING = {"reasoningContent": {"reasoningText": {"text": "I should search.", "signature": "sig"}}}
CITED = {"status": "answered", "answer": "10 mV per degree", "citations": [{"datasheet": "LM35", "page": 4}]}
GENERAL = {"status": "general_knowledge", "answer": "Inter-Integrated Circuit", "citations": []}


def use(name, arguments, use_id="t1"):
    return {"toolUse": {"toolUseId": use_id, "name": name, "input": arguments}}


def asks(*blocks, stop="tool_use", **counts):
    """A model reply holding these content blocks."""
    return converse_response(list(blocks), stop, **counts)


def run_task(*replies, script=()):
    """Run one task. Returns the RunState, the fake model and the searches that reached the server."""
    model = FakeBedrock(*replies)
    server, searches = fake_search_server(*script)

    async def go():
        async with connect_local(server) as mcp:
            return await run_agent("task", load_model("ergo"), model, mcp, CountingLimiter())

    return run(go()), model, searches


def results_sent(model, request_number):
    """(toolUseId, text) of each tool result in the last message of one model request."""
    message = model.requests[request_number]["messages"][-1]
    assert message["role"] == "user"
    blocks = [block["toolResult"] for block in message["content"]]
    return [(block["toolUseId"], block["content"][0]["text"]) for block in blocks]


def test_search_then_submit():
    first = asks(REASONING, use(SEARCH, {"query": "output"}, "s1"), input_tokens=100, output_tokens=20, latency_ms=300)
    second = asks(use("submit_answer", CITED, "a1"), input_tokens=200, output_tokens=30, latency_ms=400)
    state, model, searches = run_task(first, second)

    assert (state.stop, state.steps, state.searches, state.tool_errors) == ("submitted", 2, 1, 0)
    assert (state.answer.answer, state.problems) == ("10 mV per degree", [])
    assert (state.input_tokens, state.output_tokens, state.model_ms) == (300, 50, 700)
    assert state.passages == {("LM35", 4): ["10 mV per degree"]}
    assert [call["tool"] for call in state.calls] == [SEARCH, "submit_answer"]
    assert (state.calls[0]["tool_s"], state.calls[1]["tool_s"]) == (state.tool_s, 0.0)
    assert len(searches) == 1

    task, reply, _ = model.requests[1]["messages"]
    assert task == {"role": "user", "content": [{"text": "task"}]}
    assert reply == first["output"]["message"]  # whole reply sent back, reasoning included
    ((use_id, text),) = results_sent(model, 1)
    assert use_id == "s1"
    assert "10 mV per degree" in text


def test_the_model_gets_the_servers_tools_and_submit_answer():
    _, model, _ = run_task(asks(use("submit_answer", GENERAL)))
    tools = model.requests[0]["toolConfig"]["tools"]
    assert [tool["toolSpec"]["name"] for tool in tools] == [SEARCH, "submit_answer"]
    assert tools[1] == SUBMIT_TOOL
    assert model.requests[0]["system"] == [{"text": loop.SYSTEM}]


def test_every_model_call_must_use_a_tool():
    """So the model cannot write its answer as text."""
    _, model, _ = run_task(asks(use(SEARCH, {"query": "q"})), asks(use("submit_answer", CITED, "a1")))
    assert [request["toolConfig"]["toolChoice"] for request in model.requests] == [{"any": {}}, {"any": {}}]


def test_submit_without_searching():
    state, _, searches = run_task(asks(use("submit_answer", GENERAL)))
    assert (state.stop, state.steps, state.searches, state.problems) == ("submitted", 1, 0, [])
    assert searches == []


def test_results_of_one_step_go_back_in_one_message_in_order():
    state, model, _ = run_task(
        asks(use(SEARCH, {"query": "one"}, "s1"), use("submit_answer", {"status": "nope"}, "a1"), use(SEARCH, {"query": "two"}, "s2")),
        asks(use("submit_answer", CITED, "a2")),
    )
    assert len(model.requests[1]["messages"]) == 3
    assert [use_id for use_id, _ in results_sent(model, 1)] == ["s1", "a1", "s2"]
    assert (state.stop, state.searches, state.tool_errors) == ("submitted", 2, 1)


def test_invalid_submit_can_be_fixed():
    state, model, _ = run_task(
        asks(use("submit_answer", {"status": "nope"}, "a1")),
        asks(use("submit_answer", GENERAL, "a2")),
    )
    ((use_id, text),) = results_sent(model, 1)
    assert use_id == "a1"
    assert text.startswith("Error: ")
    for field in ("status", "answer", "citations"):
        assert field in text
    assert (state.stop, state.steps, state.tool_errors) == ("submitted", 2, 1)
    assert [bool(call["error"]) for call in state.calls] == [True, False]


def test_a_page_searched_for_in_the_same_reply_does_not_support_the_answer():
    state, _, searches = run_task(asks(use(SEARCH, {"query": "output"}, "s1"), use("submit_answer", CITED, "a1")))
    assert (state.stop, state.problems) == ("submitted", ["invented_citation"])
    assert (state.searches, searches) == (0, [])


def test_step_and_search_limits():
    replies = [asks(use(SEARCH, {"query": f"q{n}"}, f"s{n}")) for n in range(MAX_STEPS)]
    state, model, searches = run_task(*replies)
    assert (state.stop, state.steps, state.searches) == ("step_limit", MAX_STEPS, MAX_SEARCHES)
    assert len(searches) == MAX_SEARCHES
    ((_, text),) = results_sent(model, MAX_SEARCHES + 1)  # the request after the first refused search
    assert "limit" in text
    assert state.calls[-1]["error"]


def test_the_last_step_does_not_search():
    replies = [asks(use("no_such_tool", {}, f"x{n}")) for n in range(MAX_STEPS - 1)]
    state, _, searches = run_task(*replies, asks(use(SEARCH, {"query": "late"}, "s1")))
    assert (state.stop, searches) == ("step_limit", [])


def test_token_limit_stops_before_searching():
    state, _, searches = run_task(asks(use(SEARCH, {"query": "q"}), input_tokens=loop.MAX_TOKENS_PER_TASK, output_tokens=1))
    assert (state.stop, state.steps, searches) == ("token_limit", 1, [])


def test_cached_tokens_count_towards_the_limit():
    """Bedrock reports them outside inputTokens (seen with Ergo, 2026-12-12)."""
    reply = asks(use(SEARCH, {"query": "q"}), input_tokens=4, output_tokens=1)
    reply["usage"] |= {"cacheReadInputTokens": loop.MAX_TOKENS_PER_TASK - 10, "cacheWriteInputTokens": 6}
    state, _, searches = run_task(reply)
    assert (state.stop, state.total_tokens, searches) == ("token_limit", loop.MAX_TOKENS_PER_TASK + 1, [])


def test_a_submitted_answer_counts_even_over_the_token_limit():
    state, _, _ = run_task(asks(use("submit_answer", GENERAL), input_tokens=loop.MAX_TOKENS_PER_TASK, output_tokens=1))
    assert state.stop == "submitted"


@pytest.mark.parametrize("stop", ["end_turn", "tool_use"])
def test_a_reply_without_a_tool_request_is_a_format_error(stop):
    state, model, _ = run_task(asks({"text": "It is 10 mV."}, stop=stop))
    assert (state.stop, state.answer, len(model.requests)) == ("format_error", None, 1)
    assert state.messages[-1]["content"] == [{"text": "It is 10 mV."}]


def test_other_stop_reasons_end_the_run():
    state, _, searches = run_task(asks(use(SEARCH, {"query": "cut o"}), stop="max_tokens"))
    assert (state.stop, searches) == ("max_tokens", [])


@pytest.mark.parametrize(("name", "arguments"), [("no_such_tool", {}), (SEARCH, {"query": "x" * 501})])
def test_the_models_mistakes_go_back_to_it(name, arguments):
    state, model, searches = run_task(asks(use(name, arguments)), asks(use("submit_answer", GENERAL, "a1")))
    ((_, text),) = results_sent(model, 1)
    assert text.startswith("Error: ")
    assert (state.stop, state.tool_errors, searches) == ("submitted", 1, [])
    assert (state.calls[0]["tool"], state.calls[0]["arguments"]) == (name, arguments)
    assert f"Error: {state.calls[0]['error']}" == text


def test_a_switched_off_server_is_infrastructure():
    state, _, _ = run_task(asks(use(SEARCH, {"query": "q"})), script=["This search server is switched off right now."])
    assert (state.stop, state.steps, state.input_tokens) == ("infrastructure", 1, 10)
    assert "switched off" in state.infra_error


def test_a_bedrock_error_is_infrastructure_and_keeps_the_counts():
    refused = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse")
    state, _, _ = run_task(asks(use(SEARCH, {"query": "q"})), refused)
    assert (state.stop, state.steps, state.searches) == ("infrastructure", 1, 1)
    assert "slow down" in state.infra_error


def test_a_request_bedrock_refuses_is_not_infrastructure():
    """The model's own earlier reply can cause it, for example a tool name Converse does not allow."""
    refused = ClientError({"Error": {"Code": "ValidationException", "Message": "bad tool name"}}, "Converse")
    state, _, _ = run_task(asks(use("functions.search", {})), refused)
    assert (state.stop, state.steps) == ("request_refused", 1)
    assert "bad tool name" in state.infra_error


@pytest.mark.parametrize("bug", [KeyError("bug"), ParamValidationError(report="bad request")])
def test_a_bug_is_not_hidden(bug):
    with pytest.raises(type(bug)):
        run_task(bug)
