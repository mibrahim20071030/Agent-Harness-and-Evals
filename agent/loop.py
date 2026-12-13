"""The agent loop: call the model, run the tools it asks for, send the results back, until it submits or a limit is hit.

Stop reasons and tool results follow the Converse API reference (docs.aws.amazon.com/bedrock, checked
2026-12-12). Tool results have no status field: AWS supports it only for Nova and Claude models.
"""

import asyncio
from dataclasses import dataclass, field

from botocore.exceptions import BotoCoreError, ClientError, ParamValidationError
from mcp import Client
from mcp.shared.exceptions import MCPError
from pydantic import ValidationError

from agent.answer import SUBMIT_NAME, SUBMIT_TOOL, FinalAnswer, check_answer, record_passages
from agent.config import ModelSpec
from agent.llm import ModelReply, call_model, tool_requests
from agent.tools import Cache, InfraError, Limiter, discover_tools, run_tool
from agent.tracing import Tracer

MAX_STEPS = 8  # model calls
MAX_SEARCHES = 6
MAX_TOKENS_PER_TASK = 150_000  # see RunState.total_tokens

SYSTEM = """\
You answer tasks about electronic parts and AWS guides. You can search a fixed set of datasheets and AWS guides.
- Search only when the answer depends on those documents.
- For anything about these parts or guides, use only the passages your searches returned. Never use your memory, \
even if you are sure.
- Every value in your answer must appear in a passage you cite, or be worked out from values that do.
- If you remember a value but no passage shows it, use status not_in_documents.
- If the task is general knowledge, do not search. Use status general_knowledge with no citations.
- If you searched and the documents do not contain the answer, use status not_in_documents with no citations.
- Otherwise use status answered, and cite the datasheet and the PDF page (the `page` field, not `printed_page`) \
for every fact.
- The answer field must hold the complete answer, including every value and unit asked for.

Your answer only counts if you call submit_answer. Never write the final answer as text."""


@dataclass
class RunState:
    """The record of one run."""

    stop: str = ""  # submitted, format_error, step_limit, token_limit, request_refused, infrastructure, or the model's own
    answer: FinalAnswer | None = None
    problems: list[str] = field(default_factory=list)  # from check_answer
    passages: dict = field(default_factory=dict)  # (datasheet, page) -> texts the model was shown
    messages: list[dict] = field(default_factory=list)  # the whole conversation
    calls: list[dict] = field(default_factory=list)  # every handled tool request, refused ones included
    steps: int = 0
    searches: int = 0
    tool_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    model_ms: int = 0
    tool_s: float = 0.0
    waited_s: float = 0.0
    infra_error: str = ""  # the message, for infrastructure and request_refused
    trace_id: str = ""  # the run's trace in Langfuse, if tracing is on

    @property
    def total_tokens(self) -> int:
        """Every token over all model calls. Bedrock leaves cached tokens out of inputTokens (seen with Ergo, 2026-12-12)."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens + self.output_tokens


async def run_agent(
    prompt: str,
    spec: ModelSpec,
    bedrock,
    mcp: Client,
    limiter: Limiter,
    cache: Cache | None = None,
    tracer: Tracer | None = None,
) -> RunState:
    """Run one task to its end. Failures outside the agent give stop "infrastructure"; a bug is raised.

    "request_refused" means Bedrock found the request invalid. The model's own earlier reply can cause that
    (a tool name Converse does not allow), so it is kept apart from infrastructure and needs a look.
    """
    state = RunState(messages=[{"role": "user", "content": [{"text": prompt}]}])
    tracer = tracer or Tracer(None)
    with tracer.observe("task", "agent", input=prompt, metadata={"model": spec.name, "model_id": spec.model_id}) as task:
        state.trace_id = tracer.trace_id(task)
        try:
            state.stop = await _run_steps(state, spec, bedrock, mcp, limiter, cache, tracer)
        except ParamValidationError:  # a BotoCoreError, but it means this code built a bad request
            raise
        except (InfraError, MCPError, BotoCoreError, ClientError) as error:
            refused = isinstance(error, ClientError) and error.response["Error"]["Code"] == "ValidationException"
            state.stop = "request_refused" if refused else "infrastructure"
            state.infra_error = f"{type(error).__name__}: {error}"
            tracer.update(task, level="ERROR", status_message=state.infra_error)
        tracer.update(
            task,
            output=state.answer.model_dump() if state.answer else None,
            metadata={"stop": state.stop, "problems": state.problems, "steps": state.steps, "searches": state.searches},
        )
    return state


async def _run_steps(
    state: RunState, spec: ModelSpec, bedrock, mcp: Client, limiter: Limiter, cache: Cache | None, tracer: Tracer
) -> str:
    """Repeat model call and tool calls. Returns why the run stopped."""
    search_tools = await discover_tools(mcp)
    names = {tool["toolSpec"]["name"] for tool in search_tools}
    tools = [*search_tools, SUBMIT_TOOL]

    while True:
        reply = await _call_model(state, spec, bedrock, tools, tracer)
        _record_reply(state, reply)
        if reply.stop_reason not in ("tool_use", "end_turn"):
            return reply.stop_reason  # for example max_tokens: a tool request may be cut off
        requests = tool_requests(reply)
        if not requests:
            return "format_error"

        # Submits first: an answer may only cite pages the model had seen when it wrote the answer.
        results = [_submit(state, request, tracer) if request["name"] == SUBMIT_NAME else None for request in requests]
        if state.answer:
            return "submitted"
        # The limits come before the searches: the model would never see those results.
        if state.total_tokens > MAX_TOKENS_PER_TASK:
            return "token_limit"
        if state.steps >= MAX_STEPS:
            return "step_limit"

        for position, request in enumerate(requests):
            if results[position] is None:
                results[position] = await _search(state, request, names, mcp, limiter, cache, tracer)
        state.messages.append({"role": "user", "content": results})


async def _call_model(state: RunState, spec: ModelSpec, bedrock, tools: list[dict], tracer: Tracer) -> ModelReply:
    """Make one model call and trace it."""
    settings = {"max_tokens": spec.max_tokens, "temperature": spec.temperature, "effort": spec.effort}
    with tracer.observe(
        "model call",
        "generation",
        model=spec.model_id,
        model_parameters={name: value for name, value in settings.items() if value is not None},
        input={"system": SYSTEM, "messages": state.messages},
    ) as observation:
        # The Bedrock call blocks, so it runs in a thread and other tasks can go on.
        reply = await asyncio.to_thread(call_model, bedrock, spec, SYSTEM, state.messages, tools, force_tool=True)
        tracer.update(
            observation,
            output=reply.message,
            metadata={"stop_reason": reply.stop_reason},
            usage_details={  # the groups must not overlap, and Bedrock's do not
                "input": reply.input_tokens,
                "output": reply.output_tokens,
                "cache_read_input_tokens": reply.cache_read_tokens,
                "cache_creation_input_tokens": reply.cache_write_tokens,
            },
        )
    return reply


def _record_reply(state: RunState, reply: ModelReply) -> None:
    state.steps += 1
    state.input_tokens += reply.input_tokens
    state.output_tokens += reply.output_tokens
    state.cache_read_tokens += reply.cache_read_tokens
    state.cache_write_tokens += reply.cache_write_tokens
    state.model_ms += reply.latency_ms
    state.messages.append(reply.message)


def _submit(state: RunState, request: dict, tracer: Tracer) -> dict | None:
    """Keep the first valid answer, which ends the run. A wrong shape becomes an error result the model can fix."""
    if state.answer:
        return None
    with tracer.observe(SUBMIT_NAME, "tool", input=request["input"]) as observation:
        result = _check_submit(state, request)
        _trace_result(state, result, tracer, observation)
    return result


def _check_submit(state: RunState, request: dict) -> dict:
    try:
        state.answer, state.problems = check_answer(request["input"], state.passages)
    except ValidationError as error:
        faults = [f"{'.'.join(map(str, fault['loc'])) or 'input'}: {fault['msg']}" for fault in error.errors()]
        return _result(state, request, error=f"The answer was not accepted. {'; '.join(faults)}")
    return _result(state, request, text="Accepted.")


async def _search(
    state: RunState,
    request: dict,
    names: set[str],
    mcp: Client,
    limiter: Limiter,
    cache: Cache | None,
    tracer: Tracer,
) -> dict:
    """Handle one request for a tool other than submit_answer, and trace it."""
    waited_before = state.waited_s
    with tracer.observe(request["name"], "tool", input=request["input"]) as observation:
        result = await _run_search(state, request, names, mcp, limiter, cache)
        # The observation's duration includes this wait.
        _trace_result(state, result, tracer, observation, waited_s=state.waited_s - waited_before)
    return result


async def _run_search(
    state: RunState, request: dict, names: set[str], mcp: Client, limiter: Limiter, cache: Cache | None
) -> dict:
    """Run one search, or refuse it with an error result the model can read."""
    if request["name"] not in names:
        known = ", ".join(sorted(names | {SUBMIT_NAME}))
        return _result(state, request, error=f"There is no tool named {request['name']}. Tools: {known}.")
    if state.searches >= MAX_SEARCHES:
        return _result(state, request, error=f"The limit of {MAX_SEARCHES} searches is reached. Call {SUBMIT_NAME} now.")
    state.searches += 1
    outcome = await run_tool(mcp, request["name"], request["input"], limiter, cache)
    state.tool_s += outcome.tool_s
    state.waited_s += outcome.waited_s
    if outcome.is_error:
        return _result(state, request, error=outcome.text, tool_s=outcome.tool_s)
    record_passages(outcome.data, state.passages)
    return _result(state, request, text=outcome.text, cached=outcome.cached, tool_s=outcome.tool_s)


def _result(
    state: RunState,
    request: dict,
    text: str = "",
    error: str | None = None,
    cached: bool = False,
    tool_s: float = 0.0,
) -> dict:
    """Record one handled request and build the toolResult that answers it."""
    state.calls.append(
        {"tool": request["name"], "arguments": request["input"], "error": error, "cached": cached, "tool_s": tool_s}
    )
    if error is not None:
        state.tool_errors += 1
        text = f"Error: {error}"
    return {"toolResult": {"toolUseId": request["toolUseId"], "content": [{"text": text}]}}


def _trace_result(state: RunState, result: dict, tracer: Tracer, observation, **metadata) -> None:
    """Add the outcome of the request that _result has just recorded."""
    call = state.calls[-1]
    tracer.update(
        observation, output=result["toolResult"]["content"][0]["text"], metadata={"cached": call["cached"], **metadata}
    )
    if call["error"] is not None:
        tracer.update(observation, level="ERROR", status_message=call["error"])
