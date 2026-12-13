"""Fakes shared by the tests. None of them make a network call."""

import asyncio
import copy
import io
import itertools
import json
import urllib.error
import urllib.parse
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx2
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field


class FakeBedrock:
    """Stands in for the boto3 bedrock-runtime client: records each request, returns stored replies in order.

    Requests are copied, because the agent loop keeps adding to the same message list. A reply that is
    an exception is raised.
    """

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def converse(self, **request):
        self.requests.append(copy.deepcopy(request))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def converse_response(content, stop_reason="end_turn", input_tokens=10, output_tokens=5, latency_ms=100):
    """A reply in the shape the Converse API returns."""
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": input_tokens, "outputTokens": output_tokens, "totalTokens": input_tokens + output_tokens},
        "metrics": {"latencyMs": latency_ms},
    }


def run(coroutine):
    """Run one async test. The time limit turns a hang into a failure."""

    async def limited():
        return await asyncio.wait_for(coroutine, 30)

    return asyncio.run(limited())


def error_texts(error):
    """The text of an error, of the errors that caused it and of the errors grouped in it."""
    texts, todo, seen = [], [error], set()
    while todo:
        current = todo.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        texts += [str(current), repr(current), *getattr(current, "__notes__", [])]
        todo += [current.__cause__, current.__context__, *getattr(current, "exceptions", [])]
    return "\n".join(texts)


class FakeClock:
    """Replaces agent.tools._now and _sleep. Sleeping moves the clock and takes no real time.

    Tasks that sleep at the same time wake in the order of their wake-up times, as with a real clock.
    """

    def __init__(self, start=1000.0):
        self.now = start
        self.sleeps = []
        self._waking = []
        self._order = itertools.count()

    def time(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        entry = (self.now + seconds, next(self._order))
        self._waking.append(entry)
        try:
            for _ in range(10):  # let other tasks that are ready go to sleep too
                await asyncio.sleep(0)
            while min(self._waking) != entry:
                await asyncio.sleep(0)
            self.now = max(self.now, entry[0])
        finally:
            self._waking.remove(entry)

    @property
    def pauses(self):
        """The sleeps that were longer than zero."""
        return [seconds for seconds in self.sleeps if seconds > 0]


class CountingLimiter:
    """A limiter that never waits and counts how often it was asked."""

    def __init__(self):
        self.calls = 0

    async def wait(self):
        self.calls += 1
        return 0.0


class FakePassage(BaseModel):
    datasheet: str
    page: int
    text: str


class FakeSearchResult(BaseModel):
    query: str
    count: int
    passages: list[FakePassage]


def fake_search_server(*script, on_call=None):
    """An MCP server with a fake search_datasheets. Returns (server, calls).

    script has one entry per call: a string is raised as a ToolError, an exception is raised as it is,
    None succeeds. After the script ends every call succeeds. calls holds the arguments of each call that
    passed the argument checks. on_call(n) runs during call n, counted from 1.
    """
    server = MCPServer("fake")
    steps = list(script)
    calls = []

    @server.tool(name="search_datasheets", description="Search the fake datasheets.")
    def search_datasheets(
        query: Annotated[str, Field(min_length=1, max_length=500)],
        datasheet: Literal["all", "LM35", "ESP32"] = "all",
        num_results: Annotated[int, Field(ge=1, le=10)] = 10,
    ) -> FakeSearchResult:
        calls.append({"query": query, "datasheet": datasheet, "num_results": num_results})
        if on_call:
            on_call(len(calls))
        step = steps.pop(0) if steps else None
        if isinstance(step, str):
            raise ToolError(step)
        if step is not None:
            raise step
        passage = FakePassage(datasheet="LM35", page=4, text="10 mV per degree")
        return FakeSearchResult(query=query, count=1, passages=[passage])

    return server, calls


class StatusOnToolCall(httpx2.AsyncBaseTransport):
    """Answers the first tools/call requests with the given HTTP statuses and forwards everything else."""

    def __init__(self, inner, statuses):
        self.inner = inner
        self.statuses = list(statuses)
        self.tool_calls = 0
        self.authorization = []

    async def handle_async_request(self, request):
        self.authorization.append(request.headers.get("authorization"))
        body = await request.aread()
        if body and json.loads(body).get("method") == "tools/call":
            self.tool_calls += 1
            if self.statuses:
                return httpx2.Response(self.statuses.pop(0), json={"message": "gateway says no"}, request=request)
        return await self.inner.handle_async_request(request)


@asynccontextmanager
async def served_over_http(server, statuses=()):
    """Run the server as a web app inside the test. Yields the transport that reaches it."""
    app = server.streamable_http_app(stateless_http=True, json_response=True)
    async with app.router.lifespan_context(app):
        yield StatusOnToolCall(httpx2.ASGITransport(app=app), statuses)


def _as_bytes(body):
    return body if isinstance(body, bytes) else json.dumps(body).encode()


class FakeCognito:
    """Replaces urllib.request.urlopen: records each form sent, returns stored replies in order.

    A reply is a dict or list (sent as JSON), bytes (sent as they are), an exception (raised), or
    (status, body) for an HTTP error.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.urls = []
        self.forms = []

    def urlopen(self, request, data=None, timeout=None):
        assert timeout == 15
        assert request.get_method() == "POST"
        self.urls.append(request.full_url)
        self.forms.append(dict(urllib.parse.parse_qsl(request.data.decode())))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, tuple):
            status, body = reply
            raise urllib.error.HTTPError(request.full_url, status, "refused", {}, io.BytesIO(_as_bytes(body)))
        response = io.BytesIO(_as_bytes(reply))
        response.status = 200
        return response


class BrokenLangfuse:
    """A Langfuse client that raises at the named places: start, enter, update, trace_id, exit, score, flush."""

    def __init__(self, *places):
        self.places = places
        self.reached = []  # the places that raised

    def _reach(self, place):
        if place in self.places:
            self.reached.append(place)
            raise RuntimeError(f"tracing broke at {place}: SECRET-DETAIL")

    def start_as_current_observation(self, **fields):
        self._reach("start")
        return _BrokenObservation(self)

    def create_score(self, **fields):
        self._reach("score")

    def flush(self):
        self._reach("flush")


class _BrokenObservation:
    """Both the with block and the observation it gives."""

    def __init__(self, client):
        self._client = client

    def __enter__(self):
        self._client._reach("enter")
        return self

    def __exit__(self, *error):
        self._client._reach("exit")
        return False

    def update(self, **fields):
        self._client._reach("update")

    @property
    def trace_id(self):
        self._client._reach("trace_id")
        return "t" * 32
