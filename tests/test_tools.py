"""Layer 2: the MCP connection and the tools. Uses fake servers and a fake clock, so nothing here waits or goes online."""

import asyncio
import json
import logging
import sys
import traceback
import types

import httpx2
import pytest
from mcp import Client
from mcp.server import Server
from mcp_types import ListToolsResult, Tool

from agent import tools
from agent.tools import Cache, InfraError, Limiter, ToolOutcome, connect_http, connect_local, discover_tools, run_tool
from tests.fakes import CountingLimiter, FakeClock, error_texts, fake_search_server, run, served_over_http

NAME = "search_datasheets"
ARGS = {"query": "LM35 output"}
URL = "http://localhost:8000/mcp"
TOKEN = "FAKE-ACCESS-TOKEN"

SWITCHED_OFF = (
    "This search server is switched off: it is turned on only for demos. Do not retry; "
    "tell the user the datasheet search is not available right now."
)
DAILY_LIMIT = (
    "This server's daily search limit (100 searches a day for all users) is used up. "
    "Try again tomorrow (the day starts at 00:00 UTC)."
)
NO_USER = "Your login token has no user id, so the search was refused."
PER_MINUTE = "Too many searches this minute (the limit is 3 a minute for each user). Wait about 17 seconds and try again."
RERANKER = "The reranker is busy (it allows 3 new searches a minute for all users together). Wait about 12 seconds and try again."
OUT_OF_TIME = "This search ran out of time. Try again."


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(tools, "_now", fake.time)
    monkeypatch.setattr(tools, "_sleep", fake.sleep)
    return fake


@pytest.fixture
def limiter():
    return CountingLimiter()


def call(server, limiter, arguments=ARGS, name=NAME, cache=None):
    """Connect in-process and make one run_tool call."""

    async def go():
        async with connect_local(server) as mcp:
            return await run_tool(mcp, name, arguments, limiter, cache)

    return run(go())


# Discovery


def as_tool_specs(listed):
    return [{"toolSpec": {"name": t.name, "description": t.description, "inputSchema": {"json": t.input_schema}}} for t in listed]


def test_discovery_equals_the_servers_own_list():
    server, _ = fake_search_server()

    async def go():
        async with connect_local(server) as mcp:
            return await discover_tools(mcp), await server.list_tools()

    found, listed = run(go())
    assert found == as_tool_specs(listed)
    assert found[0]["toolSpec"]["name"] == NAME
    assert set(found[0]["toolSpec"]["inputSchema"]["json"]["properties"]) == {"query", "datasheet", "num_results"}


def test_discovery_reads_every_page():
    listed = [Tool(name=f"tool_{n}", description=f"Tool {n}.", input_schema={"type": "object"}) for n in range(3)]

    async def list_one(_context, params):
        n = int(params.cursor) if params and params.cursor else 0
        return ListToolsResult(tools=[listed[n]], next_cursor=str(n + 1) if n + 1 < len(listed) else None)

    async def go():
        async with Client(Server("paged", on_list_tools=list_one)) as mcp:
            return await discover_tools(mcp)

    assert run(go()) == as_tool_specs(listed)


# A successful call


def test_success_returns_text_and_data(clock, limiter):
    server, calls = fake_search_server()
    outcome = call(server, limiter)
    assert isinstance(outcome, ToolOutcome)
    assert (outcome.is_error, outcome.cached) == (False, False)
    assert outcome.data["count"] == 1
    assert outcome.data["passages"][0]["datasheet"] == "LM35"
    assert "10 mV per degree" in outcome.text
    assert (len(calls), limiter.calls, clock.pauses) == (1, 1, [])


@pytest.mark.parametrize("arguments", [{"query": "x"}, {"query": "x" * 500}, ARGS | {"num_results": 1}, ARGS | {"num_results": 10}])
def test_arguments_exactly_at_a_limit_are_accepted(limiter, arguments):
    server, calls = fake_search_server()
    assert call(server, limiter, arguments).is_error is False
    assert len(calls) == 1


# Cache


def test_second_identical_call_reaches_neither_server_nor_limiter(tmp_path, limiter):
    server, calls = fake_search_server()
    cache = Cache(tmp_path / "cache.json")
    first = call(server, limiter, {"query": "a", "num_results": 5}, cache=cache)
    second = call(server, limiter, {"num_results": 5, "query": "a"}, cache=cache)  # other argument order
    assert (first.cached, second.cached) == (False, True)
    assert (second.text, second.data, second.is_error) == (first.text, first.data, False)
    assert (second.tool_s, second.waited_s) == (0.0, 0.0)
    assert (len(calls), limiter.calls) == (1, 1)


def test_different_arguments_are_not_a_cache_hit(tmp_path, limiter):
    server, calls = fake_search_server()
    cache = Cache(tmp_path / "cache.json")
    call(server, limiter, cache=cache)
    assert call(server, limiter, ARGS | {"datasheet": "LM35"}, cache=cache).cached is False
    assert len(calls) == 2


def test_without_a_cache_every_call_reaches_the_server(limiter):
    server, calls = fake_search_server()
    call(server, limiter)
    assert call(server, limiter).cached is False
    assert len(calls) == 2


def test_cache_survives_reopening_and_leaves_no_temp_file(tmp_path):
    path = tmp_path / "runs" / "cache.json"  # the folder does not exist yet
    cache = Cache(path)
    assert cache.get(NAME, ARGS) is None
    cache.put(NAME, {"a": 1, "b": 2}, "25 °C", {"count": 1})
    cache.put(NAME, {"a": 2}, "second", {"count": 2})
    reopened = Cache(path)
    assert reopened.get(NAME, {"b": 2, "a": 1}) == {"text": "25 °C", "data": {"count": 1}}
    assert reopened.get(NAME, {"a": 2}) == {"text": "second", "data": {"count": 2}}
    assert reopened.get("other_tool", {"a": 2}) is None
    assert list(path.parent.iterdir()) == [path]


def test_a_failed_cache_write_keeps_the_search_result(tmp_path, monkeypatch, limiter):
    def locked(source, target):
        raise PermissionError("file in use")

    monkeypatch.setattr(tools.os, "replace", locked)
    server, calls = fake_search_server()
    cache = Cache(tmp_path / "cache.json")
    assert call(server, limiter, cache=cache).is_error is False
    assert call(server, limiter, cache=cache).cached is True  # still held in memory
    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == []


def test_tool_errors_are_not_cached(tmp_path, limiter):
    server, _ = fake_search_server()
    path = tmp_path / "cache.json"
    bad = {"query": ""}
    for _ in range(2):
        outcome = call(server, limiter, bad, cache=Cache(path))
        assert (outcome.is_error, outcome.cached) == (True, False)
    assert limiter.calls == 2
    assert Cache(path).get(NAME, bad) is None


def test_only_the_success_after_a_retry_is_cached(tmp_path, limiter):
    server, _ = fake_search_server(OUT_OF_TIME)
    cache = Cache(tmp_path / "cache.json")
    outcome = call(server, limiter, cache=cache)
    assert outcome.is_error is False
    assert cache.get(NAME, ARGS) == {"text": outcome.text, "data": outcome.data}


def test_an_infrastructure_error_is_not_cached(tmp_path, limiter):
    server, _ = fake_search_server(SWITCHED_OFF)
    cache = Cache(tmp_path / "cache.json")
    with pytest.raises(InfraError):
        call(server, limiter, cache=cache)
    assert cache.get(NAME, ARGS) is None


# Errors that go back to the model


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"query": ""},
        {"query": "x" * 501},
        ARGS | {"num_results": 0},
        ARGS | {"num_results": 11},
        ARGS | {"datasheet": "LM99"},
    ],
)
def test_bad_arguments_go_to_the_model(clock, limiter, arguments):
    server, calls = fake_search_server()
    outcome = call(server, limiter, arguments)
    assert (outcome.is_error, outcome.cached) == (True, False)
    assert outcome.text
    assert (calls, limiter.calls, clock.pauses) == ([], 1, [])


def test_unknown_tool_goes_to_the_model(clock, limiter):
    server, calls = fake_search_server()
    outcome = call(server, limiter, name="no_such_tool")
    assert outcome.is_error is True
    assert "no_such_tool" in outcome.text
    assert (calls, limiter.calls, clock.pauses) == ([], 1, [])


@pytest.mark.parametrize("arguments", [None, "LM35", ["LM35"], 5])
def test_arguments_that_are_not_a_dict_never_reach_the_server(limiter, arguments):
    outcome = run(run_tool(None, NAME, arguments, limiter))  # no connection: using it would fail
    assert outcome.is_error is True
    assert outcome.text


@pytest.mark.parametrize(
    "message",  # only the openings: the error text shortens a long value
    ["This search server is switched off", "This server's daily search limit", "Too many searches this minute"],
)
@pytest.mark.parametrize("field", ["q", "datasheet"])
def test_bad_arguments_that_repeat_a_server_message_go_to_the_model(clock, limiter, message, field):
    server, _ = fake_search_server()
    # Without a query the error shows all the arguments; with one, only the wrong datasheet.
    arguments = {field: message} if field == "q" else ARGS | {field: message}
    outcome = call(server, limiter, arguments)
    assert outcome.is_error is True
    assert message in outcome.text  # the error text does repeat the value
    assert (limiter.calls, clock.pauses) == (1, [])


def test_a_server_message_that_is_not_at_the_start_goes_to_the_model(limiter):
    server, calls = fake_search_server(f"Bad query. {SWITCHED_OFF}")
    assert call(server, limiter).is_error is True
    assert len(calls) == 1


# Errors that stop the run at once


@pytest.mark.parametrize("message", [SWITCHED_OFF, DAILY_LIMIT, NO_USER])
def test_final_server_messages_stop_after_one_call(clock, limiter, message):
    server, calls = fake_search_server(message)
    with pytest.raises(InfraError) as caught:
        call(server, limiter)
    assert message in str(caught.value)
    assert (len(calls), clock.pauses) == (1, [])


def test_a_crash_inside_the_server_stops_after_one_call(clock, limiter):
    server, calls = fake_search_server(RuntimeError("a bug"))
    with pytest.raises(InfraError):
        call(server, limiter)
    assert (len(calls), clock.pauses) == (1, [])


# Errors that are retried


@pytest.mark.parametrize(
    ("message", "pause"),
    [
        (PER_MINUTE, 18),
        (RERANKER, 13),
        ("The search service is busy. Try again in a minute.", 60),
        ("AWS is limiting calls. Try again in a minute.", 60),
        ("The search models did not answer. Try again in a minute.", 60),
        ("The search service could not log in to its database. Try again in a minute.", 60),
        ("The database did not answer in time. Try again.", 30),
        (OUT_OF_TIME, 1),
    ],
)
def test_temporary_messages_are_retried_after_their_pause(clock, limiter, message, pause):
    server, calls = fake_search_server(message)
    outcome = call(server, limiter)
    assert outcome.is_error is False
    assert clock.pauses == [pause]
    assert (len(calls), limiter.calls) == (2, 2)


def test_success_on_the_fourth_attempt(clock, limiter):
    server, calls = fake_search_server(PER_MINUTE, RERANKER, OUT_OF_TIME)
    assert call(server, limiter).is_error is False
    assert clock.pauses == [18, 13, 1]
    assert (len(calls), limiter.calls) == (4, 4)


def test_the_fourth_failure_stops_the_run_without_another_pause(clock, limiter):
    server, calls = fake_search_server(PER_MINUTE, PER_MINUTE, PER_MINUTE, RERANKER)
    with pytest.raises(InfraError) as caught:
        call(server, limiter)
    assert RERANKER in str(caught.value)
    assert clock.pauses == [18, 18, 18]
    assert (len(calls), limiter.calls) == (4, 4)


def test_a_final_error_after_a_retry_stops_the_run(clock, limiter):
    server, calls = fake_search_server(OUT_OF_TIME, SWITCHED_OFF)
    with pytest.raises(InfraError, match="switched off"):
        call(server, limiter)
    assert (len(calls), clock.pauses) == (2, [1])


# Times


def slow_server(clock, *script, takes):
    """A fake server whose nth call takes takes[n - 1] seconds on the fake clock."""

    def advance(n):
        clock.now += takes[n - 1]

    return fake_search_server(*script, on_call=advance)[0]


def test_times_of_a_call_without_waiting(clock, limiter):
    outcome = call(slow_server(clock, takes=[2]), limiter)
    assert (outcome.tool_s, outcome.waited_s) == pytest.approx((2, 0))


def test_tool_time_is_the_last_attempt_and_waited_is_the_rest(clock):
    outcome = call(slow_server(clock, PER_MINUTE, takes=[2, 3]), Limiter(21))
    # First attempt 2 s, pause 18 s, limiter 1 s more (21 s after the first start), then 3 s for the last attempt.
    assert (outcome.tool_s, outcome.waited_s) == pytest.approx((3, 21))


# Limiter


@pytest.mark.parametrize("start", [0.0, 1000.0])
def test_first_call_is_free(clock, start):
    clock.now = start
    assert run(Limiter(21).wait()) == 0
    assert clock.pauses == []


def test_parallel_calls_are_spaced(clock):
    async def go():
        limiter = Limiter(21)
        started = []

        async def one():
            waited = await limiter.wait()
            started.append(clock.now)
            return waited

        return await asyncio.gather(one(), one(), one()), started

    waits, started = run(go())
    assert sorted(waits) == pytest.approx([0, 21, 42])
    assert started == pytest.approx([1000, 1021, 1042])


@pytest.mark.parametrize(("passed", "expected"), [(5, 16), (20, 1), (21, 0), (100, 0)])
def test_only_the_missing_time_is_waited(clock, passed, expected):
    async def go():
        limiter = Limiter(21)
        await limiter.wait()
        clock.now += passed
        return await limiter.wait()

    assert run(go()) == pytest.approx(expected)


# HTTP


def call_over_http(monkeypatch, server, limiter, statuses=()):
    """Make one run_tool call over HTTP. Returns (the outcome or the InfraError, transport)."""

    async def go():
        async with served_over_http(server, statuses) as transport:
            monkeypatch.setattr(tools, "_make_transport", lambda: transport)
            try:
                async with connect_http(URL, TOKEN) as mcp:
                    return await run_tool(mcp, NAME, ARGS, limiter), transport
            except InfraError as error:
                return error, transport

    return run(go())


def assert_token_hidden(error, capsys, caplog):
    captured = capsys.readouterr()
    assert TOKEN not in error_texts(error) + captured.out + captured.err + caplog.text


def test_call_over_http_sends_the_bearer_token(monkeypatch, limiter):
    server, calls = fake_search_server()
    outcome, transport = call_over_http(monkeypatch, server, limiter)
    assert isinstance(outcome, ToolOutcome)
    assert outcome.is_error is False
    assert outcome.data["count"] == 1
    assert len(calls) == 1
    assert set(transport.authorization) == {f"Bearer {TOKEN}"}


@pytest.mark.parametrize("status", [401, 403, 500])
def test_final_http_status_during_a_run_stops_after_one_call(monkeypatch, capsys, caplog, clock, limiter, status):
    caplog.set_level(logging.DEBUG)
    server, calls = fake_search_server()
    error, transport = call_over_http(monkeypatch, server, limiter, [status])
    assert isinstance(error, InfraError)
    assert (transport.tool_calls, calls, clock.pauses) == (1, [], [])
    assert_token_hidden(error, capsys, caplog)


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_temporary_http_status_is_retried(monkeypatch, clock, limiter, status):
    server, calls = fake_search_server()
    outcome, transport = call_over_http(monkeypatch, server, limiter, [status])
    assert isinstance(outcome, ToolOutcome)
    assert outcome.is_error is False
    assert clock.pauses == [5]
    assert (transport.tool_calls, len(calls), limiter.calls) == (2, 1, 2)


def test_four_temporary_http_statuses_stop_the_run(monkeypatch, clock, limiter):
    server, calls = fake_search_server()
    error, transport = call_over_http(monkeypatch, server, limiter, [503] * 4)
    assert isinstance(error, InfraError)
    assert (transport.tool_calls, calls, clock.pauses) == (4, [], [5, 5, 5])


def failed_connection(monkeypatch, handler):
    """Connect to a server that answers with handler. Returns the InfraError."""
    monkeypatch.setattr(tools, "_make_transport", lambda: httpx2.MockTransport(handler))

    async def go():
        async with connect_http(URL, TOKEN):
            pytest.fail("the connection should not open")

    with pytest.raises(InfraError) as caught:
        run(go())
    return caught.value


@pytest.mark.parametrize("status", [401, 403, 500])
def test_refused_connection_is_an_infrastructure_error(monkeypatch, capsys, caplog, status):
    caplog.set_level(logging.DEBUG)
    error = failed_connection(monkeypatch, lambda request: httpx2.Response(status, json={"message": "Unauthorized"}))
    if status == 401:
        assert "401" in str(error)
    assert_token_hidden(error, capsys, caplog)


@pytest.mark.parametrize("failure", [httpx2.ConnectError, httpx2.ConnectTimeout])
def test_unreachable_host_is_an_infrastructure_error(monkeypatch, capsys, caplog, failure):
    def unreachable(request):
        raise failure("no route to host", request=request)

    assert_token_hidden(failed_connection(monkeypatch, unreachable), capsys, caplog)


class FailFirst(httpx2.AsyncBaseTransport):
    """Fails the first request of one JSON-RPC method, then forwards everything."""

    def __init__(self, inner, method, failure):
        self.inner, self.method, self.failure = inner, method, failure

    async def handle_async_request(self, request):
        body = await request.aread()
        if self.failure and body and json.loads(body).get("method") == self.method:
            failure, self.failure = self.failure, None
            if isinstance(failure, int):
                return httpx2.Response(failure, json={"message": "gateway says no"}, request=request)
            raise failure
        return await self.inner.handle_async_request(request)


@pytest.mark.parametrize("failure", [429, 503, httpx2.ReadError("connection reset")])
@pytest.mark.parametrize("method", ["server/discover", "tools/list", "tools/call"])
def test_one_temporary_failure_of_any_request_is_survived(monkeypatch, clock, limiter, method, failure):
    server, calls = fake_search_server()

    async def go():
        async with served_over_http(server) as transport:
            monkeypatch.setattr(tools, "_make_transport", lambda: FailFirst(transport, method, failure))
            async with connect_http(URL, TOKEN) as mcp:
                return await run_tool(mcp, NAME, ARGS, limiter)  # tools not listed first: the SDK lists them itself

    assert run(go()).is_error is False
    assert len(calls) == 1  # a search that succeeded is never sent again
    assert clock.pauses == [5]


def test_a_database_setting_is_not_in_the_error(monkeypatch):
    def broken_deps():
        raise ValueError("FAKE-DB-SETTING")

    module = types.SimpleNamespace(build_server=None, real_deps=broken_deps)
    monkeypatch.setitem(sys.modules, "datasheet_mcp", types.ModuleType("datasheet_mcp"))
    monkeypatch.setitem(sys.modules, "datasheet_mcp.server", module)

    async def go():
        async with connect_local():
            pytest.fail("the connection should not open")

    with pytest.raises(InfraError) as caught:
        run(go())
    shown = "".join(traceback.format_exception(caught.value))
    assert "ValueError" in shown
    assert "FAKE-DB-SETTING" not in shown


# Errors raised inside the connection block come out unchanged


@pytest.mark.parametrize("kind", [InfraError, ValueError])
def test_error_inside_a_local_connection_is_not_wrapped(kind):
    server, _ = fake_search_server()
    error = kind("stop here")

    async def go():
        async with connect_local(server):
            raise error

    with pytest.raises(kind) as caught:
        run(go())
    assert caught.value is error


@pytest.mark.parametrize("kind", [InfraError, ValueError])
def test_error_inside_an_http_connection_is_not_wrapped(monkeypatch, kind):
    server, _ = fake_search_server()
    error = kind("stop here")

    async def go():
        async with served_over_http(server) as transport:
            monkeypatch.setattr(tools, "_make_transport", lambda: transport)
            with pytest.raises(kind) as caught:
                async with connect_http(URL, TOKEN):
                    raise error
            assert caught.value is error

    run(go())
