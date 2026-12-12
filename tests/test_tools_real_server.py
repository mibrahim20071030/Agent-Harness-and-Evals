"""Layer 2: agent/tools.py against the real Project 3 server with fake search data. Skipped where it is not installed."""

from contextlib import nullcontext

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from agent import tools
from agent.tools import InfraError, connect_local, discover_tools, run_tool
from tests.fakes import CountingLimiter, FakeClock, run

REASON = "needs the Project 3 server (datasheet-rag on PYTHONPATH, with its packages)"
p3_server = pytest.importorskip("datasheet_mcp.server", reason=REASON)
p3_tools = pytest.importorskip("datasheet_mcp.tools", reason=REASON)
p3_limits = pytest.importorskip("datasheet_mcp.limits", reason=REASON)

NAME = "search_datasheets"
ARGS = {"query": "LM35 output"}
PASSAGE = {"document": "lm35", "page": 4, "page_label": "3", "section": "6.1", "text": "10 mV per degree", "score": 0.91}


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(tools, "_now", fake.time)
    monkeypatch.setattr(tools, "_sleep", fake.sleep)
    return fake


def real_server(*messages, enabled=True, limits=None):
    """The real server. Each message is raised by one search, in order; later searches succeed."""
    script = list(messages)

    def retrieve(conn, query, document=None, k=None, rerank_client=None):
        if script:
            raise ToolError(script.pop(0))
        return {"passages": [PASSAGE], "reranked": True}

    deps = p3_tools.Deps(
        connect=lambda: nullcontext(object()),
        retrieve=retrieve,
        documents={"lm35": {"part": "LM35", "revision": "TEST"}},
        limits=limits,
        enabled=enabled,
    )
    return p3_server.build_server(deps)


def call(server, arguments=ARGS):
    async def go():
        async with connect_local(server) as mcp:
            return await run_tool(mcp, NAME, arguments, CountingLimiter())

    return run(go())


def test_discovery():
    async def go():
        async with connect_local(real_server()) as mcp:
            return await discover_tools(mcp)

    (tool,) = run(go())
    assert tool["toolSpec"]["name"] == NAME
    assert tool["toolSpec"]["description"]
    assert set(tool["toolSpec"]["inputSchema"]["json"]["properties"]) == {"query", "datasheet", "num_results"}


def test_successful_search():
    outcome = call(real_server())
    assert outcome.is_error is False
    assert outcome.data["count"] == 1
    assert (outcome.data["passages"][0]["datasheet"], outcome.data["passages"][0]["page"]) == ("LM35", 4)


def test_switched_off_server_stops_the_run(clock):
    with pytest.raises(InfraError, match="switched off"):
        call(real_server(enabled=False))
    assert clock.pauses == []


@pytest.mark.parametrize("arguments", [ARGS | {"num_results": 99}, {"query": "  "}])
def test_bad_arguments_go_to_the_model(clock, arguments):
    assert call(real_server(), arguments).is_error is True
    assert clock.pauses == []


@pytest.mark.parametrize(
    ("module", "constant"),
    [
        ("tools", "DB_NOT_READY"),
        ("tools", "DB_SETUP"),
        ("tools", "OUT_OF_TIME"),
        ("tools", "MODELS_SLOW"),
        ("limits", "BUSY"),
        ("limits", "THROTTLED"),
    ],
)
def test_temporary_messages_are_retried(clock, module, constant):
    message = getattr({"tools": p3_tools, "limits": p3_limits}[module], constant)
    outcome = call(real_server(message))
    assert outcome.is_error is False
    assert len(clock.pauses) == 1


def test_missing_user_id_stops_the_run(clock):
    with pytest.raises(InfraError):
        call(real_server(p3_limits.NO_USER))
    assert clock.pauses == []


class FullOnceCounter:
    """The first search finds the minute full, the next one is allowed."""

    def __init__(self):
        self.answers = [None]

    def take_window(self, kind, key, limit, window_s, now):
        return self.answers.pop(0) if self.answers else 1

    def window_left_s(self, window_s, now):
        return 17


def test_per_minute_limit_pauses_as_long_as_the_server_says(clock):
    limits = p3_limits.Limits(per_user_per_minute=1, counter=FullOnceCounter())
    assert call(real_server(limits=limits)).is_error is False
    assert clock.pauses == [18]
